from __future__ import annotations

import hashlib
import math
import os
import re
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

from retrieval.chunker import PackChunk
from rules.models import Citation

TOKEN_RE = re.compile(r"[a-zA-Z0-9\u0900-\u097F\u0C80-\u0CFF]+")


class HashingEmbeddingFunction(EmbeddingFunction[Documents]):
    """Deterministic offline-safe hashed bag-of-ngrams embedding for ChromaDB."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    @staticmethod
    def name() -> str:
        return "hashing_v1"

    def get_config(self) -> dict:
        return {"dim": self.dim}

    @staticmethod
    def build_from_config(config: dict) -> "HashingEmbeddingFunction":
        return HashingEmbeddingFunction(dim=int(config.get("dim", 256)))

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = TOKEN_RE.findall(text.lower())
        for tok in tokens:
            idx = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16) % self.dim
            vec[idx] += 1.0
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    gram = tok[i : i + 3]
                    g_idx = int(hashlib.md5(gram.encode("utf-8")).hexdigest(), 16) % self.dim
                    vec[g_idx] += 0.5
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def __call__(self, input: Documents) -> Embeddings:
        return [self._embed_one(doc) for doc in input]


class SentenceTransformerEmbeddingFunction(EmbeddingFunction[Documents]):
    """Optional multilingual dense embeddings via sentence-transformers.

    Requires ``pip install sentence-transformers`` and a downloaded model
    (e.g. ``intfloat/multilingual-e5-small``). Config is passed at build time.
    """

    MODEL_DEFAULT = "intfloat/multilingual-e5-small"
    NAME = "multilingual_st_v1"

    def __init__(self, model_name: str | None = None, normalize: bool = True) -> None:
        self.model_name = model_name or self.MODEL_DEFAULT
        self.normalize = normalize
        self._model = None
        # Eagerly load the model so misconfiguration fails fast at app startup.
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(self.model_name)

    @staticmethod
    def name() -> str:
        return SentenceTransformerEmbeddingFunction.NAME

    def get_config(self) -> dict:
        return {"model_name": self.model_name, "normalize": self.normalize}

    @staticmethod
    def build_from_config(config: dict) -> "SentenceTransformerEmbeddingFunction":
        return SentenceTransformerEmbeddingFunction(
            model_name=config.get("model_name"),
            normalize=bool(config.get("normalize", True)),
        )

    def __call__(self, input: Documents) -> Embeddings:
        embeddings = self.model.encode(
            list(input),
            normalize_embeddings=self.normalize,
            convert_to_list=True,
        )
        return embeddings


class RetrievedChunk(PackChunk):
    score: float


class PackVectorStore:
    """ChromaDB-backed retriever restricted to the approved information pack."""

    def __init__(
        self,
        persist_dir: str | Path | None = None,
        collection_name: str = "approved_pack_chunks",
    ) -> None:
        if persist_dir is None:
            self._client = chromadb.EphemeralClient()
        else:
            path = Path(persist_dir)
            path.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(path))
        provider = os.getenv("EMBEDDING_PROVIDER", "hashing").strip().lower()
        if provider == "multilingual":
            model_name = os.getenv("EMBEDDING_MODEL") or None
            try:
                self._embed_fn: EmbeddingFunction[Documents] = (
                    SentenceTransformerEmbeddingFunction(model_name=model_name)
                )
            except ImportError:
                self._embed_fn = HashingEmbeddingFunction()
        else:
            self._embed_fn = HashingEmbeddingFunction()
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            embedding_function=self._embed_fn,
            metadata={"hnsw:space": "cosine"},
        )

    def index_chunks(self, chunks: list[PackChunk]) -> int:
        if not chunks:
            return 0
        self._collection.upsert(
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[
                {
                    "doc_id": c.doc_id,
                    "pack_version": c.pack_version,
                    "journey_id": c.journey_id,
                    "section_id": c.section_id,
                    "title": c.title,
                    "page": c.page,
                    "chunk_type": c.chunk_type,
                }
                for c in chunks
            ],
        )
        return len(chunks)

    def query(
        self,
        query_text: str,
        *,
        journey_id: str,
        pack_version: str,
        top_k: int = 4,
        min_score: float = 0.0,
    ) -> list[RetrievedChunk]:
        count = self._collection.count()
        if count == 0:
            return []

        results: dict[str, Any] = self._collection.query(
            query_texts=[query_text],
            n_results=min(top_k, count),
            where={
                "$and": [
                    {"journey_id": {"$eq": journey_id}},
                    {"pack_version": {"$eq": pack_version}},
                ]
            },
        )
        ids = (results.get("ids") or [[]])[0]
        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]

        retrieved: list[RetrievedChunk] = []
        for cid, doc, meta, dist in zip(ids, docs, metas, distances):
            score = max(0.0, 1.0 - float(dist))
            if score < min_score:
                continue
            retrieved.append(
                RetrievedChunk(
                    chunk_id=cid,
                    doc_id=str(meta["doc_id"]),
                    pack_version=str(meta["pack_version"]),
                    journey_id=str(meta["journey_id"]),
                    section_id=str(meta["section_id"]),
                    title=str(meta["title"]),
                    page=int(meta["page"]),
                    chunk_type=meta["chunk_type"],
                    text=doc,
                    score=round(score, 4),
                )
            )
        return retrieved

    def get_all_citations_map(
        self, *, journey_id: str, pack_version: str
    ) -> dict[tuple[str, int], Citation]:
        data = self._collection.get(
            where={
                "$and": [
                    {"journey_id": {"$eq": journey_id}},
                    {"pack_version": {"$eq": pack_version}},
                ]
            }
        )
        docs = data.get("documents") or []
        metas = data.get("metadatas") or []
        lookup: dict[tuple[str, int], Citation] = {}
        for doc, meta in zip(docs, metas):
            sec = str(meta["section_id"])
            page = int(meta["page"])
            quote = doc.replace("\n", " ")[:220]
            lookup[(sec, page)] = Citation(
                doc_id=str(meta["doc_id"]),
                section_id=sec,
                page=page,
                quote=quote,
                pack_version=str(meta["pack_version"]),
            )
        return lookup


def verify_citations(
    citations: list[Citation], valid_lookup: dict[tuple[str, int], Citation]
) -> bool:
    """Verify every citation matches a section_id and page in the approved pack."""
    if not citations:
        return False
    return all((c.section_id, c.page) in valid_lookup for c in citations)
