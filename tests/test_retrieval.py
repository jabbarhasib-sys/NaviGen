from __future__ import annotations

from pathlib import Path

from retrieval.chunker import chunk_approved_pack
from retrieval.store import PackVectorStore, verify_citations
from rules.models import Citation


def test_chunker_preserves_section_and_page_boundaries() -> None:
    chunks = chunk_approved_pack(
        Path("data/packs/sample_synthetic_pack.md"),
        doc_id="SYNTHETIC-TRANSIT-PACK-v1",
        pack_version="1.0.0-synthetic",
        journey_id="sample_civic_service",
    )
    assert len(chunks) >= 8
    by_sec = {c.section_id: c for c in chunks}
    assert by_sec["PATH-1.1"].page == 1
    assert by_sec["ELIG-1.3"].page == 2
    assert by_sec["DOC-2.3"].page == 3
    assert by_sec["AUTH-9.1"].chunk_type == "authority_limit"


def test_chromadb_retrieval_and_citation_verification() -> None:
    chunks = chunk_approved_pack(
        Path("data/packs/sample_synthetic_pack.md"),
        doc_id="SYNTHETIC-TRANSIT-PACK-v1",
        pack_version="1.0.0-synthetic",
        journey_id="sample_civic_service",
    )
    store = PackVectorStore(persist_dir=None, collection_name="test_pack_chunks")
    inserted = store.index_chunks(chunks)
    assert inserted == len(chunks)

    results = store.query(
        "government photo identity Aadhaar address proof",
        journey_id="sample_civic_service",
        pack_version="1.0.0-synthetic",
        top_k=3,
    )
    assert len(results) >= 1
    assert any(r.section_id.startswith("DOC-") for r in results)

    valid_map = store.get_all_citations_map(
        journey_id="sample_civic_service", pack_version="1.0.0-synthetic"
    )
    good = [valid_map[("DOC-2.1", 2)]]
    bad = [
        Citation(
            doc_id="SYNTHETIC-TRANSIT-PACK-v1",
            section_id="FAKE-99",
            page=99,
            quote="fabricated",
            pack_version="1.0.0-synthetic",
        )
    ]
    assert verify_citations(good, valid_map) is True
    assert verify_citations(bad, valid_map) is False
