from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, Field

ChunkType = Literal[
    "pathway",
    "eligibility_condition",
    "document_requirement",
    "authority_limit",
    "general",
]

PAGE_PATTERN = re.compile(r"^\[Page\s+(\d+)\]\s*$", re.IGNORECASE)
SECTION_PATTERN = re.compile(r"^##\s*\[([A-Z0-9._-]+)\]\s+(.+)$")


class PackChunk(BaseModel):
    chunk_id: str
    doc_id: str
    pack_version: str
    journey_id: str
    section_id: str
    title: str
    page: int = Field(ge=1)
    chunk_type: ChunkType
    text: str


def _infer_chunk_type(section_id: str) -> ChunkType:
    upper = section_id.upper()
    if upper.startswith("PATH"):
        return "pathway"
    if upper.startswith("ELIG"):
        return "eligibility_condition"
    if upper.startswith("DOC"):
        return "document_requirement"
    if upper.startswith("AUTH"):
        return "authority_limit"
    return "general"


def chunk_approved_pack(
    pack_path: str | Path,
    *,
    doc_id: str,
    pack_version: str,
    journey_id: str,
) -> list[PackChunk]:
    """Chunk an approved pack strictly at requirement and eligibility-condition boundaries."""
    path = Path(pack_path)
    if not path.exists():
        raise FileNotFoundError(f"Approved pack not found: {path}")

    lines = path.read_text(encoding="utf-8").splitlines()
    current_page = 1
    current_section_id: str | None = None
    current_title: str = ""
    current_section_page = 1
    buffer: list[str] = []
    chunks: list[PackChunk] = []

    def flush() -> None:
        if current_section_id and buffer:
            body = "\n".join(line for line in buffer).strip()
            if body:
                digest = hashlib.sha256(
                    f"{pack_version}:{journey_id}:{current_section_id}:{current_section_page}".encode(
                        "utf-8"
                    )
                ).hexdigest()[:16]
                chunks.append(
                    PackChunk(
                        chunk_id=f"{current_section_id}-{digest}",
                        doc_id=doc_id,
                        pack_version=pack_version,
                        journey_id=journey_id,
                        section_id=current_section_id,
                        title=current_title,
                        page=current_section_page,
                        chunk_type=_infer_chunk_type(current_section_id),
                        text=f"{current_title}\n{body}".strip(),
                    )
                )

    for line in lines:
        stripped = line.strip()
        page_match = PAGE_PATTERN.match(stripped)
        if page_match:
            current_page = int(page_match.group(1))
            continue

        section_match = SECTION_PATTERN.match(stripped)
        if section_match:
            flush()
            current_section_id = section_match.group(1).strip()
            current_title = section_match.group(2).strip()
            current_section_page = current_page
            buffer = []
            continue

        if current_section_id is not None:
            buffer.append(line)

    flush()
    return chunks
