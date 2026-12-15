from dataclasses import dataclass
from hashlib import sha256

from app.ingestion.loaders import DocumentBlock
from app.ingestion.metadata import DocumentMetadata


@dataclass
class DocumentChunk:
    chunk_id: str
    doc_id: str
    title: str
    department: str
    access_level: str
    allowed_roles: list[str]
    content: str
    heading_path: list[str]
    block_types: list[str]
    page_numbers: list[int]
    source_path: str | None = None


def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text near word boundaries, retaining character overlap."""
    text = text.strip()

    if not text:
        return []

    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= len(text):
            break

        next_start = max(0, end - overlap)

        # Avoid repeatedly selecting the same boundary.
        if next_start <= start:
            next_start = end

        start = next_start

    return chunks


def chunk_document(
    blocks: list[DocumentBlock],
    metadata: DocumentMetadata,
    chunk_size: int = 800,
    overlap: int = 100,
) -> list[DocumentChunk]:
    """
    Convert extracted document blocks into section-aware chunks.

    Heading context and document permissions are copied to every chunk.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between 0 and chunk_size - 1")

    sections: dict[tuple[str, ...], dict] = {}

    for block in blocks:
        if block.block_type == "heading":
            continue

        text = block.text.strip()
        if not text:
            continue

        key = tuple(block.heading_path)

        if key not in sections:
            sections[key] = {
                "texts": [],
                "block_types": [],
                "page_numbers": [],
            }

        sections[key]["texts"].append(text)

        if block.block_type not in sections[key]["block_types"]:
            sections[key]["block_types"].append(block.block_type)

        if block.page_number is not None:
            if block.page_number not in sections[key]["page_numbers"]:
                sections[key]["page_numbers"].append(block.page_number)

    chunks: list[DocumentChunk] = []

    for heading_path, section in sections.items():
        heading_context = " > ".join(heading_path)

        content_parts = []
        if heading_context:
            content_parts.append(f"Section: {heading_context}")

        content_parts.extend(section["texts"])
        section_text = "\n".join(content_parts)

        pieces = _split_text(section_text, chunk_size, overlap)

        for piece in pieces:
            index = len(chunks)
            identity = (
                f"{metadata.doc_id}:{index}:{piece}"
            )
            chunk_id = sha256(identity.encode("utf-8")).hexdigest()[:20]

            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    doc_id=metadata.doc_id,
                    title=metadata.title,
                    department=metadata.department,
                    access_level=metadata.access_level.value,
                    allowed_roles=[
                        role.value for role in metadata.allowed_roles
                    ],
                    content=piece,
                    heading_path=list(heading_path),
                    block_types=section["block_types"].copy(),
                    page_numbers=section["page_numbers"].copy(),
                    source_path=metadata.source_path,
                )
            )

    return chunks
