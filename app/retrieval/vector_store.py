import json
from pathlib import Path

import chromadb

from app.config import settings
from app.ingestion.metadata import (
    AccessLevel,
    DocumentMetadata,
    UserRole,
    can_access_document
)
from app.retrieval.embeddings import embed_documents


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHUNKS_PATH = (
    PROJECT_ROOT / "storage" / "indexes" / "chunks.jsonl"
)

COLLECTION_NAME = "company_documents"


def get_chroma_client():
    """Create or reuse the persistent ChromaDB client."""
    settings.CHROMA_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    return chromadb.PersistentClient(
        path=str(settings.CHROMA_DIRECTORY)
    )


def get_vector_collection():
    """Get the company document collection."""
    client = get_chroma_client()

    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
        embedding_function=None
    )


def load_chunks(chunks_path: Path = CHUNKS_PATH) -> list[dict]:
    """Read document chunks from JSONL."""
    if not chunks_path.exists():
        raise FileNotFoundError(
            f"Chunk file not found: {chunks_path}"
        )

    chunks = []

    with chunks_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                chunk = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at line {line_number}"
                ) from exc

            if not chunk.get("chunk_id"):
                raise ValueError(
                    f"Missing chunk_id at line {line_number}"
                )

            if not chunk.get("content", "").strip():
                raise ValueError(
                    f"Empty content at line {line_number}"
                )

            chunks.append(chunk)

    return chunks


def build_chroma_metadata(chunk: dict) -> dict:
    """
    Build flat scalar metadata for ChromaDB.

    Access flags are calculated using the central
    permission policy. Missing or invalid access rules
    fail closed.
    """
    try:
        access_level = AccessLevel(
            chunk.get("access_level", "restricted")
        )

        allowed_roles = [
            UserRole(role)
            for role in chunk.get("allowed_roles", [])
        ]

        document_metadata = DocumentMetadata(
            doc_id=chunk["doc_id"],
            title=chunk["title"],
            department=chunk["department"],
            file_type=Path(
                chunk.get("source_path") or "unknown"
            ).suffix.lstrip(".") or "unknown",
            access_level=access_level,
            allowed_roles=allowed_roles,
            source_path=chunk.get("source_path")
        )

    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError(
            "Invalid document metadata. Indexing stopped "
            "to prevent unsafe access."
        ) from exc

    metadata = {
        "doc_id": document_metadata.doc_id,
        "title": document_metadata.title,
        "department": document_metadata.department,
        "access_level": document_metadata.access_level.value,
        "allowed_roles": ",".join(
            role.value for role in document_metadata.allowed_roles
        ),
        "heading_path": " > ".join(
            chunk.get("heading_path", [])
        ),
        "block_types": ",".join(
            chunk.get("block_types", [])
        ),
        "page_numbers": ",".join(
            str(page) for page in chunk.get("page_numbers", [])
        ),
        "source_path": chunk.get("source_path") or "",
    }

    for role in UserRole:
        metadata[f"allow_{role.value}"] = (
            can_access_document(role, document_metadata)
        )

    return metadata


def index_documents(
    chunks_path: Path = CHUNKS_PATH
) -> dict:
    """Generate embeddings and index all chunks in ChromaDB."""
    chunks = load_chunks(chunks_path)

    if not chunks:
        raise ValueError("No document chunks available to index.")

    chunk_ids = [chunk["chunk_id"] for chunk in chunks]

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Duplicate chunk IDs found.")

    contents = [chunk["content"] for chunk in chunks]

    print(f"Generating embeddings for {len(contents)} chunks...")

    embeddings = embed_documents(contents)

    if len(embeddings) != len(chunks):
        raise RuntimeError(
            "Embedding count does not match chunk count."
        )

    if any(len(vector) != 384 for vector in embeddings):
        raise RuntimeError(
            "Unexpected embedding dimension. Expected 384."
        )

    metadatas = [
        build_chroma_metadata(chunk)
        for chunk in chunks
    ]

    collection = get_vector_collection()

    collection.upsert(
        ids=chunk_ids,
        embeddings=embeddings,
        documents=contents,
        metadatas=metadatas
    )

    return {
        "indexed_chunks": len(chunks),
        "collection": COLLECTION_NAME,
        "collection_count": collection.count(),
        "embedding_dimension": len(embeddings[0]),
        "storage_path": str(settings.CHROMA_DIRECTORY)
    }


if __name__ == "__main__":
    result = index_documents()
    print("\nChromaDB indexing completed:")
    print(json.dumps(result, indent=4))
