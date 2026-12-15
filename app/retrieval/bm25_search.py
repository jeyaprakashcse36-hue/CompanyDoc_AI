import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from app.config import settings
from app.ingestion.metadata import (
    AccessLevel,
    DocumentMetadata,
    UserRole,
    can_access_document
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHUNKS_PATH = (
    PROJECT_ROOT / "storage" / "indexes" / "chunks.jsonl"
)


def tokenize(text: str) -> list[str]:
    """Normalize text into searchable tokens."""
    return re.findall(r"[a-zA-Z0-9_]+", text.lower())


def load_authorized_chunks(
    user_role: str,
    chunks_path: Path = CHUNKS_PATH
) -> list[dict]:
    """
    Load only chunks authorized for the requested role.

    Invalid or missing access metadata fails closed.
    """
    try:
        role = UserRole(user_role)
    except ValueError as exc:
        raise ValueError(f"Invalid user role: {user_role}") from exc

    if not chunks_path.exists():
        raise FileNotFoundError(
            f"Chunk file not found: {chunks_path}"
        )

    authorized_chunks = []

    with chunks_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                chunk = json.loads(line)

                metadata = DocumentMetadata(
                    doc_id=chunk["doc_id"],
                    title=chunk["title"],
                    department=chunk["department"],
                    file_type=Path(
                        chunk.get("source_path") or "unknown"
                    ).suffix.lstrip(".") or "unknown",
                    access_level=AccessLevel(
                        chunk.get("access_level", "restricted")
                    ),
                    allowed_roles=[
                        UserRole(value)
                        for value in chunk.get("allowed_roles", [])
                    ],
                    source_path=chunk.get("source_path")
                )

            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(
                    f"Invalid metadata at line {line_number}. "
                    "BM25 indexing stopped to prevent unsafe access."
                ) from exc

            if can_access_document(role, metadata):
                authorized_chunks.append(chunk)

    return authorized_chunks


def bm25_search(
    question: str,
    user_role: str,
    top_k: int = settings.TOP_K
) -> list[dict]:
    """
    Search the authorized corpus using BM25.

    Unauthorized chunks are excluded before ranking.
    """
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    role = UserRole(user_role)

    # Security boundary: filter before creating BM25 corpus.
    chunks = load_authorized_chunks(role.value)

    if not chunks:
        return []

    tokenized_corpus = [
        tokenize(chunk["content"])
        for chunk in chunks
    ]

    query_tokens = tokenize(question)

    if not query_tokens:
        return []

    bm25 = BM25Okapi(tokenized_corpus)
    scores = bm25.get_scores(query_tokens)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True
    )

    results = []

    for index in ranked_indices:
        score = float(scores[index])

        # Ignore documents without keyword relevance.
        if score <= 0:
            continue

        chunk = chunks[index]

        results.append({
            "chunk_id": chunk["chunk_id"],
            "doc_id": chunk["doc_id"],
            "title": chunk["title"],
            "department": chunk["department"],
            "access_level": chunk["access_level"],
            "heading_path": " > ".join(
                chunk.get("heading_path", [])
            ),
            "content": chunk["content"],
            "bm25_score": score,
            "retrieval_method": "bm25"
        })

        if len(results) >= top_k:
            break

    return results
