import json
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from uuid import uuid4

from app.config import settings


_TRACE_LOCK = Lock()


def create_trace_id() -> str:
    return str(uuid4())


def write_trace(trace: dict) -> None:
    """
    Append one audit record to a JSONL file.
    Full retrieved document content is never written.
    """
    trace_directory = Path(settings.TRACE_DIRECTORY)
    trace_directory.mkdir(parents=True, exist_ok=True)

    trace_file = trace_directory / "qa_traces.jsonl"

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **trace
    }

    with _TRACE_LOCK:
        with trace_file.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_chunk_trace(chunk: dict) -> dict:
    """
    Keep only retrieval metadata and scores.
    Do not include chunk content.
    """
    return {
        "chunk_id": chunk.get("chunk_id"),
        "doc_id": chunk.get("doc_id"),
        "department": chunk.get("department"),
        "access_level": chunk.get("access_level"),
        "rrf_score": chunk.get("rrf_score"),
        "semantic_similarity_score": chunk.get(
            "semantic_similarity_score"
        ),
        "bm25_score": chunk.get("bm25_score"),
        "semantic_rank": chunk.get("semantic_rank"),
        "bm25_rank": chunk.get("bm25_rank"),
        "retrieval_sources": chunk.get("retrieval_sources", [])
    }
