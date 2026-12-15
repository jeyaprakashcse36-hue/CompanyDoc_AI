import json

from app.tracing.trace_logger import (
    create_trace_id,
    write_trace,
    build_chunk_trace
)


def test_trace_ids_are_unique():
    first = create_trace_id()
    second = create_trace_id()

    assert first != second
    assert len(first) == 36


def test_trace_is_written_as_jsonl(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "app.tracing.trace_logger.settings.TRACE_DIRECTORY",
        tmp_path
    )

    trace = {
        "trace_id": create_trace_id(),
        "question": "Test question",
        "user_role": "employee",
        "status": "success"
    }

    write_trace(trace)

    trace_file = tmp_path / "qa_traces.jsonl"

    assert trace_file.exists()

    records = [
        json.loads(line)
        for line in trace_file.read_text(encoding="utf-8").splitlines()
    ]

    assert len(records) == 1
    assert records[0]["trace_id"] == trace["trace_id"]


def test_chunk_trace_does_not_store_content():
    chunk = {
        "chunk_id": "chunk001",
        "doc_id": "fin001",
        "department": "finance",
        "access_level": "finance",
        "content": "Confidential revenue information",
        "rrf_score": 0.03,
        "semantic_similarity_score": 0.8,
        "bm25_score": 8.5,
        "semantic_rank": 1,
        "bm25_rank": 2,
        "retrieval_sources": ["semantic", "bm25"]
    }

    record = build_chunk_trace(chunk)

    assert "content" not in record
    assert "Confidential revenue information" not in str(record)
    assert record["doc_id"] == "fin001"


def test_multiple_traces_append_to_same_file(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "app.tracing.trace_logger.settings.TRACE_DIRECTORY",
        tmp_path
    )

    write_trace({"trace_id": "trace-1"})
    write_trace({"trace_id": "trace-2"})

    trace_file = tmp_path / "qa_traces.jsonl"
    lines = trace_file.read_text(encoding="utf-8").splitlines()

    assert len(lines) == 2
