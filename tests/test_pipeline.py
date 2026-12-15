import json

from pathlib import Path

import pytest

from app.ingestion.pipeline import (
    build_metadata,
    ingest_all_documents,
    resolve_source_path,
)


ROOT = Path(__file__).resolve().parents[1]


def test_manifest_metadata_defaults_to_restricted():
    entry = {
        "doc_id": "test001",
        "title": "Test Document",
        "department": "engineering",
        "file_type": "md",
        "source_path": "data/engineering/test001.md",
    }

    metadata = build_metadata(entry)

    assert metadata.access_level.value == "restricted"
    assert metadata.allowed_roles == []


def test_missing_access_rules_do_not_become_public():
    entry = {
        "doc_id": "test002",
        "title": "Restricted Document",
        "department": "finance",
        "file_type": "pdf",
        "source_path": "data/finance/test002.pdf",
        "access_level": None,
        "allowed_roles": [],
    }

    metadata = build_metadata(entry)

    assert metadata.access_level.value == "restricted"
    assert metadata.allowed_roles == []


def test_paths_outside_project_are_rejected():
    with pytest.raises(ValueError, match="outside the project"):
        resolve_source_path("../../outside-file.pdf")


def test_full_dataset_ingestion(tmp_path):
    output_file = tmp_path / "chunks.jsonl"
    errors_file = tmp_path / "errors.json"

    result = ingest_all_documents(
        manifest_path=ROOT / "data" / "manifest.json",
        output_path=output_file,
        errors_path=errors_file,
    )

    assert result["total_documents"] == 32
    assert result["processed_documents"] == 32
    assert result["failed_documents"] == 0
    assert result["total_chunks"] > 0

    assert output_file.exists()
    assert errors_file.exists()

    with output_file.open(encoding="utf-8") as file:
        chunks = [json.loads(line) for line in file if line.strip()]

    assert len(chunks) == result["total_chunks"]

    assert all(chunk["chunk_id"] for chunk in chunks)
    assert all(chunk["doc_id"] for chunk in chunks)
    assert all(chunk["content"] for chunk in chunks)

    # Finance chunks must retain their original access restrictions.
    finance_chunks = [
        chunk for chunk in chunks
        if chunk["doc_id"] == "fin001"
    ]

    assert finance_chunks
    assert all(
        chunk["access_level"] == "finance"
        for chunk in finance_chunks
    )
    assert all(
        set(chunk["allowed_roles"])
        == {"finance_manager", "executive"}
        for chunk in finance_chunks
    )


def test_ingestion_errors_file_is_valid_json(tmp_path):
    output_file = tmp_path / "chunks.jsonl"
    errors_file = tmp_path / "errors.json"

    ingest_all_documents(
        output_path=output_file,
        errors_path=errors_file,
    )

    errors = json.loads(errors_file.read_text(encoding="utf-8"))

    assert isinstance(errors, list)
    assert errors == []

def test_windows_style_manifest_paths_are_normalized():
    resolved = resolve_source_path(
        r"data\finance\fin001.md"
    )

    assert resolved == (
        ROOT / "data" / "finance" / "fin001.md"
    ).resolve()

    assert resolved.exists()
