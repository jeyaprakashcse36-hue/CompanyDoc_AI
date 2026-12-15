import json
from pathlib import Path

import pytest

from app.ingestion.loaders import load_document


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "data" / "manifest.json"


def get_manifest():
    with MANIFEST_PATH.open(encoding="utf-8") as file:
        return json.load(file)


def resolve_document_path(entry):
    path = Path(entry["source_path"].replace("\\", "/"))
    if not path.is_absolute():
        path = ROOT / path
    return path


def test_all_manifest_documents_can_be_loaded():
    manifest = get_manifest()

    assert len(manifest) == 32

    for entry in manifest:
        path = resolve_document_path(entry)
        blocks = load_document(path)

        assert blocks, f"No content extracted from {path.name}"
        assert any(block.text.strip() for block in blocks)


def test_all_supported_formats_are_present():
    extensions = {
        resolve_document_path(entry).suffix.lower()
        for entry in get_manifest()
    }

    assert extensions == {".md", ".docx", ".pdf"}



def test_markdown_headings_and_tables_are_preserved(tmp_path):
    sample = tmp_path / "sample.md"
    sample.write_text(
        "# Company Policy\n\n"
        "## Approval Rules\n\n"
        "Expenses require approval.\n\n"
        "| Rule | Value |\n"
        "|---|---|\n"
        "| Limit | 500 |\n",
        encoding="utf-8",
    )

    blocks = load_document(sample)

    assert any(
        block.block_type == "heading"
        and block.text == "Company Policy"
        for block in blocks
    )
    assert any(
        block.block_type == "table"
        and "Limit" in block.text
        for block in blocks
    )
    assert any(
        block.heading_path == ("Company Policy", "Approval Rules")
        for block in blocks
    )



def test_docx_tables_are_preserved():
    entry = next(
        item for item in get_manifest()
        if resolve_document_path(item).suffix.lower() == ".docx"
    )
    blocks = load_document(resolve_document_path(entry))

    assert any(block.block_type == "table" for block in blocks)


def test_pdf_blocks_include_page_numbers():
    entry = next(
        item for item in get_manifest()
        if resolve_document_path(item).suffix.lower() == ".pdf"
    )
    blocks = load_document(resolve_document_path(entry))

    assert blocks
    assert all(block.page_number is not None for block in blocks)


def test_unsupported_format_is_rejected(tmp_path):
    file_path = tmp_path / "sample.xlsx"
    file_path.write_text("sample")

    with pytest.raises(ValueError, match="Unsupported document format"):
        load_document(file_path)


def test_missing_file_is_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_document(tmp_path / "missing.pdf")
