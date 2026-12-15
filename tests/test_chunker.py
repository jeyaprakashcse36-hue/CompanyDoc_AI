import pytest

from app.ingestion.chunker import chunk_document
from app.ingestion.loaders import DocumentBlock
from app.ingestion.metadata import (
    AccessLevel,
    DocumentMetadata,
    UserRole,
)


@pytest.fixture
def metadata():
    return DocumentMetadata(
        doc_id="eng-test-001",
        title="Engineering Standards",
        department="engineering",
        file_type="md",
        access_level=AccessLevel.INTERNAL,
        allowed_roles=[
            UserRole.EMPLOYEE,
            UserRole.FINANCE_MANAGER,
            UserRole.EXECUTIVE,
        ],
        source_path="data/engineering/test.md",
    )


@pytest.fixture
def sample_blocks():
    return [
        DocumentBlock(
            text="Engineering Standards",
            block_type="heading",
            heading_path=("Engineering Standards",),
        ),
        DocumentBlock(
            text="All APIs must use versioned endpoints. "
                 "Requests and responses must follow the standard JSON schema.",
            block_type="paragraph",
            heading_path=("Engineering Standards", "API Rules"),
        ),
        DocumentBlock(
            text="| Rule | Requirement |\n| Version | Required |",
            block_type="table",
            heading_path=("Engineering Standards", "API Rules"),
        ),
    ]


def test_chunking_preserves_document_metadata(metadata, sample_blocks):
    chunks = chunk_document(sample_blocks, metadata)

    assert chunks
    for chunk in chunks:
        assert chunk.doc_id == metadata.doc_id
        assert chunk.title == metadata.title
        assert chunk.department == metadata.department
        assert chunk.access_level == "internal"
        assert "employee" in chunk.allowed_roles


def test_chunking_preserves_heading_path(metadata, sample_blocks):
    chunks = chunk_document(sample_blocks, metadata)

    assert any(
        chunk.heading_path == ["Engineering Standards", "API Rules"]
        for chunk in chunks
    )
    assert any(
        "Engineering Standards > API Rules" in chunk.content
        for chunk in chunks
    )


def test_chunk_size_is_respected(metadata):
    blocks = [
        DocumentBlock(
            text=" ".join(["company"] * 300),
            block_type="paragraph",
            heading_path=("Company Policy",),
        )
    ]

    chunks = chunk_document(
        blocks,
        metadata,
        chunk_size=200,
        overlap=30,
    )

    assert len(chunks) > 1
    assert all(len(chunk.content) <= 200 for chunk in chunks)


def test_overlap_is_present_between_chunks(metadata):
    blocks = [
        DocumentBlock(
            text=" ".join(f"word{i}" for i in range(100)),
            block_type="paragraph",
            heading_path=("Long Section",),
        )
    ]

    chunks = chunk_document(
        blocks,
        metadata,
        chunk_size=100,
        overlap=20,
    )

    assert len(chunks) > 1

    # Consecutive chunks should share some text.
    assert any(
        word in chunks[1].content
        for word in chunks[0].content.split()[-5:]
    )


def test_chunk_ids_are_unique_and_deterministic(metadata, sample_blocks):
    first_run = chunk_document(sample_blocks, metadata)
    second_run = chunk_document(sample_blocks, metadata)

    first_ids = [chunk.chunk_id for chunk in first_run]
    second_ids = [chunk.chunk_id for chunk in second_run]

    assert len(first_ids) == len(set(first_ids))
    assert first_ids == second_ids


def test_table_content_is_preserved(metadata, sample_blocks):
    chunks = chunk_document(sample_blocks, metadata)

    assert any(
        "Requirement" in chunk.content and "Version" in chunk.content
        for chunk in chunks
    )


def test_invalid_chunk_configuration_is_rejected(metadata, sample_blocks):
    with pytest.raises(ValueError):
        chunk_document(
            sample_blocks,
            metadata,
            chunk_size=100,
            overlap=100,
        )


def test_restricted_metadata_is_preserved(metadata, sample_blocks):
    metadata.access_level = AccessLevel.RESTRICTED
    metadata.allowed_roles = []

    chunks = chunk_document(sample_blocks, metadata)

    assert chunks
    assert all(chunk.access_level == "restricted" for chunk in chunks)
    assert all(chunk.allowed_roles == [] for chunk in chunks)
