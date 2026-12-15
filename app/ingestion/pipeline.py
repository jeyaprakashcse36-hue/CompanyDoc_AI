import json
from dataclasses import asdict
from pathlib import Path

from app.config import settings
from app.ingestion.chunker import chunk_document
from app.ingestion.loaders import load_document
from app.ingestion.metadata import (
    AccessLevel,
    DocumentMetadata,
    UserRole,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "manifest.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "storage" / "indexes" / "chunks.jsonl"
DEFAULT_ERRORS = PROJECT_ROOT / "storage" / "indexes" / "ingestion_errors.json"


def read_manifest(manifest_path: Path = DEFAULT_MANIFEST) -> list[dict]:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8-sig") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError("Manifest must contain a JSON list")

    return data


def build_metadata(entry: dict) -> DocumentMetadata:
    required_fields = [
        "doc_id",
        "title",
        "department",
        "file_type",
        "source_path",
    ]

    missing = [
        field for field in required_fields
        if not entry.get(field)
    ]

    if missing:
        raise ValueError(
            f"Manifest entry is missing required fields: {missing}"
        )

    # Default-deny: absent access rules must never become public.
    access_value = entry.get("access_level") or "restricted"
    allowed_values = entry.get("allowed_roles") or []

    return DocumentMetadata(
        doc_id=entry["doc_id"],
        title=entry["title"],
        department=entry["department"],
        file_type=entry["file_type"],
        access_level=AccessLevel(access_value),
        allowed_roles=[UserRole(role) for role in allowed_values],
        source_path=entry["source_path"],
    )


def resolve_source_path(source_path: str) -> Path:
    path = Path(source_path.replace("\\", "/"))

    if path.is_absolute():
        resolved = path.resolve()
    else:
        resolved = (PROJECT_ROOT / path).resolve()

    # Prevent manifest paths from reading outside the project.
    try:
        resolved.relative_to(PROJECT_ROOT.resolve())
    except ValueError:
        raise ValueError(
            f"Document path is outside the project directory: {source_path}"
        )

    return resolved


def ingest_all_documents(
    manifest_path: Path = DEFAULT_MANIFEST,
    output_path: Path = DEFAULT_OUTPUT,
    errors_path: Path = DEFAULT_ERRORS,
    chunk_size: int = settings.CHUNK_SIZE,
    overlap: int = settings.CHUNK_OVERLAP,
) -> dict:
    manifest = read_manifest(manifest_path)

    all_chunks = []
    errors = []
    processed_documents = 0

    seen_doc_ids = set()

    for entry in manifest:
        doc_id = entry.get("doc_id", "<unknown>")

        try:
            if doc_id in seen_doc_ids:
                raise ValueError(f"Duplicate doc_id: {doc_id}")

            metadata = build_metadata(entry)
            seen_doc_ids.add(metadata.doc_id)

            source_path = resolve_source_path(metadata.source_path)

            if source_path.suffix.lower().lstrip(".") != metadata.file_type.lower():
                raise ValueError(
                    f"file_type '{metadata.file_type}' does not match "
                    f"file extension '{source_path.suffix}'"
                )

            blocks = load_document(source_path)

            chunks = chunk_document(
                blocks=blocks,
                metadata=metadata,
                chunk_size=chunk_size,
                overlap=overlap,
            )

            if not chunks:
                raise ValueError("Document produced zero chunks")

            all_chunks.extend(chunks)
            processed_documents += 1

        except Exception as exc:
            errors.append({
                "doc_id": doc_id,
                "source_path": entry.get("source_path"),
                "error": str(exc),
            })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    errors_path.parent.mkdir(parents=True, exist_ok=True)

    # Write JSONL: one independently readable chunk per line.
    with output_path.open("w", encoding="utf-8") as file:
        for chunk in all_chunks:
            file.write(
                json.dumps(asdict(chunk), ensure_ascii=False) + "\n"
            )

    with errors_path.open("w", encoding="utf-8") as file:
        json.dump(errors, file, indent=2, ensure_ascii=False)

    return {
        "total_documents": len(manifest),
        "processed_documents": processed_documents,
        "failed_documents": len(errors),
        "total_chunks": len(all_chunks),
        "output_path": str(output_path),
        "errors_path": str(errors_path),
        "errors": errors,
    }
