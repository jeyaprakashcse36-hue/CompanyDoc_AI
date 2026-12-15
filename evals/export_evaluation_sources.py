
import sys
import json
from pathlib import Path
from dataclasses import asdict

# Configure project root BEFORE importing app
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ingestion.loaders import load_document
from app.ingestion.pipeline import (
    read_manifest,
    build_metadata,
    resolve_source_path,
)
from app.ingestion.chunker import chunk_document

OUTPUT_FILE = PROJECT_ROOT / "evals" / "document_inventory.json"


def export_inventory():
    manifest = read_manifest()
    inventory = []

    for entry in manifest:
        metadata = build_metadata(entry)
        source_path = resolve_source_path(metadata.source_path)

        blocks = load_document(source_path)
        chunks = chunk_document(
            blocks=blocks,
            metadata=metadata,
        )

        inventory.append({
            "doc_id": metadata.doc_id,
            "title": metadata.title,
            "department": metadata.department,
            "access_level": metadata.access_level.value,
            "allowed_roles": [
                role.value for role in metadata.allowed_roles
            ],
            "file_type": metadata.file_type,
            "blocks": [asdict(block) for block in blocks],
            "chunks": [asdict(chunk) for chunk in chunks],
        })

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        json.dump(
            inventory,
            file,
            indent=2,
            ensure_ascii=False,
        )

    total_chunks = sum(
        len(document["chunks"]) for document in inventory
    )

    print("\n========== EVALUATION SOURCE EXPORT ==========")
    print(f"Documents exported : {len(inventory)}")
    print(f"Total chunks       : {total_chunks}")
    print(f"Output file        : {OUTPUT_FILE}")
    print("Status             : SUCCESS")


if __name__ == "__main__":
    export_inventory()
