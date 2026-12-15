import json
from app.ingestion.pipeline import ingest_all_documents
from app.retrieval.vector_store import index_documents


def main():
    print("=" * 65)
    print("ENTERPRISE RAG — CI DATA PREPARATION")
    print("=" * 65)

    ingestion = ingest_all_documents()

    print("\nIngestion results:")
    print(json.dumps({
        "total_documents": ingestion["total_documents"],
        "processed_documents": ingestion["processed_documents"],
        "failed_documents": ingestion["failed_documents"],
        "total_chunks": ingestion["total_chunks"]
    }, indent=2))

    if ingestion["failed_documents"] != 0:
        raise RuntimeError(
            "Document ingestion failed. CI preparation stopped."
        )

    if ingestion["processed_documents"] != 32:
        raise RuntimeError(
            "Expected 32 documents to be ingested."
        )

    indexing = index_documents()

    print("\nVector indexing results:")
    print(json.dumps(indexing, indent=2))

    if indexing["indexed_chunks"] != ingestion["total_chunks"]:
        raise RuntimeError(
            "Indexed chunk count does not match ingestion output."
        )

    print("\nPASSED: CI data preparation completed.")


if __name__ == "__main__":
    main()
