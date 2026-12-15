from app.config import settings
from app.ingestion.metadata import UserRole
from app.retrieval.embeddings import embed_query
from app.retrieval.vector_store import get_vector_collection


def semantic_search(
    question: str,
    user_role: str,
    top_k: int = settings.TOP_K
) -> list[dict]:
    """
    Search ChromaDB using semantic similarity.

    Authorization is enforced inside the database query,
    before document text is returned.
    """
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    try:
        role = UserRole(user_role)
    except ValueError as exc:
        raise ValueError(f"Invalid user role: {user_role}") from exc

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    query_vector = embed_query(question)

    collection = get_vector_collection()

    # Mandatory database-level permission filter.
    permission_filter = {
        f"allow_{role.value}": True
    }

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
        where=permission_filter,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved = []

    ids = results.get("ids", [[]])[0]
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for chunk_id, content, metadata, distance in zip(
        ids,
        documents,
        metadatas,
        distances
    ):
        # Defensive verification of the returned metadata.
        # This is not a replacement for the database filter.
        if metadata.get(f"allow_{role.value}") is not True:
            raise PermissionError(
                "Unauthorized chunk returned by vector database."
            )

        retrieved.append({
            "chunk_id": chunk_id,
            "doc_id": metadata["doc_id"],
            "title": metadata["title"],
            "department": metadata["department"],
            "access_level": metadata["access_level"],
            "heading_path": metadata.get("heading_path", ""),
            "content": content,
            "distance": float(distance),
            "similarity_score": 1.0 - float(distance),
            "retrieval_method": "semantic"
        })

    return retrieved
