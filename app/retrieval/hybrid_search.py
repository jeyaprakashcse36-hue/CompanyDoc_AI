from app.config import settings
from app.ingestion.metadata import UserRole
from app.retrieval.semantic_search import semantic_search
from app.retrieval.bm25_search import bm25_search


RRF_K = 60


def reciprocal_rank_fusion(
    semantic_results: list[dict],
    keyword_results: list[dict],
    top_k: int = settings.TOP_K,
    rrf_k: int = RRF_K
) -> list[dict]:
    """
    Combine semantic and BM25 rankings using Reciprocal Rank Fusion.

    Formula:
        RRF(d) = sum(1 / (k + rank(d)))

    Ranks start at 1.
    """
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    if rrf_k < 1:
        raise ValueError("rrf_k must be at least 1.")

    combined = {}

    retrieval_lists = [
        ("semantic", semantic_results),
        ("bm25", keyword_results)
    ]

    for method, results in retrieval_lists:
        seen_in_method = set()

        for rank, result in enumerate(results, start=1):
            chunk_id = result.get("chunk_id")

            if not chunk_id:
                raise ValueError(
                    f"{method} result is missing chunk_id."
                )

            if chunk_id in seen_in_method:
                raise ValueError(
                    f"Duplicate chunk_id in {method} results: {chunk_id}"
                )

            seen_in_method.add(chunk_id)

            if chunk_id not in combined:
                combined[chunk_id] = {
                    "chunk_id": chunk_id,
                    "doc_id": result["doc_id"],
                    "title": result["title"],
                    "department": result["department"],
                    "access_level": result["access_level"],
                    "heading_path": result.get("heading_path", ""),
                    "content": result["content"],
                    "rrf_score": 0.0,
                    "semantic_rank": None,
                    "bm25_rank": None,
                    "semantic_similarity_score": None,
                    "bm25_score": None,
                    "retrieval_sources": []
                }

            item = combined[chunk_id]

            # Ensure both retrieval systems refer to the same chunk.
            if (
                item["doc_id"] != result["doc_id"]
                or item["content"] != result["content"]
            ):
                raise ValueError(
                    f"Inconsistent content for chunk: {chunk_id}"
                )

            item["rrf_score"] += 1.0 / (rrf_k + rank)
            item["retrieval_sources"].append(method)

            if method == "semantic":
                item["semantic_rank"] = rank
                item["semantic_similarity_score"] = result.get(
                    "similarity_score"
                )

            elif method == "bm25":
                item["bm25_rank"] = rank
                item["bm25_score"] = result.get("bm25_score")

    ranked_results = sorted(
        combined.values(),
        key=lambda item: item["rrf_score"],
        reverse=True
    )

    for item in ranked_results:
        item["retrieval_sources"] = sorted(
            set(item["retrieval_sources"])
        )

    return ranked_results[:top_k]


def hybrid_search(
    question: str,
    user_role: str,
    top_k: int = settings.TOP_K
) -> list[dict]:
    """
    Run permission-filtered semantic and BM25 retrieval,
    then combine their rankings using RRF.
    """
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    try:
        role = UserRole(user_role)
    except ValueError as exc:
        raise ValueError(f"Invalid user role: {user_role}") from exc

    # Each retrieval system independently enforces permissions.
    semantic_results = semantic_search(
        question,
        role.value,
        top_k=top_k
    )

    keyword_results = bm25_search(
        question,
        role.value,
        top_k=top_k
    )

    fused_results = reciprocal_rank_fusion(
        semantic_results,
        keyword_results,
        top_k=top_k
    )

    # Final defense-in-depth check.
    # Restricted chunks must never reach the QA engine.
    for result in fused_results:
        if result["access_level"] == "restricted":
            raise PermissionError(
                "Restricted content detected in hybrid retrieval."
            )

    return fused_results
