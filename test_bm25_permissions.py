from app.retrieval.bm25_search import (
    bm25_search,
    load_authorized_chunks
)

question = "What was the company's Q3 revenue?"

for role in [
    "intern",
    "employee",
    "finance_manager",
    "executive"
]:
    authorized_chunks = load_authorized_chunks(role)

    assert all(
        chunk["access_level"] != "restricted"
        for chunk in authorized_chunks
    ), f"Restricted content found for {role}"

    results = bm25_search(question, role, top_k=5)

    assert all(
        result["doc_id"] != "fin001"
        for result in results
    ) or role in ["finance_manager", "executive"], (
        f"Permission leak detected for {role}"
    )

    print(
        f"PASS: {role} - "
        f"{len(authorized_chunks)} authorized chunks, "
        f"{len(results)} search results"
    )

print("\nAll BM25 permission tests passed.")
