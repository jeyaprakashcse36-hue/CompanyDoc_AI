from app.retrieval.hybrid_search import hybrid_search

question = "What was the company's Q3 revenue?"

for role in [
    "intern",
    "employee",
    "finance_manager",
    "executive"
]:
    results = hybrid_search(
        question,
        role,
        top_k=5
    )

    print(f"\nRole: {role}")
    print(f"Hybrid results: {len(results)}")

    for result in results:
        print(
            result["doc_id"],
            "|",
            result["title"],
            "| RRF:",
            round(result["rrf_score"], 6),
            "| Sources:",
            result["retrieval_sources"]
        )
