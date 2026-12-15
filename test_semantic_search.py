from app.retrieval.semantic_search import semantic_search

question = "What was the company's Q3 revenue?"

for role in [
    "intern",
    "employee",
    "finance_manager",
    "executive"
]:
    results = semantic_search(question, role, top_k=5)

    print(f"\nRole: {role}")
    print(f"Results: {len(results)}")

    for result in results:
        print(
            result["doc_id"],
            "|",
            result["title"],
            "| similarity:",
            round(result["similarity_score"], 4)
        )
