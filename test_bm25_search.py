from app.retrieval.bm25_search import bm25_search

question = "What was the company's Q3 revenue?"

for role in [
    "intern",
    "employee",
    "finance_manager",
    "executive"
]:
    results = bm25_search(question, role, top_k=5)

    print(f"\nRole: {role}")
    print(f"Results: {len(results)}")

    for result in results:
        print(
            result["doc_id"],
            "|",
            result["title"],
            "| BM25 score:",
            round(result["bm25_score"], 4)
        )
