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

    for result in results:
        assert result["access_level"] != "restricted"

        if role in ["intern", "employee"]:
            assert result["doc_id"] != "fin001", (
                f"Permission leak detected for {role}"
            )

    print(
        f"PASS: {role} - "
        f"{len(results)} authorized hybrid results"
    )

print("\nAll hybrid retrieval permission tests passed.")
