from app.retrieval.semantic_search import semantic_search

question = "What was the company's Q3 revenue?"

roles = [
    "intern",
    "employee",
    "finance_manager",
    "executive"
]

for role in roles:
    results = semantic_search(question, role, top_k=5)

    for result in results:
        assert result["doc_id"] != "fin001" or role in [
            "finance_manager",
            "executive"
        ], f"Permission leak: {role} retrieved fin001"

    print(f"PASS: {role} returned {len(results)} authorized results")

intern_results = semantic_search(question, "intern", top_k=5)

assert all(
    result["doc_id"] != "fin001"
    for result in intern_results
), "Intern accessed restricted quarterly revenue report"

print("\nAll semantic retrieval permission tests passed.")
