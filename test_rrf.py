from app.retrieval.hybrid_search import reciprocal_rank_fusion


def make_result(chunk_id, doc_id, content):
    return {
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "title": "Test Document",
        "department": "engineering",
        "access_level": "internal",
        "heading_path": "Testing",
        "content": content
    }


semantic = [
    make_result("chunk_a", "eng001", "Content A"),
    make_result("chunk_b", "eng002", "Content B"),
    make_result("chunk_c", "eng003", "Content C")
]

bm25 = [
    make_result("chunk_b", "eng002", "Content B"),
    make_result("chunk_a", "eng001", "Content A"),
    make_result("chunk_d", "eng004", "Content D")
]

results = reciprocal_rank_fusion(
    semantic,
    bm25,
    top_k=5,
    rrf_k=60
)

for result in results:
    print(
        result["chunk_id"],
        "| RRF:",
        round(result["rrf_score"], 6),
        "| Sources:",
        result["retrieval_sources"]
    )

# chunk_a and chunk_b appear in both retrieval systems.
# Their combined scores should exceed chunk_c and chunk_d.

scores = {
    result["chunk_id"]: result["rrf_score"]
    for result in results
}

assert scores["chunk_a"] == (1 / 61) + (1 / 62)
assert scores["chunk_b"] == (1 / 62) + (1 / 61)
assert scores["chunk_a"] > scores["chunk_c"]
assert scores["chunk_b"] > scores["chunk_d"]

print("\nRRF mathematical tests passed.")
