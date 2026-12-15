from app.retrieval.hybrid_search import hybrid_search
from app.generation.qa_engine import select_evidence, build_prompt
from app.generation.llm_client import generate_response

question = "What approval is required for production deployment? Cite the source."
user_role = "employee"

print("\n========== RETRIEVAL ==========")

retrieved = hybrid_search(
    question=question,
    user_role=user_role,
    top_k=5
)

evidence = select_evidence(retrieved)

print(f"Retrieved chunks : {len(retrieved)}")
print(f"Selected evidence: {len(evidence)}")

for index, chunk in enumerate(evidence, start=1):
    print(f"\nEvidence {index}")
    print(f"Document : {chunk['doc_id']}")
    print(f"Chunk    : {chunk['chunk_id']}")
    print(f"Semantic : {chunk.get('semantic_similarity_score')}")
    print(f"BM25     : {chunk.get('bm25_score')}")
    print(f"Content  : {chunk['content']}")

print("\n========== GEMINI RAW RESPONSE ==========")

prompt = build_prompt(question, evidence)

try:
    raw_answer = generate_response(prompt)
    print("\nRaw response:")
    print(repr(raw_answer))
except Exception as exc:
    print(f"\nGemini error: {type(exc).__name__}: {exc}")

print("\n========== DIAGNOSTIC COMPLETE ==========")
