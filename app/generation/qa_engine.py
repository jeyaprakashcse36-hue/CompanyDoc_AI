import re
from time import perf_counter

from app.ingestion.metadata import UserRole
from app.retrieval.hybrid_search import hybrid_search
from app.generation.llm_client import generate_response
from app.tracing.trace_logger import (
    create_trace_id,
    write_trace,
    build_chunk_trace
)


ABSTENTION = "I don't have enough information."

MIN_SEMANTIC_SIMILARITY = 0.45
MIN_BM25_SCORE = 4.0
MAX_EVIDENCE_CHUNKS = 5


def validate_question_and_role(question: str, user_role: str) -> UserRole:
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    try:
        return UserRole(user_role)
    except ValueError as exc:
        raise ValueError(f"Invalid user role: {user_role}") from exc


def is_relevant_evidence(chunk: dict) -> bool:
    semantic_score = chunk.get("semantic_similarity_score")
    bm25_score = chunk.get("bm25_score")

    semantic_match = (
        semantic_score is not None
        and semantic_score >= MIN_SEMANTIC_SIMILARITY
    )

    keyword_match = (
        bm25_score is not None
        and bm25_score >= MIN_BM25_SCORE
    )

    return semantic_match or keyword_match


def select_evidence(retrieved_chunks: list[dict]) -> list[dict]:
    relevant = [
        chunk for chunk in retrieved_chunks
        if is_relevant_evidence(chunk)
    ]
    return relevant[:MAX_EVIDENCE_CHUNKS]


def build_prompt(question: str, evidence: list[dict]) -> str:
    evidence_sections = []

    for index, chunk in enumerate(evidence, start=1):
        heading = chunk.get("heading_path") or "No heading available"

        evidence_sections.append(
            f"""
Evidence {index}
Document ID: {chunk['doc_id']}
Chunk ID: {chunk['chunk_id']}
Title: {chunk['title']}
Department: {chunk['department']}
Section: {heading}

Content:
{chunk['content']}
"""
        )

    evidence_text = "\n".join(evidence_sections)

    return f"""
You are an enterprise company-document question-answering assistant.

Answer the user's question using ONLY the evidence provided below.

SECURITY AND ACCURACY RULES:
1. Never use outside knowledge or make assumptions.
2. Do not invent facts, numbers, dates, policies, or explanations.
3. If the evidence does not answer the question, respond exactly:
   {ABSTENTION}
4. Cite factual claims using this exact format:
   [doc_id:chunk_id]
5. Use only document IDs and chunk IDs provided in the evidence.
6. Never invent or modify a citation.
7. Do not reveal information that is not present in the evidence.
8. Give a clear and concise answer.

USER QUESTION:
{question}

AUTHORIZED RETRIEVED EVIDENCE:
{evidence_text}

ANSWER:
""".strip()


def extract_valid_citations(
    answer: str,
    evidence: list[dict]
) -> list[dict]:
    allowed = {
        (chunk["doc_id"], chunk["chunk_id"])
        for chunk in evidence
    }

    # Supports both [doc_id:chunk_id] and
    # [doc_id:chunk_id, doc_id:chunk_id].
    bracket_groups = re.findall(r"\[([^\[\]]+)\]", answer)

    if not bracket_groups:
        return []

    found = []

    for group in bracket_groups:
        references = group.split(",")

        for item in references:
            match = re.fullmatch(
                r"\s*([A-Za-z0-9_-]+)\s*:\s*([A-Za-z0-9_-]+)\s*",
                item
            )

            # Reject malformed or non-citation bracket contents.
            if not match:
                return []

            found.append((match.group(1), match.group(2)))

    if not found:
        return []

    # Reject the entire answer if even one citation is fabricated.
    if any(reference not in allowed for reference in found):
        return []

    citations = []
    seen = set()

    for doc_id, chunk_id in found:
        reference = (doc_id, chunk_id)

        if reference not in seen:
            citations.append({
                "doc_id": doc_id,
                "chunk_id": chunk_id
            })
            seen.add(reference)

    return citations

def answer_question(question: str, user_role: str) -> dict:
    total_start = perf_counter()
    trace_id = create_trace_id()
    stage_latencies = {}
    validation_start = perf_counter()
    role = validate_question_and_role(question, user_role)
    stage_latencies["validation_ms"] = round(
        (perf_counter() - validation_start) * 1000, 2
    )

    timings = {
        "validation_ms": 0.0,
        "retrieval_ms": 0.0,
        "evidence_selection_ms": 0.0,
        "generation_ms": 0.0,
        "citation_validation_ms": 0.0
    }

    role = None
    retrieved_chunks = []
    evidence = []
    prompt = None
    answer = ABSTENTION
    citations = []
    status = "success"
    error = None

    try:
        stage_start = perf_counter()
        role = validate_question_and_role(question, user_role)
        timings["validation_ms"] = (
            perf_counter() - stage_start
        ) * 1000

        stage_start = perf_counter()
        retrieved_chunks = hybrid_search(
            question=question.strip(),
            user_role=role.value,
            top_k=5
        )
        timings["retrieval_ms"] = (
            perf_counter() - stage_start
        ) * 1000

        stage_start = perf_counter()
        evidence = select_evidence(retrieved_chunks)
        timings["evidence_selection_ms"] = (
            perf_counter() - stage_start
        ) * 1000

        if evidence:
            prompt = build_prompt(question.strip(), evidence)

            stage_start = perf_counter()
            generated_answer = generate_response(prompt).strip()
            timings["generation_ms"] = (
                perf_counter() - stage_start
            ) * 1000

            if generated_answer:
                answer = generated_answer

            if answer != ABSTENTION:
                stage_start = perf_counter()
                citations = extract_valid_citations(answer, evidence)
                timings["citation_validation_ms"] = (
                    perf_counter() - stage_start
                ) * 1000

                if not citations:
                    answer = ABSTENTION

        if answer == ABSTENTION:
            citations = []

    except Exception as exc:
        status = "error"
        error = {
            "type": type(exc).__name__,
            "message": str(exc)
        }
        answer = ABSTENTION
        citations = []

    total_ms = (perf_counter() - total_start) * 1000

    result = {
        "trace_id": trace_id,
        "question": question,
        "user_role": role.value if role else user_role,
        "answer": answer,
        "citations": citations,
        "retrieved_chunk_count": len(retrieved_chunks),
        "evidence_chunk_count": len(evidence),
        "latency_ms": round(total_ms, 3)
    }

    trace = {
        "trace_id": trace_id,
        "question": question,
        "user_role": role.value if role else user_role,
        "status": status,
        "permission_filter": {
            "enforced": True,
            "role": role.value if role else user_role,
            "filter_location": "semantic_search_and_bm25_search"
        },
        "retrieved_chunks": [
            build_chunk_trace(chunk)
            for chunk in retrieved_chunks
        ],
        "evidence_chunks": [
            {
                "doc_id": chunk["doc_id"],
                "chunk_id": chunk["chunk_id"]
            }
            for chunk in evidence
        ],
        "prompt_template": "enterprise_qa_grounded_v1",
        "prompt_included_chunk_ids": [
            chunk["chunk_id"] for chunk in evidence
        ],
        "answer": answer,
        "citations": citations,
        "latency": {
            **{
                key: round(value, 3)
                for key, value in timings.items()
            },
            "total_ms": round(total_ms, 3)
        },
        "error": error
    }

    try:
        write_trace(trace)
    except Exception as exc:
        # Audit failure must not silently pass as a successful audited request.
        result["trace_logging_error"] = type(exc).__name__

    return result
