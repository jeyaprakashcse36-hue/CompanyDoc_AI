from app.generation import qa_engine


SAMPLE_CHUNK = {
    "doc_id": "fin001",
    "chunk_id": "chunk001",
    "title": "Quarterly Revenue Report",
    "department": "finance",
    "heading_path": "Financial Performance > Q3",
    "content": "The company's Q3 revenue was $2.4 million.",
    "semantic_similarity_score": 0.80,
    "bm25_score": 8.5,
    "rrf_score": 0.03
}


def test_answer_question_with_valid_evidence(monkeypatch):
    monkeypatch.setattr(
        qa_engine,
        "hybrid_search",
        lambda **kwargs: [SAMPLE_CHUNK]
    )

    monkeypatch.setattr(
        qa_engine,
        "generate_response",
        lambda prompt: (
            "The company's Q3 revenue was $2.4 million "
            "[fin001:chunk001]"
        )
    )

    result = qa_engine.answer_question(
        "What was the company's Q3 revenue?",
        "finance_manager"
    )

    assert "$2.4 million" in result["answer"]
    assert result["user_role"] == "finance_manager"
    assert result["citations"] == [
        {"doc_id": "fin001", "chunk_id": "chunk001"}
    ]


def test_unsupported_question_does_not_call_gemini(monkeypatch):
    monkeypatch.setattr(
        qa_engine,
        "hybrid_search",
        lambda **kwargs: []
    )

    def unexpected_gemini_call(prompt):
        raise AssertionError("Gemini must not be called.")

    monkeypatch.setattr(
        qa_engine,
        "generate_response",
        unexpected_gemini_call
    )

    result = qa_engine.answer_question(
        "What is the company's Mars exploration budget?",
        "employee"
    )

    assert result["answer"] == qa_engine.ABSTENTION
    assert result["citations"] == []
    assert result["evidence_chunk_count"] == 0


def test_low_relevance_evidence_is_rejected(monkeypatch):
    irrelevant_chunk = {
        **SAMPLE_CHUNK,
        "semantic_similarity_score": 0.20,
        "bm25_score": 1.0
    }

    monkeypatch.setattr(
        qa_engine,
        "hybrid_search",
        lambda **kwargs: [irrelevant_chunk]
    )

    monkeypatch.setattr(
        qa_engine,
        "generate_response",
        lambda prompt: "This should never be called."
    )

    result = qa_engine.answer_question(
        "What is the company's Mars exploration budget?",
        "employee"
    )

    assert result["answer"] == qa_engine.ABSTENTION
    assert result["evidence_chunk_count"] == 0


def test_invented_citation_is_rejected(monkeypatch):
    monkeypatch.setattr(
        qa_engine,
        "hybrid_search",
        lambda **kwargs: [SAMPLE_CHUNK]
    )

    monkeypatch.setattr(
        qa_engine,
        "generate_response",
        lambda prompt: (
            "The Q3 revenue was $2.4 million "
            "[fake001:fakechunk]"
        )
    )

    result = qa_engine.answer_question(
        "What was the company's Q3 revenue?",
        "finance_manager"
    )

    assert result["answer"] == qa_engine.ABSTENTION
    assert result["citations"] == []


def test_intern_cannot_receive_restricted_retrieval_results(monkeypatch):
    # Simulate the permission-filtered retriever returning no evidence.
    monkeypatch.setattr(
        qa_engine,
        "hybrid_search",
        lambda **kwargs: []
    )

    monkeypatch.setattr(
        qa_engine,
        "generate_response",
        lambda prompt: "This should never be called."
    )

    result = qa_engine.answer_question(
        "What was the company's Q3 revenue?",
        "intern"
    )

    assert result["answer"] == qa_engine.ABSTENTION
    assert result["citations"] == []


def test_invalid_role_is_rejected():
    try:
        qa_engine.answer_question(
            "What was the Q3 revenue?",
            "unauthorized_role"
        )
        assert False, "Expected ValueError for invalid role."
    except ValueError as exc:
        assert "Invalid user role" in str(exc)


def test_empty_question_is_rejected():
    try:
        qa_engine.answer_question("", "employee")
        assert False, "Expected ValueError for empty question."
    except ValueError as exc:
        assert "Question cannot be empty" in str(exc)

def test_mixed_valid_and_fake_citations_are_rejected(monkeypatch):
    monkeypatch.setattr(
        qa_engine,
        "hybrid_search",
        lambda **kwargs: [SAMPLE_CHUNK]
    )

    monkeypatch.setattr(
        qa_engine,
        "generate_response",
        lambda prompt: (
            "Revenue was $2.4 million "
            "[fin001:chunk001] [fake001:fakechunk]"
        )
    )

    result = qa_engine.answer_question(
        "What was the company's Q3 revenue?",
        "finance_manager"
    )

    assert result["answer"] == qa_engine.ABSTENTION
    assert result["citations"] == []
def test_multiple_citations_inside_one_bracket_are_accepted():
    second_chunk = {
        **SAMPLE_CHUNK,
        "doc_id": "eng002",
        "chunk_id": "chunk002"
    }

    answer = (
        "Production deployment requires approval "
        "[fin001:chunk001, eng002:chunk002]."
    )

    citations = qa_engine.extract_valid_citations(
        answer,
        [SAMPLE_CHUNK, second_chunk]
    )

    assert citations == [
        {"doc_id": "fin001", "chunk_id": "chunk001"},
        {"doc_id": "eng002", "chunk_id": "chunk002"}
    ]


def test_multiple_citations_in_separate_brackets_are_accepted():
    second_chunk = {
        **SAMPLE_CHUNK,
        "doc_id": "eng002",
        "chunk_id": "chunk002"
    }

    answer = (
        "The policy requires approval "
        "[fin001:chunk001] [eng002:chunk002]."
    )

    citations = qa_engine.extract_valid_citations(
        answer,
        [SAMPLE_CHUNK, second_chunk]
    )

    assert len(citations) == 2


def test_valid_and_fake_citations_in_same_bracket_are_rejected():
    answer = (
        "Production deployment requires approval "
        "[fin001:chunk001, fake001:unknown001]."
    )

    citations = qa_engine.extract_valid_citations(
        answer,
        [SAMPLE_CHUNK]
    )

    assert citations == []
