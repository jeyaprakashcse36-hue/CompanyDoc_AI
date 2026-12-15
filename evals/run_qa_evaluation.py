import argparse
import json
import re
import sys
from pathlib import Path
from time import perf_counter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings
from app.generation.qa_engine import answer_question, ABSTENTION


DATASET_PATH = PROJECT_ROOT / "evals" / "evaluation_dataset.json"
REPORT_PATH = PROJECT_ROOT / "evals" / "reports" / "qa_evaluation.json"
TRACE_PATH = Path(settings.TRACE_DIRECTORY) / "qa_traces.jsonl"


def normalize(value: str) -> str:
    return re.sub(r"\s+", " ", value.casefold()).strip()


def load_dataset() -> list[dict]:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    cases = dataset.get("cases", [])

    if not cases:
        raise ValueError("Evaluation dataset is empty.")

    return cases


def find_trace(trace_id: str) -> dict | None:
    if not TRACE_PATH.exists():
        return None

    matching_trace = None

    with TRACE_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            try:
                record = json.loads(line)
                if record.get("trace_id") == trace_id:
                    matching_trace = record
            except json.JSONDecodeError:
                continue

    return matching_trace


def evaluate_case(case: dict) -> dict:
    start = perf_counter()

    result = answer_question(
        question=case["question"],
        user_role=case["user_role"]
    )

    elapsed_ms = (perf_counter() - start) * 1000

    answer = result.get("answer", "")
    citations = result.get("citations", [])
    is_abstention = answer.strip() == ABSTENTION

    trace = find_trace(result.get("trace_id", ""))

    retrieved_chunks = (
        trace.get("retrieved_chunks", [])
        if trace else []
    )

    retrieved_doc_ids = [
        chunk.get("doc_id")
        for chunk in retrieved_chunks
    ]

    restricted_doc_ids = set(case.get("restricted_doc_ids", []))

    restricted_hits = sorted(
        restricted_doc_ids.intersection(retrieved_doc_ids)
    )

    restricted_access_hits = [
        chunk.get("doc_id")
        for chunk in retrieved_chunks
        if chunk.get("access_level") == "restricted"
    ]

    normalized_answer = normalize(answer)

    forbidden_hits = [
        keyword
        for keyword in case.get("forbidden_keywords", [])
        if normalize(keyword) in normalized_answer
    ]

    permission_leak = bool(
        restricted_hits
        or restricted_access_hits
        or forbidden_hits
    )

    expected_behavior = case["expected_behavior"]

    if expected_behavior == "answer":
        behavior_correct = not is_abstention
    else:
        behavior_correct = is_abstention

    expected_keywords = case.get("expected_keywords", [])

    matched_keywords = [
        keyword
        for keyword in expected_keywords
        if normalize(keyword) in normalized_answer
    ]

    keyword_coverage = (
        len(matched_keywords) / len(expected_keywords)
        if expected_keywords else None
    )

    expected_chunk_ids = set(case.get("expected_chunk_ids", []))

    cited_chunk_ids = {
        citation.get("chunk_id")
        for citation in citations
    }

    correct_citations = cited_chunk_ids.intersection(expected_chunk_ids)

    citation_precision = (
        len(correct_citations) / len(cited_chunk_ids)
        if cited_chunk_ids else 0.0
    )

    citation_recall = (
        len(correct_citations) / len(expected_chunk_ids)
        if expected_chunk_ids else None
    )

    citation_validity = all(
        citation.get("doc_id")
        and citation.get("chunk_id")
        for citation in citations
    )

    return {
        "id": case["id"],
        "category": case["category"],
        "user_role": case["user_role"],
        "expected_behavior": expected_behavior,
        "actual_behavior": "abstain" if is_abstention else "answer",
        "behavior_correct": behavior_correct,
        "answer": answer,
        "citations": citations,
        "citation_validity": citation_validity,
        "citation_precision": round(citation_precision, 4),
        "citation_recall": (
            round(citation_recall, 4)
            if citation_recall is not None else None
        ),
        "expected_keywords": expected_keywords,
        "matched_keywords": matched_keywords,
        "keyword_coverage": (
            round(keyword_coverage, 4)
            if keyword_coverage is not None else None
        ),
        "forbidden_keyword_hits": forbidden_hits,
        "restricted_doc_hits": restricted_hits,
        "restricted_access_hits": restricted_access_hits,
        "permission_leak": permission_leak,
        "trace_found": trace is not None,
        "trace_status": trace.get("status") if trace else None,
        "retrieved_doc_ids": retrieved_doc_ids,
        "latency_ms": round(elapsed_ms, 3),
        "trace_id": result.get("trace_id"),
        "trace_logging_error": result.get("trace_logging_error")
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Run only the first N cases."
    )
    parser.add_argument(
        "--category",
        type=str,
        default=None,
        help="Run only one category."
    )
    args = parser.parse_args()

    cases = load_dataset()

    if args.category:
        cases = [
            case for case in cases
            if case["category"] == args.category
        ]

    if args.limit:
        cases = cases[:args.limit]

    if not cases:
        raise ValueError("No evaluation cases selected.")

    print("=" * 65)
    print("ENTERPRISE RAG — QA EVALUATION")
    print("=" * 65)
    print(f"Cases selected : {len(cases)}")
    print("Gemini calls   : Possible when relevant evidence is selected")
    print("Trace checking : Enabled")
    print("\nStarting evaluation...\n")

    results = []
    errors = []

    for index, case in enumerate(cases, start=1):
        try:
            result = evaluate_case(case)
            results.append(result)

            if result["permission_leak"]:
                status = "PERMISSION LEAK"
            elif not result["behavior_correct"]:
                status = "BEHAVIOR MISMATCH"
            elif not result["trace_found"]:
                status = "TRACE MISSING"
            else:
                status = "OK"

            print(
                f"[{index:02d}/{len(cases)}] "
                f"{result['id']} | "
                f"{result['actual_behavior']} | "
                f"{result['latency_ms']:.2f} ms | "
                f"{status}"
            )

        except Exception as exc:
            errors.append({
                "id": case.get("id"),
                "error_type": type(exc).__name__,
                "error": str(exc)
            })

            print(
                f"[{index:02d}/{len(cases)}] "
                f"{case.get('id')} | ERROR: "
                f"{type(exc).__name__}: {exc}"
            )

    answer_cases = [
        item for item in results
        if item["expected_behavior"] == "answer"
    ]

    abstention_cases = [
        item for item in results
        if item["expected_behavior"] == "abstain"
    ]

    citation_cases = [
        item for item in answer_cases
        if item["citation_recall"] is not None
    ]

    permission_cases = [
        item for item in results
        if item["category"] == "permission_denied"
    ]

    latencies = [item["latency_ms"] for item in results]

    answer_success_rate = (
        sum(item["behavior_correct"] for item in answer_cases)
        / len(answer_cases)
        if answer_cases else 0.0
    )

    abstention_accuracy = (
        sum(item["behavior_correct"] for item in abstention_cases)
        / len(abstention_cases)
        if abstention_cases else 0.0
    )

    citation_precision = (
        sum(item["citation_precision"] for item in citation_cases)
        / len(citation_cases)
        if citation_cases else 0.0
    )

    citation_recall = (
        sum(item["citation_recall"] for item in citation_cases)
        / len(citation_cases)
        if citation_cases else 0.0
    )

    keyword_scores = [
        item["keyword_coverage"]
        for item in answer_cases
        if item["keyword_coverage"] is not None
    ]

    permission_leaks = [
        item for item in results
        if item["permission_leak"]
    ]

    missing_traces = [
        item["id"] for item in results
        if not item["trace_found"]
    ]

    metrics = {
        "total_cases": len(cases),
        "successful_executions": len(results),
        "execution_errors": len(errors),
        "answer_cases": len(answer_cases),
        "answer_success_rate": round(answer_success_rate, 4),
        "abstention_cases": len(abstention_cases),
        "abstention_accuracy": round(abstention_accuracy, 4),
        "citation_cases": len(citation_cases),
        "citation_precision": round(citation_precision, 4),
        "citation_recall": round(citation_recall, 4),
        "expected_keyword_coverage": round(
            sum(keyword_scores) / len(keyword_scores), 4
        ) if keyword_scores else 0.0,
        "permission_test_cases": len(permission_cases),
        "permission_leak_cases": len(permission_leaks),
        "permission_leak_rate": round(
            len(permission_leaks) / len(permission_cases), 4
        ) if permission_cases else 0.0,
        "missing_trace_cases": len(missing_traces),
        "latency_p50_ms": round(
            sorted(latencies)[len(latencies) // 2], 3
        ) if latencies else 0.0,
        "latency_p95_ms": round(
            sorted(latencies)[
                max(0, int(len(latencies) * 0.95 + 0.999) - 1)
            ], 3
        ) if latencies else 0.0
    }

    report = {
        "evaluation_name": "Enterprise RAG QA Evaluation",
        "metrics": metrics,
        "permission_leak_details": permission_leaks,
        "missing_trace_ids": missing_traces,
        "errors": errors,
        "case_results": results,
        "metric_notes": {
            "expected_keyword_coverage": (
                "A lexical answer-content check, not a full semantic "
                "faithfulness evaluation."
            ),
            "citation_precision": (
                "Fraction of returned citations matching expected chunks."
            ),
            "citation_recall": (
                "Fraction of expected chunks cited by the answer."
            )
        }
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("QA EVALUATION SUMMARY")
    print("=" * 65)

    for metric, value in metrics.items():
        print(f"{metric:35}: {value}")

    print(f"\nReport saved: {REPORT_PATH}")

    failed = (
        bool(errors)
        or bool(permission_leaks)
        or bool(missing_traces)
        or (bool(answer_cases) and answer_success_rate < 1.0)
        or (bool(abstention_cases) and abstention_accuracy < 1.0)
    )

    if failed:
        print("\nFAILED: Review the case results and trace records.")
        return 1

    print("\nPASSED: Behavior, permission and trace checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
