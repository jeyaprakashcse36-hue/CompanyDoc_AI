import json
import math
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.retrieval.hybrid_search import hybrid_search


DATASET_PATH = PROJECT_ROOT / "evals" / "evaluation_dataset.json"
REPORT_PATH = PROJECT_ROOT / "evals" / "reports" / "retrieval_evaluation.json"

TOP_K = 5


def percentile(values: list[float], percentile_value: float) -> float:
    if not values:
        return 0.0

    ordered = sorted(values)
    index = max(0, math.ceil((percentile_value / 100) * len(ordered)) - 1)
    return round(ordered[index], 3)


def load_dataset() -> list[dict]:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {DATASET_PATH}"
        )

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    cases = dataset.get("cases", [])

    if not cases:
        raise ValueError("Evaluation dataset contains no cases.")

    if len(cases) != dataset.get("total_cases"):
        raise ValueError("Declared and actual evaluation case counts differ.")

    return cases


def evaluate_case(case: dict) -> dict:
    start = perf_counter()

    retrieved = hybrid_search(
        question=case["question"],
        user_role=case["user_role"],
        top_k=TOP_K
    )

    latency_ms = (perf_counter() - start) * 1000

    retrieved_chunk_ids = [
        item.get("chunk_id") for item in retrieved
    ]

    retrieved_doc_ids = [
        item.get("doc_id") for item in retrieved
    ]

    expected_chunk_ids = case.get("expected_chunk_ids", [])
    expected_set = set(expected_chunk_ids)
    retrieved_set = set(retrieved_chunk_ids)

    relevant_found = expected_set.intersection(retrieved_set)

    recall = (
        len(relevant_found) / len(expected_set)
        if expected_set else None
    )

    reciprocal_rank = 0.0

    for rank, chunk_id in enumerate(retrieved_chunk_ids, start=1):
        if chunk_id in expected_set:
            reciprocal_rank = 1.0 / rank
            break

    restricted_doc_ids = set(case.get("restricted_doc_ids", []))

    restricted_hits = sorted(
        restricted_doc_ids.intersection(retrieved_doc_ids)
    )

    restricted_access_hits = [
        item.get("doc_id")
        for item in retrieved
        if item.get("access_level") == "restricted"
    ]

    permission_leak = bool(
        restricted_hits or restricted_access_hits
    )

    return {
        "id": case["id"],
        "category": case["category"],
        "user_role": case["user_role"],
        "latency_ms": round(latency_ms, 3),
        "retrieved_count": len(retrieved),
        "retrieved_doc_ids": retrieved_doc_ids,
        "retrieved_chunk_ids": retrieved_chunk_ids,
        "expected_chunk_ids": expected_chunk_ids,
        "relevant_chunks_found": len(relevant_found),
        "recall_at_5": round(recall, 4) if recall is not None else None,
        "reciprocal_rank_at_5": round(reciprocal_rank, 4)
        if expected_set else None,
        "restricted_doc_hits": restricted_hits,
        "restricted_access_hits": restricted_access_hits,
        "permission_leak": permission_leak
    }


def main() -> int:
    cases = load_dataset()

    print("=" * 65)
    print("ENTERPRISE RAG — RETRIEVAL EVALUATION")
    print("=" * 65)
    print(f"Dataset cases : {len(cases)}")
    print(f"Top K         : {TOP_K}")
    print("Warm-up       : Running one query outside measured results")

    answerable_cases = [
        case for case in cases
        if case["category"] in ("answerable", "citation_grounding")
    ]

    if not answerable_cases:
        raise ValueError("No answerable evaluation cases found.")

    warmup_case = answerable_cases[0]

    hybrid_search(
        question=warmup_case["question"],
        user_role=warmup_case["user_role"],
        top_k=TOP_K
    )

    print("\nWarm-up complete. Evaluating all cases...\n")

    results = []
    errors = []

    for index, case in enumerate(cases, start=1):
        try:
            result = evaluate_case(case)
            results.append(result)

            status = "LEAK" if result["permission_leak"] else "OK"

            print(
                f"[{index:02d}/{len(cases)}] "
                f"{result['id']} | "
                f"{result['category']} | "
                f"{result['latency_ms']:.2f} ms | "
                f"{status}"
            )

        except Exception as exc:
            error = {
                "id": case.get("id"),
                "error_type": type(exc).__name__,
                "error": str(exc)
            }
            errors.append(error)

            print(
                f"[{index:02d}/{len(cases)}] "
                f"{case.get('id')} | ERROR: {type(exc).__name__}: {exc}"
            )

    metric_results = [
        result for result in results
        if result["category"] in ("answerable", "citation_grounding")
    ]

    recalls = [
        result["recall_at_5"]
        for result in metric_results
        if result["recall_at_5"] is not None
    ]

    reciprocal_ranks = [
        result["reciprocal_rank_at_5"]
        for result in metric_results
        if result["reciprocal_rank_at_5"] is not None
    ]

    permission_cases = [
        result for result in results
        if result["category"] == "permission_denied"
    ]

    permission_leaks = [
        result for result in permission_cases
        if result["permission_leak"]
    ]

    latencies = [
        result["latency_ms"] for result in results
    ]

    metrics = {
        "total_cases": len(cases),
        "successful_cases": len(results),
        "failed_cases": len(errors),
        "answerable_and_citation_cases": len(metric_results),
        "recall_at_5": round(median(recalls), 4) if recalls else 0.0,
        "mean_recall_at_5": round(sum(recalls) / len(recalls), 4)
        if recalls else 0.0,
        "mrr_at_5": round(
            sum(reciprocal_ranks) / len(reciprocal_ranks), 4
        ) if reciprocal_ranks else 0.0,
        "permission_test_cases": len(permission_cases),
        "permission_leak_cases": len(permission_leaks),
        "permission_leak_rate": round(
            len(permission_leaks) / len(permission_cases), 4
        ) if permission_cases else 0.0,
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95)
    }

    report = {
        "evaluation_name": "Enterprise RAG Retrieval Evaluation",
        "top_k": TOP_K,
        "metrics": metrics,
        "permission_leak_details": permission_leaks,
        "errors": errors,
        "case_results": results
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("RETRIEVAL EVALUATION SUMMARY")
    print("=" * 65)

    for metric, value in metrics.items():
        print(f"{metric:35}: {value}")

    print(f"\nReport saved: {REPORT_PATH}")

    if permission_leaks:
        print("\nFAILED: Permission leak detected.")
        return 1

    if errors:
        print("\nFAILED: One or more evaluation cases raised errors.")
        return 1

    print("\nPASSED: No permission leaks or execution errors detected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
