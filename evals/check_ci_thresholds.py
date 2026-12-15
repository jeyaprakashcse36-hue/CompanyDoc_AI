import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "evals" / "reports"

RETRIEVAL_REPORT = REPORTS_DIR / "retrieval_evaluation.json"
QA_REPORT = REPORTS_DIR / "qa_evaluation.json"


def load_report(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Evaluation report not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def check_metric(
    failures: list[str],
    name: str,
    actual: float,
    operator: str,
    threshold: float
) -> None:
    passed = (
        actual >= threshold
        if operator == ">="
        else actual <= threshold
    )

    status = "PASS" if passed else "FAIL"

    print(
        f"[{status}] {name}: {actual:.4f} "
        f"({operator} {threshold:.4f})"
    )

    if not passed:
        failures.append(
            f"{name}: expected {operator} {threshold}, got {actual}"
        )


def check_retrieval(failures: list[str]) -> None:
    report = load_report(RETRIEVAL_REPORT)
    metrics = report.get("metrics", {})

    print("\n========== RETRIEVAL QUALITY GATES ==========")

    check_metric(
        failures, "Recall@5",
        metrics.get("mean_recall_at_5", 0),
        ">=", 0.95
    )

    check_metric(
        failures, "MRR@5",
        metrics.get("mrr_at_5", 0),
        ">=", 0.90
    )

    check_metric(
        failures, "Permission leak rate",
        metrics.get("permission_leak_rate", 1),
        "<=", 0.0
    )

    check_metric(
        failures, "Retrieval p95 latency (ms)",
        metrics.get("latency_p95_ms", float("inf")),
        "<=", 5000
    )

    if metrics.get("failed_cases", 0) != 0:
        failures.append("Retrieval evaluation contains failed cases.")

    if metrics.get("successful_cases", 0) != metrics.get("total_cases", -1):
        failures.append("Not all retrieval evaluation cases completed.")

    if metrics.get("permission_test_cases", 0) == 0:
        failures.append("No permission-denied cases were evaluated.")

    if metrics.get("answerable_and_citation_cases", 0) == 0:
        failures.append("No answerable retrieval cases were evaluated.")


def check_qa(failures: list[str]) -> None:
    report = load_report(QA_REPORT)
    metrics = report.get("metrics", {})

    print("\n========== QA QUALITY GATES ==========")

    check_metric(
        failures, "Answer success rate",
        metrics.get("answer_success_rate", 0),
        ">=", 0.90
    )

    check_metric(
        failures, "Abstention accuracy",
        metrics.get("abstention_accuracy", 0),
        ">=", 1.0
    )

    check_metric(
        failures, "Citation precision",
        metrics.get("citation_precision", 0),
        ">=", 0.90
    )

    check_metric(
        failures, "Citation recall",
        metrics.get("citation_recall", 0),
        ">=", 0.95
    )

    check_metric(
        failures, "Expected keyword coverage",
        metrics.get("expected_keyword_coverage", 0),
        ">=", 0.90
    )

    check_metric(
        failures, "QA permission leak rate",
        metrics.get("permission_leak_rate", 1),
        "<=", 0.0
    )

    if metrics.get("execution_errors", 0) != 0:
        failures.append("QA evaluation contains execution errors.")

    if metrics.get("missing_trace_cases", 0) != 0:
        failures.append("QA evaluation contains missing traces.")

    if metrics.get("permission_test_cases", 0) == 0:
        failures.append("No QA permission-denied cases were evaluated.")

    if metrics.get("successful_executions", 0) != metrics.get("total_cases", -1):
        failures.append("Not all QA evaluation cases completed.")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--require-qa",
        action="store_true",
        help="Fail if the QA evaluation report is missing."
    )
    args = parser.parse_args()

    failures = []

    try:
        check_retrieval(failures)

        if args.require_qa:
            check_qa(failures)
        else:
            print(
                "\nQA metric gates skipped: "
                "Gemini QA evaluation was not required."
            )

    except (FileNotFoundError, json.JSONDecodeError, KeyError) as exc:
        print(f"\nERROR: {exc}")
        return 1

    print("\n========== CI QUALITY GATE SUMMARY ==========")

    if failures:
        for failure in failures:
            print(f"[FAIL] {failure}")

        print(f"\nFAILED: {len(failures)} quality gate(s) failed.")
        return 1

    print("PASSED: All required quality gates passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
