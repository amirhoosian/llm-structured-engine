"""Repeatable evaluation runner. Offline-first; real provider EXPLICIT opt-in.

Modes:
  offline_deterministic (default): no creds, no network, reproducible. Controlled
    MockProvider + pure functions. Measures ENGINE/deterministic correctness,
    NOT real LLM semantic accuracy.
  real_provider: SAME dataset against a configured provider (mock|kilo),
    using `build_provider`. EXPLICIT `--mode real --confirm`. Never silently
    spends credits. No keys in reports. (Not run during dev/testing.)

Backward compatible: `python3 evals/run_eval.py` and `... run_eval.py DATASET`.
Reuses extract_intents, Pydantic schemas, build_provider, resolve_datetime.
Scoring split into evals/scoring.py.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(HERE))

from dataset import dataset_version, load_dataset
from metrics import MetricBook
from report import build_report, write_report
from scoring import CaseResult, _Counting, run_case

from llm_structured_engine.config import Config
from llm_structured_engine.provider import Provider

DEFAULT_DATASET = HERE / "dataset.jsonl"
PERSIAN_DATASET = HERE / "persian_dataset.jsonl"

DIMS = [
    "intent_classification", "multi_intent_extraction", "entity_extraction",
    "datetime_interpretation", "clarification_behavior", "no_fabrication",
    "language_handling", "structured_output_reliability",
]

def _accuracy(dim_scores: dict[str, list[float]], dim: str) -> float | None:
    v = dim_scores.get(dim, [])
    return round(sum(v) / len(v), 4) if v else None


def run(dataset_path: Path, *, mode: str = "offline_deterministic", provider_name: str = "mock",
        provider: Provider | None = None, model: str | None = None, api_calls_made: int = 0,
        cases: list | None = None) -> dict:
    cases = cases if cases is not None else load_dataset(dataset_path)
    dim_scores: dict[str, list[float]] = {}
    book = MetricBook()
    results: list[CaseResult] = []

    # In real mode, evaluate only provider-driven `engine` cases via the real provider.
    for case in cases:
        if mode == "real_provider" and case.kind != "engine":
            continue
        results.append(run_case(case, dim_scores, book, provider))

    total = len(results); passed = sum(1 for r in results if r.passed); failed = total - passed
    fail_cats: dict[str, int] = {}
    for r in results:
        for f in r.failures:
            fail_cats[f] = fail_cats.get(f, 0) + 1
    representative = [{
        "id": r.id, "category": r.category, "failures": r.failures, "detail": r.detail,
        "provider_failure": r.provider_failure, "invalid_output": r.invalid_output,
        "expected": r.expected, "actual": r.actual, "raw_provider": r.raw_provider,
        "expected_vs_actual": r.expected_vs_actual, "metric_results": r.metric_results, "invented": r.invented,
    } for r in results if not r.passed][:10]
    metrics = book.report()
    accuracy_per_dimension = {d: _accuracy(dim_scores, d) for d in DIMS}
    # accurate API call counting (one per provider call; no silent retries)
    counted = getattr(provider, "calls", None)
    if isinstance(counted, int):  # _Counting.calls; not MockProvider.calls (a list)
        api_calls_made = counted

    report = build_report(
        mode=mode, provider=provider_name, model=model, dataset_version=dataset_version(dataset_path),
        total_cases=total, passed=passed, failed=failed, metrics=metrics,
        per_category=metrics.pop("per_category", {}), failure_examples=representative,
        failure_categories=dict(sorted(fail_cats.items(), key=lambda kv: -kv[1])),
        timestamp=datetime.now(UTC).isoformat(), api_calls_made=api_calls_made,
        note=("offline deterministic + controlled mock; NOT real LLM semantic accuracy"
              if mode == "offline_deterministic" else "real provider evaluation; semantic accuracy as measured on this dataset"),
    )
    # backward-compatible track shape (existing callers) + new fields
    return {
        "mode": mode,
        **report,
        "accuracy_per_dimension": accuracy_per_dimension,
        "track1_deterministic_engine_evaluation": {
            "total_cases": total, "passed": passed, "failed": failed,
            "pass_rate": round(passed / total, 4) if total else None,
            "accuracy_per_dimension": accuracy_per_dimension,
            "failure_categories": report["failure_categories"], "representative_failures": representative,
            "note": "Engine + controlled mock fidelity; NOT real LLM semantic accuracy.",
        },
        "track2_real_language_model_evaluation": (
            {"status": "NOT EVALUATED", "reason": "offline mode; no real model/key/network"}
            if mode == "offline_deterministic" else {"status": "EVALUATED", "provider": provider_name, "model": model}),
    }


def main(argv: list[str] | None = None) -> int:
    import argparse
    from dataclasses import replace

    from subset import category_distribution, select_subset

    argv = argv if argv is not None else sys.argv[1:]
    ap = argparse.ArgumentParser(prog="evals/run_eval.py", description="Offline-first intent-extraction evaluation.")
    ap.add_argument("dataset", nargs="?", default=None, help="JSONL dataset (default: evals/dataset.jsonl; --persian for Persian set).")
    ap.add_argument("--persian", action="store_true", help="Use evals/persian_dataset.jsonl.")
    ap.add_argument("--mode", choices=["offline", "real"], default="offline", help="offline_deterministic (default) | real provider.")
    ap.add_argument("--provider", default="mock", choices=["mock", "kilo"], help="provider for real mode.")
    ap.add_argument("--confirm", action="store_true", help="REQUIRED for real mode: explicitly allow API calls (spends credits).")
    ap.add_argument("--report", default=None, help="Write machine-readable JSON report to this path.")
    ap.add_argument("--json", action="store_true", help="Print full JSON report.")
    ap.add_argument("--limit", type=int, default=None, help="Deterministic subset size (category-diverse); default full.")
    ap.add_argument("--subset", default="category_diverse", choices=["category_diverse", "first"], help="Subset strategy.")
    ap.add_argument("--seed", default="llm-structured-engine", help="Seed label for reproducible subset (no randomness).")
    args, _ = ap.parse_known_args(argv)

    dataset = Path(args.dataset) if args.dataset else (PERSIAN_DATASET if args.persian else DEFAULT_DATASET)
    mode = "offline_deterministic" if args.mode == "offline" else "real_provider"

    # deterministic subset selection (reproducible IDs; category diversity) BEFORE execution
    all_cases = load_dataset(dataset)
    selected = select_subset(all_cases, limit=args.limit, strategy=args.subset, seed=args.seed)
    selected_ids = [c.id for c in selected]
    expected_api_calls = len(selected) if mode == "real_provider" else 0

    provider_name = "mock"; model = None; provider = None
    if mode == "real_provider":
        if not args.confirm:
            print("REFUSING real-provider evaluation without explicit `--confirm`. "
                  "This would make real API calls and may spend credits. Re-run with `--mode real --confirm`.", file=sys.stderr)
            return 2
        config = Config.from_env()
        provider_name = args.provider
        from llm_structured_engine.llm_client import build_provider

        provider = _Counting(build_provider(replace(config, provider=args.provider)))
        model = provider.model
        # DISPLAY expected number of API calls BEFORE execution; no silent retries; explicit confirm required
        print(f"REAL PROVIDER evaluation: provider={provider_name} model={model} "
              f"cases={len(selected)} expected_api_calls={expected_api_calls} "
              f"(one API call per case; no silent retries; spends credits; explicit --confirm given).", file=sys.stderr)

    try:
        report = run(dataset, mode=mode, provider_name=provider_name, provider=provider, model=model, cases=selected)

        # actual API calls counted AFTER execution (previously read before -> always 0)
        api_calls = int(getattr(provider, "calls", 0))
        report["api_calls_made"] = api_calls
        report["expected_api_calls"] = expected_api_calls
        report["subset"] = {
            "applied": args.limit is not None, "strategy": args.subset, "seed": args.seed,
            "requested_limit": args.limit, "selected_count": len(selected), "selected_ids": selected_ids,
            "category_distribution": category_distribution(selected),
        }

        if args.report:
            write_report(report, args.report)
        if args.json or not args.report:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            print(json.dumps({k: report[k] for k in ("mode", "provider", "model", "total_cases", "passed", "failed", "metrics", "subset", "api_calls_made", "expected_api_calls")}, ensure_ascii=False, indent=2))
        return 0
    finally:
        if provider is not None:
            provider.close()


if __name__ == "__main__":
    raise SystemExit(main())
