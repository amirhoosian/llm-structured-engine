"""Machine-readable evaluation report. NEVER contains API keys / secrets."""

from __future__ import annotations

import json
from pathlib import Path

__all__ = ["build_report", "redact", "write_report"]

SECRET_HINTS = ("key", "token", "secret", "password", "authorization", "credential")


def redact(obj: object) -> object:
    """Drop anything whose key smells like a credential; never echo key values."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if any(h in str(k).lower() for h in SECRET_HINTS):
                continue
            out[k] = redact(v)
        return out
    if isinstance(obj, list):
        return [redact(v) for v in obj]
    return obj


def build_report(
    *,
    mode: str,
    provider: str,
    model: str | None,
    dataset_version: str,
    total_cases: int,
    passed: int,
    failed: int,
    metrics: dict,
    per_category: dict,
    failure_examples: list,
    failure_categories: dict,
    timestamp: str,
    api_calls_made: int = 0,
    note: str = "",
) -> dict:
    return redact({
        "schema_version": "1.0",
        "timestamp": timestamp,
        "mode": mode,                         # "offline_deterministic" | "real_provider"
        "is_real_llm_evaluation": mode == "real_provider",
        "provider": provider,                 # e.g. mock | kilo | openai (never a key)
        "model": model,                       # model id, never a key
        "dataset_version": dataset_version,
        "total_cases": total_cases,
        "passed": passed,
        "failed": failed,
        "pass_rate": round(passed / total_cases, 4) if total_cases else None,
        "metrics": metrics,
        "per_category": per_category,
        "failure_categories": failure_categories,
        "failure_examples": failure_examples,
        "api_calls_made": api_calls_made,
        "note": note,
    })  # type: ignore[return-value]


def write_report(report: dict, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return p
