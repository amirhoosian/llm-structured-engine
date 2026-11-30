"""Eval engine tests: metrics, dataset validation, reporting, both modes. Offline; fake creds."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals.dataset import dataset_version, load_dataset
from evals.metrics import MetricBook, prf
from evals.report import build_report, redact, write_report
from evals.run_eval import main as eval_main
from evals.run_eval import run
from llm_structured_engine.mock_provider import MockProvider

REPO = Path(__file__).resolve().parents[1]


# --- metrics ---------------------------------------------------------------

def test_prf_basic() -> None:
    assert prf({"a", "b"}, {"a", "b"}) == (1.0, 1.0, 1.0)
    assert prf(set(), set()) == (1.0, 1.0, 1.0)
    p, r, f1 = prf({"a"}, {"a", "b"})           # TP=1 FP=0 FN=1
    assert p == 1.0 and r == 0.5 and f1 == pytest.approx(0.6667, abs=1e-4)
    p, r, f1 = prf({"a", "x"}, {"a"})           # TP=1 FP=1 FN=0
    assert p == 0.5 and r == 1.0 and f1 == pytest.approx(0.6667, abs=1e-4)
    assert prf({"x"}, set()) == (0.0, 0.0, 0.0)


def test_metricbook_micro_aggregation() -> None:
    b = MetricBook()
    b.add_intent({"a"}, {"a", "b"}, "c", True)   # TP1 FN1
    b.add_intent({"a", "x"}, {"a"}, "c", False)  # TP1 FP1
    rep = b.report(); c = rep["counts"]
    assert c["intent_tp"] == 2 and c["intent_fp"] == 1 and c["intent_fn"] == 1
    # precision=2/3 recall=2/3
    assert rep["intent_precision"] == pytest.approx(0.6667, abs=1e-4)
    assert rep["intent_recall"] == pytest.approx(0.6667, abs=1e-4)
    assert rep["intent_f1"] == pytest.approx(0.6667, abs=1e-4)
    # intent_detection_accuracy = exact-set match rate over intent-scored cases
    assert rep["intent_detection_accuracy"] == 0.0  # neither case is an exact set match here


def test_multi_intent_counts() -> None:
    b = MetricBook(); b.add_multi(2, 2, True); b.add_multi(1, 2, False); b.add_multi(3, 3, True)
    assert b.report()["multi_intent_accuracy"] == pytest.approx(2 / 3, abs=1e-4)


def test_confidence_not_used_as_correctness() -> None:
    # no confidence input to MetricBook at all; schema valid + wrong intent scores wrong
    b = MetricBook(); b.add_intent({"wrong"}, {"right"}, "c", False); b.add_schema(True)
    rep = b.report()
    assert rep["intent_f1"] == 0.0 and rep["schema_validity_rate"] == 1.0


# --- dataset validation ----------------------------------------------------

def test_dataset_version_stable(tmp_path: Path) -> None:
    p = tmp_path / "d.jsonl"; p.write_text('{"id":"x","kind":"engine","input":"hi","expected":{}}\n', encoding="utf-8")
    assert dataset_version(p) == dataset_version(p)


def test_load_dataset_validates(tmp_path: Path) -> None:
    p = tmp_path / "d.jsonl"
    p.write_text('{"id":"x","kind":"engine","input":"hi","expected":{}}\n', encoding="utf-8")
    cases = load_dataset(p)
    assert cases[0].id == "x"


def test_invalid_kind_rejected(tmp_path: Path) -> None:
    p = tmp_path / "d.jsonl"; p.write_text('{"id":"x","kind":"nope","input":"hi"}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        load_dataset(p)


def test_duplicate_id_rejected(tmp_path: Path) -> None:
    p = tmp_path / "d.jsonl"
    p.write_text('{"id":"x","kind":"language","input":"hi","expected_language":"en"}\n' * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_dataset(p)


def test_invalid_json_line_rejected(tmp_path: Path) -> None:
    p = tmp_path / "d.jsonl"; p.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_dataset(p)


def test_real_datasets_load() -> None:
    assert len(load_dataset(REPO / "evals" / "dataset.jsonl")) >= 100
    persian = load_dataset(REPO / "evals" / "persian_dataset.jsonl")
    assert len(persian) >= 150
    assert all(c.language == "fa" for c in persian if c.kind == "engine")
    assert all(c.kind == "engine" for c in persian)
    # required categories present
    cats = {c.category for c in persian}
    for need in ["single_intent", "multiple_intents", "ambiguous", "missing_information", "requires_clarification",
                 "persian_dates", "relative_datetime", "time_timezone", "numbers_entities", "informal_persian",
                 "mixed_language", "conversational", "unsupported", "long_context", "negation_correction", "negative_no_invention"]:
        assert need in cats, need


# --- reporting -------------------------------------------------------------

def test_report_has_required_fields_and_no_secrets() -> None:
    rep = build_report(mode="offline_deterministic", provider="mock", model=None, dataset_version="d@1",
                       total_cases=2, passed=1, failed=1, metrics={"x": 1.0}, per_category={},
                       failure_examples=[], failure_categories={}, timestamp="2026-01-01T00:00:00+00:00", api_calls_made=0)
    for k in ("total_cases", "passed", "failed", "per_category", "failure_examples", "provider", "model",
              "timestamp", "dataset_version", "metrics", "mode", "api_calls_made"):
        assert k in rep
    assert rep["is_real_llm_evaluation"] is False
    # no secret keys anywhere
    s = json.dumps(rep)
    assert "api_key" not in s.lower() and "KILO_API_KEY" not in s


def test_redact_drops_secret_keys() -> None:
    out = redact({"provider": "kilo", "api_key": "x", "KILO_API_KEY": "x", "nested": {"token": "x", "ok": 1}})
    assert "api_key" not in out and "KILO_API_KEY" not in out
    assert out["nested"] == {"ok": 1} and out["provider"] == "kilo"


def test_write_report_machine_readable(tmp_path: Path) -> None:
    p = write_report({"a": 1}, tmp_path / "r.json")
    assert json.loads(p.read_text(encoding="utf-8")) == {"a": 1}


# --- offline deterministic mode -------------------------------------------

def test_offline_run_no_network_no_creds() -> None:
    rep = run(REPO / "evals" / "persian_dataset.jsonl", mode="offline_deterministic")
    assert rep["mode"] == "offline_deterministic"
    assert rep["is_real_llm_evaluation"] is False
    assert rep["provider"] == "mock"
    assert rep["total_cases"] == len(load_dataset(REPO / "evals" / "persian_dataset.jsonl"))
    assert "metrics" in rep and "overall_case_pass_rate" in rep["metrics"]
    assert rep["track2_real_language_model_evaluation"]["status"] == "NOT EVALUATED"
    assert rep["api_calls_made"] == 0


def test_offline_run_backward_compatible_shape() -> None:
    rep = run(REPO / "evals" / "dataset.jsonl")
    assert "track1_deterministic_engine_evaluation" in rep
    assert rep["accuracy_per_dimension"]["intent_classification"] is not None


def test_cli_offline_main(tmp_path: Path) -> None:
    rc = eval_main(["--persian", "--json", "--report", str(tmp_path / "r.json")])
    assert rc == 0
    rep = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert rep["mode"] == "offline_deterministic" and rep["total_cases"] >= 150


def test_cli_bare_backward_compatible() -> None:
    assert eval_main([]) == 0  # default dataset, prints json


# --- real provider mode (mocked; no network) ------------------------------

def test_real_mode_requires_explicit_confirm(capsys) -> None:
    rc = eval_main(["--mode", "real", "--provider", "kilo", "--persian"])
    assert rc == 2  # refuses without --confirm; no API call
    assert "confirm" in capsys.readouterr().err.lower()


def test_real_mode_runs_same_dataset_mocked_provider() -> None:
    # real_provider mode machinery, but a deterministic mock provider; NO network
    prov = MockProvider(default_response=json.dumps({"language": "fa", "intents": []}, ensure_ascii=False))
    rep = run(REPO / "evals" / "persian_dataset.jsonl", mode="real_provider",
              provider_name="kilo", provider=prov, model="kilo-auto/free", api_calls_made=0)
    assert rep["mode"] == "real_provider" and rep["is_real_llm_evaluation"] is True
    assert rep["provider"] == "kilo" and rep["model"] == "kilo-auto/free"
    assert rep["track2_real_language_model_evaluation"]["status"] == "EVALUATED"
    assert rep["total_cases"] == len(load_dataset(REPO / "evals" / "persian_dataset.jsonl"))
    # mock returns no intents -> honestly reported, not hidden
    assert rep["metrics"]["schema_validity_rate"] == 1.0
    s = json.dumps(rep)
    assert "KILO_API_KEY" not in s and "api_key" not in s.lower()
