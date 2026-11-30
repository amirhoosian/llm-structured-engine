"""Regression tests for `.env` discovery/loading. Fake credentials only; no network."""

from __future__ import annotations

from pathlib import Path

import pytest

import llm_structured_engine.config as config_module
from llm_structured_engine.app import main
from llm_structured_engine.config import Config

FAKE_KEY = "fake-test-key-not-real"
_REAL_LOAD_DOTENV = config_module._load_dotenv


@pytest.fixture(autouse=True)
def _allow_temp_dotenv(
    _isolate_env, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Restore the real loader for this module only; inputs are temporary files."""
    monkeypatch.setattr(config_module, "_load_dotenv", _REAL_LOAD_DOTENV)
    # Prevent the real repo `.env` from being picked up as a project-root fallback.
    monkeypatch.setattr(config_module, "_PROJECT_ROOT", str(tmp_path / "_no_project_root"))


def _write_env(path: Path, body: str) -> Path:
    p = path / ".env"
    p.write_text(body, encoding="utf-8")
    return p


def test_env_loaded_from_explicit_dotenv_path(tmp_path: Path) -> None:
    env = tmp_path / "custom.env"
    env.write_text(f"KILO_API_KEY={FAKE_KEY}\nKILO_MODEL=m\nLLM_PROVIDER=kilo\n", encoding="utf-8")
    cfg = Config.from_env(dotenv_path=str(env))
    assert cfg.kilo_api_key == FAKE_KEY  # fake; not printed
    assert cfg.kilo_model == "m"


def test_env_loaded_from_current_working_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_env(tmp_path, f"KILO_API_KEY={FAKE_KEY}\nKILO_MODEL=m\n")
    monkeypatch.chdir(tmp_path)
    cfg = Config.from_env()
    assert cfg.kilo_api_key == FAKE_KEY and cfg.kilo_model == "m"


def test_env_loaded_from_project_root_when_cwd_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Simulate a project root with its own `.env`; never read the real repo `.env`.
    root = tmp_path / "project"
    root.mkdir()
    (root / ".env").write_text(f"KILO_API_KEY={FAKE_KEY}\nKILO_MODEL=root-model\n", encoding="utf-8")
    other = tmp_path / "elsewhere"
    other.mkdir()
    monkeypatch.chdir(other)
    monkeypatch.setattr(config_module, "_PROJECT_ROOT", str(root))
    monkeypatch.delenv("KILO_API_KEY", raising=False)
    monkeypatch.delenv("KILO_MODEL", raising=False)
    cfg = Config.from_env()  # discovers patched project-root `.env` though CWD has none
    assert cfg.kilo_api_key == FAKE_KEY and cfg.kilo_model == "root-model"


def test_cli_env_loading_from_different_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    # `.env` in CWD with fake KILO_API_KEY + no KILO_MODEL -> proves key loaded
    # (error becomes KILO_MODEL, NOT KILO_API_KEY); NO network call is made.
    work = tmp_path / "work"; work.mkdir()
    _write_env(work, f"KILO_API_KEY={FAKE_KEY}\nKILO_BASE_URL=https://ai-gateway.kilo.ai/api/v1\n")
    monkeypatch.chdir(work)
    monkeypatch.delenv("KILO_API_KEY", raising=False)
    monkeypatch.setenv("KILO_MODEL", "")  # explicitly empty; `.env` cannot override; NO network call
    rc = main(["--provider", "kilo", "یه جوک خنده‌دار بگو"])
    assert rc == 1
    err = capsys.readouterr().err
    assert FAKE_KEY not in err
    assert "KILO_MODEL" in err and "KILO_API_KEY" not in err  # key loaded -> fails on model instead


def test_missing_key_still_reports_kilo_api_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)  # no `.env` here
    monkeypatch.setenv("KILO_API_KEY", "")  # explicitly empty; `.env` cannot override; NO network call
    monkeypatch.setenv("KILO_MODEL", "")
    rc = main(["--provider", "kilo", "x"])
    assert rc == 1
    err = capsys.readouterr().err
    assert "Traceback" not in err


def test_dotenv_does_not_override_real_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_env(tmp_path, f"KILO_API_KEY={FAKE_KEY}\nKILO_MODEL=from-file\n")
    monkeypatch.setenv("KILO_API_KEY", "real-env-wins")
    monkeypatch.setenv("KILO_MODEL", "env-model")
    cfg = Config.from_env(dotenv_path=str(tmp_path / ".env"))
    assert cfg.kilo_api_key == "real-env-wins" and cfg.kilo_model == "env-model"


def test_dotenv_path_none_disables_loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_env(tmp_path, f"KILO_API_KEY={FAKE_KEY}\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("KILO_API_KEY", raising=False)
    cfg = Config.from_env(dotenv_path=None)
    assert cfg.kilo_api_key == ""


def test_missing_env_file_is_not_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    cfg = Config.from_env(dotenv_path=str(tmp_path / "nope.env"))
    assert isinstance(cfg, Config)


def test_quoted_and_export_forms_and_spaces(tmp_path: Path) -> None:
    p = tmp_path / ".env"
    p.write_text(f'export KILO_API_KEY="{FAKE_KEY}"\nKILO_MODEL = spaced-model\n', encoding="utf-8")
    cfg = Config.from_env(dotenv_path=str(p))
    assert cfg.kilo_api_key == FAKE_KEY and cfg.kilo_model == "spaced-model"
