"""CLI tests: offline, no API key, Persian/English, exit codes. No network."""

from __future__ import annotations

import json

import pytest

from llm_structured_engine.app import main

REMINDER_FA = json.dumps({"language": "fa", "intents": [{
    "intent": "create_reminder", "task": "تماس با علی", "entities": [{"name": "علی", "type": "person"}],
    "datetime": {"original_expression": "فردا ساعت ۸ شب"}, "confidence": 0.95}]}, ensure_ascii=False)

MULTI_FA = json.dumps({"language": "fa", "intents": [
    {"intent": "tell_joke", "task": "گفتن یک جوک", "confidence": 0.9},
    {"intent": "create_reminder", "task": "تماس با علی", "datetime": {"original_expression": "فردا ساعت ۹ شب"}, "confidence": 0.9}]},
    ensure_ascii=False)

REMINDER_EN = json.dumps({"language": "en", "intents": [{
    "intent": "create_reminder", "task": "Call Ali", "entities": [{"name": "Ali", "type": "person"}],
    "datetime": {"original_expression": "tomorrow at 8 PM"}, "confidence": 0.95}]})


def test_cli_offline_persian_no_api_key(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.delenv("KILO_API_KEY", raising=False)
    rc = main(["فردا ساعت ۸ شب یادم بنداز به علی زنگ بزنم", "--mock-response", REMINDER_FA,
               "--reference-datetime", "2026-11-29T10:00:00+03:30", "--timezone", "Asia/Tehran"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["provider"] == "mock" and out["language"] == "fa"
    assert out["intents"][0]["intent"] == "create_reminder"
    assert out["intents"][0]["datetime"]["resolved_iso8601"] == "2026-11-30T20:00:00+03:30"
    assert out["original_input"] == "فردا ساعت ۸ شب یادم بنداز به علی زنگ بزنم"


def test_cli_offline_english_no_api_key(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.delenv("KILO_API_KEY", raising=False)
    rc = main(["Remind me tomorrow at 8 PM to call Ali.", "--provider", "mock", "--mock-response", REMINDER_EN,
               "--reference-datetime", "2026-11-29T10:00:00+00:00", "--timezone", "UTC"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["intents"][0]["intent"] == "create_reminder" and out["intents"][0]["task"] == "Call Ali"
    assert out["intents"][0]["datetime"]["resolved_iso8601"] == "2026-11-30T20:00:00+00:00"


def test_cli_multiple_intent_extraction(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.delenv("KILO_API_KEY", raising=False)
    rc = main(["یه جوک بگو و فردا ساعت ۹ شب یادم بنداز به علی زنگ بزنم", "--mock-response", MULTI_FA,
               "--reference-datetime", "2026-11-29T10:00:00+03:30", "--timezone", "Asia/Tehran"])
    assert rc == 0
    intents = json.loads(capsys.readouterr().out)["intents"]
    assert [i["intent"] for i in intents] == ["tell_joke", "create_reminder"]


def test_cli_unicode_output_not_escaped(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.delenv("KILO_API_KEY", raising=False)
    rc = main(["سلام", "--mock-response", REMINDER_FA])
    assert rc == 0
    raw = capsys.readouterr().out
    assert "علی" in raw and "\\u" not in raw


def test_cli_compact(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.delenv("KILO_API_KEY", raising=False)
    rc = main(["x", "--mock-response", REMINDER_EN, "--compact"])
    assert rc == 0
    assert "\n" not in capsys.readouterr().out.strip()


def test_cli_default_mock_no_key_no_response(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.delenv("KILO_API_KEY", raising=False)
    monkeypatch.delenv("MOCK_RESPONSE", raising=False)
    rc = main(["فردا یادم بنداز"])  # mock safe default, no key, no controlled response
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["provider"] == "mock" and out["intents"] == [] and out["status"] == "no_intent"


def test_cli_kilo_provider_missing_key_clean_error(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("KILO_API_KEY", "")  # explicitly empty; `.env` cannot override; no network
    monkeypatch.setenv("KILO_MODEL", "some-model")
    rc = main(["x", "--provider", "kilo"])
    assert rc == 1
    err = capsys.readouterr().err
    assert "KILO_API_KEY" in err and "Traceback" not in err
    assert "some-model" not in err


@pytest.mark.parametrize("bad", ["", "   ", "\n\t"])
def test_cli_empty_input_exit_1(monkeypatch: pytest.MonkeyPatch, capsys, bad: str) -> None:
    monkeypatch.delenv("KILO_API_KEY", raising=False)
    rc = main([bad])
    assert rc == 1 and "Traceback" not in capsys.readouterr().err


def test_cli_stdin_dash(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.delenv("KILO_API_KEY", raising=False)
    monkeypatch.setattr("sys.stdin", _Stdin("Remind me tomorrow at 8 PM to call Ali."))
    rc = main(["-", "--mock-response", REMINDER_EN])
    assert rc == 0


def test_cli_file_utf8(monkeypatch: pytest.MonkeyPatch, capsys, tmp_path) -> None:
    monkeypatch.delenv("KILO_API_KEY", raising=False)
    f = tmp_path / "in.txt"
    f.write_text("فردا ساعت ۸ شب یادم بنداز به علی زنگ بزنم", encoding="utf-8")
    rc = main(["--file", str(f), "--mock-response", REMINDER_FA])
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["original_input"].startswith("فردا")


def test_cli_missing_file_exit_1(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.delenv("KILO_API_KEY", raising=False)
    rc = main(["--file", "/nonexistent/x.txt"])
    assert rc == 1 and "Traceback" not in capsys.readouterr().err


def test_cli_malformed_mock_response_exit_1(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.delenv("KILO_API_KEY", raising=False)
    rc = main(["x", "--mock-response", "this is not json"])
    assert rc == 1
    err = capsys.readouterr().err
    assert "invalid LLM output" in err and "Traceback" not in err


def test_cli_array_mock_response_rejected(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.delenv("KILO_API_KEY", raising=False)
    rc = main(["x", "--mock-response", json.dumps([{"intent": "x"}])])
    assert rc == 1


def test_cli_invalid_provider_arg_exit_2(capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["x", "--provider", "nope"])
    assert exc.value.code == 2  # argparse usage error


class _Stdin:
    def __init__(self, data: str) -> None:
        self._data = data
    def isatty(self) -> bool:
        return False
    def read(self) -> str:
        return self._data
