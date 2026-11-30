# llm-structured-engine

A small, honest **Natural Language Intent Extraction Engine**. It turns ordinary human messages in **English and Persian (Farsi)** into **structured, validated JSON** that software can act on — not a chatbot, not a summarizer, not a keyword scraper.

> **Project status: foundational engine / active development.** This is a learning project built in the open to document the engineering process of Applied AI. It is **not** a production-ready autonomous AI assistant, and it ships no accuracy guarantees. See [Current limitations](#current-limitations).

---

## The problem

Natural language is full of implicit intent, pronouns, dates, half-finished requests, corrections, and several asks at once. Applications need clean data, not paragraphs. This project asks a question in plain English or Persian and returns a **Pydantic-validated** object describing **what the user actually wants**, including what's missing and whether clarification is needed — or honestly says it doesn't know, instead of inventing.

## What it does

```
"Remind me tomorrow at 8 PM to call Ali."
        ↓
{
  "intent": "create_reminder",
  "task": "Call Ali",
  "entities": [{ "type": "person", "name": "Ali", "value": null, "raw_text": "Ali", "metadata": {} }],
  "datetime": {
    "original_expression": "tomorrow at 8 PM",
    "resolved_iso8601": "2026-11-30T20:00:00+00:00",   // only when reference + timezone are known
    "is_resolved": true, "timezone": "UTC", "ambiguous": false, "missing": [], ...
  },
  "confidence": 0.95, "requires_clarification": false, "clarification_question": null, ...
}
```

Realistic shape (values depend on the provider and supplied context; nothing here is hardcoded). A single message can contain **multiple independent intents**, all preserved.

## Examples

**English — reminder**
```
Input : Remind me tomorrow at 8 PM to call Ali.
Intent: create_reminder   Task: Call Ali   Person: Ali
Time  : tomorrow at 8 PM → resolved only with reference datetime + timezone
```

**Persian — reminder** (`fa`, nothing translated)
```
Input : فردا ساعت ۸ شب یادم بنداز به علی زنگ بزنم
Intent: create_reminder   Task: تماس با علی   Person: علی
Time  : فردا ساعت ۸ شب → tomorrow 20:00 (+tz) when reference + timezone are supplied
```
Persian digits (`۸`), `ساعت`, `شب`, ZWNJ, and `فردا` are handled; **accurate Jalali/Shamsi conversion is not claimed**.

**Multiple intents — one message, both kept**
```
Input : یه جوک بگو و فردا ساعت ۹ شب یادم بنداز به علی زنگ بزنم
intents:
  1) tell_joke        — گفتن یک جوک
  2) create_reminder  — تماس با علی + tomorrow 21:00 (+tz) when context is supplied
```
Intents are finalized independently; one never overwrites another.

**Clarification — no invented answers**
```
Input : جمعه ساعت ۸ یادم بنداز
Output: intent=create_reminder, task="" (not fabricated),
        requires_clarification=true, clarification_question="چه چیزی باید یادآوری شود؟",
        missing_fields=["task", "am_pm", ...], datetime not resolved
```
```
Input : فردا یادم بنداز با علی تماس بگیرم      # no time
Output: reminder + task + person, time missing → requires_clarification, no invented time
```
`Friday at 8` / `جمعه ساعت ۸` are **not** resolved to AM/PM or a specific Friday when context is insufficient; unknown timezone is **never silently assumed**.

**General conversation** — `یه جوک خنده‌دار بگو` → `tell_joke`; not forced into task-management.

## Architecture

```
text (EN/FA)
  → prompts.build_messages            (schema-embedded prompt; reference datetime + timezone; no-invent; multi-intent)
  → Provider                          (MockProvider | KiloProvider)                        [provider.py]
  → parser.parse_provider_extraction  (strict JSON object + Pydantic v2; defined recovery) [parser.py]
  → engine.finalize                   (language; deterministic datetime; no-fabrication;
                                       clarification; status; multi-intent)                [engine.py]
      → language.detect_language      (Unicode-script; Persian digits)                     [language.py]
      → datetime_utils.resolve_datetime (tz-aware ISO-8601; never invents)                 [datetime_utils.py]
  → IntentExtractionResult            (Pydantic v2; validated JSON)                        [schemas.py]
```

Responsibilities are separated: **schemas** (`schemas.py`), **orchestration** (`engine.py`), **prompts** (`prompts.py`), **provider interface** (`provider.py`), **Kilo HTTP provider** (`kilo_provider.py`), **offline mock provider** (`mock_provider.py`), **provider factory** (`llm_client.py`), **parsing/validation** (`parser.py`), **date/time** (`datetime_utils.py`), **language** (`language.py`), **CLI** (`app.py`), **config** (`config.py`). **Synchronous**; no async mixing. No frontend, database, RAG, agents, LangChain/LangGraph. Modules kept small. Full reference: **[PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md)**.

### Provider architecture

`Provider` protocol: `complete(messages) -> raw string`. Selectable with `LLM_PROVIDER` / `--provider`:

- **MockProvider (default; `mock`)** — deterministic, **offline, no API key**. Returns a **safe schema-valid** payload, or **controlled** responses (`responder`, FIFO `responses`, `default_response`, `--mock-response[-file]`, `MOCK_RESPONSE`). Records calls. **Not a real LLM**; results are labeled `provider="mock"` + a warning, and still go through the *same* strict parser + validation + deterministic engine. **Offline mock tests do not prove real LLM accuracy.**
- **KiloProvider (`kilo`)** — **real** third-party `httpx` HTTP integration against the Kilo Gateway `POST /chat/completions` endpoint. Sends `Authorization: Bearer $KILO_API_KEY`, supports `response_format={"type":"json_object"}`, parses content + usage, wraps timeouts/HTTP/auth errors in `ProviderError`, and never echoes the key or response body in errors. Construction performs no network request.

`Provider` is a generic runtime-checkable Protocol, so another provider can be added later without touching the engine. `build_provider(config)` supports only `mock` and `kilo`. Compatibility aliases kept where they are provider-agnostic: `StructuredOutput`, `parse_structured_output`, `extract_structured`, `ParseError`.

## Install & run — no API key needed

This project uses **Astral `uv`** for dependency and environment management. Do not use `pip` or hand-made virtualenvs.

```bash
uv sync --extra kilo --extra dev     # creates .venv from uv.lock
cp .env.example .env                 # safe template; `.env` is gitignored

uv lock --check                      # verify the lockfile is reproducible
```

Python **3.11+**. `uv run …` always uses the locked environment.

**Offline (default `LLM_PROVIDER=mock`, no key, no network).** Pass `--provider mock` to force offline even when `.env` selects `kilo`:

```bash
uv run llm-structured-engine "Remind me tomorrow at 8 PM to call Ali." --provider mock \
  --reference-datetime 2026-11-29T10:00:00+00:00 --timezone UTC

uv run llm-structured-engine "فردا ساعت ۸ شب یادم بنداز به علی زنگ بزنم" --provider mock \
  --reference-datetime 2026-11-29T10:00:00+03:30 --timezone Asia/Tehran

uv run llm-structured-engine "یه جوک بگو و فردا ساعت ۹ شب یادم بنداز به علی زنگ بزنم" --provider mock   # multi-intent
```

Also `uv run python -m llm_structured_engine.app "…"`. Input: positional text, `--file PATH` (UTF-8), or stdin `-`. Validated JSON → **stdout** (`ensure_ascii=False`; Persian readable); errors → **stderr**, no tracebacks, no secrets. **`--reference-datetime` + `--timezone`** (or `REFERENCE_DATETIME`/`TIMEZONE`) for reliable relative-date resolution. `--compact`, `--indent`. **Exit codes:** `0` ok; `1` app/config/provider/parse error; `2` usage. Inject `--mock-response` for controlled offline demos/tests.

## Run the tests

```bash
uv run ruff check src tests evals
uv run pytest -q        # offline; no API key; no network; HTTP tests use httpx.MockTransport
uv lock --check
```

## Kilo Gateway (real LLM over HTTP)

[Kilo Gateway](https://kilo.ai) is the project's real provider. Edit **only `.env`** (gitignored; never commit your key; nothing is hardcoded; your key is never printed):

```bash
LLM_PROVIDER=kilo
KILO_API_KEY=…                 # your key; entered ONLY in .env, never in chat
KILO_BASE_URL=https://ai-gateway.kilo.ai/api/v1
KILO_MODEL=…                   # a model available to your account; NO default
# Optional generation settings:
# KILO_TEMPERATURE=0.0
# KILO_TIMEOUT=60.0
# KILO_JSON_MODE=true
```

`KiloProvider` uses the genuine `httpx` client and calls `POST {KILO_BASE_URL}/chat/completions`. Missing `KILO_API_KEY` or `KILO_MODEL`, auth failures, rate limits, timeouts, malformed JSON, and unexpected response shapes all raise a clean `ProviderError` (no traceback, no secret values). JSON mode can be disabled with `KILO_JSON_MODE=false` for models that reject `response_format`; Pydantic re-validation always remains.

**First real smoke test (not run automatically; you run it after adding your key):**
```bash
uv run llm-structured-engine --provider kilo "یه جوک خنده‌دار بگو"
```
One short Persian intent-extraction request through the normal pipeline + schema validation; prints validated JSON with `"provider": "kilo"` and `"model": …`. **Switch back to offline mock:** `LLM_PROVIDER=mock` (no key needed).

## Python library usage

The package uses a `src/llm_structured_engine` layout and exposes a documented `__all__`. `MockProvider` works without `httpx`; real `KiloProvider` requires the optional `kilo` extra. `KiloProvider` can also be imported explicitly from `llm_structured_engine` when the extra is installed.

```python
from llm_structured_engine import MockProvider, extract_intents

provider = MockProvider(default_response='{"language":"en","intents":[]}')
try:
    result = extract_intents(
        "Remind me tomorrow at 9 AM to call Sara.",
        provider,
        reference_datetime="2026-11-30T10:00:00+00:00",
        timezone="UTC",
    )
    print(result.model_dump(mode="json"))
finally:
    provider.close()  # no-op for mock; Kilo closes its owned httpx.Client
```

Use `uv sync` for base installation, `uv sync --extra kilo` for real Kilo use, `uv sync --extra dev` for offline tests, or `uv sync --locked --extra kilo --extra dev`. `uv.lock` is preserved; no `pip`. `llm_structured_engine` is **not** claimed to be published on PyPI; inspect the local wheel/sdist before consumer release.

For real Kilo, construct with an injected `httpx.Client` or close with `with KiloProvider(...) as provider:`. `build_provider(config)` returns a `Provider`; call `close()` for `KiloProvider`. No request is made at construction, and no retry is added. `KNOWN_INTENTS` includes `create_reminder`, `create_task`, `tell_joke`, `general_conversation`, `answer_question`, `unknown`; intent IDs remain open-set. `Pydantic` still validates every provider result. `DateTimePrecision` values are `unknown`, `date`, `daypart`, `hour`, `minute`, `second`. `no_intent` is `ProcessingStatus`, not an intent id. `__version__` is exposed.

### Safe Kilo setup

Edit only gitignored `.env`; never paste a key in chat, a command line, a test, or a report:

```bash
umask 077
cp .env.example .env
$EDITOR .env
# set LLM_PROVIDER=kilo, KILO_MODEL, and KILO_API_KEY inside .env only
chmod 600 .env
```

`KILO_API_KEY` is hidden from `Config` representation, provider repr, logs, and errors. Use `--provider mock` for offline work; a real Kilo call is never started by inspection/tests. See `.env.example`. `Config.from_env(..., dotenv_path=None)` supports offline/library use without implicit `.env` discovery; `Config.from_env` otherwise loads `.env` without overriding real environment variables. `KILO_BASE_URL` defaults to `https://ai-gateway.kilo.ai/api/v1`. No extra `uv sync`/`uv add` command is needed for `MockProvider`.

### Project roadmap

- **Done:** offline `mock`, direct `httpx` `kilo`, strict Pydantic output, English/Persian handling, deterministic datetime subset, provider-agnostic tasks, evaluation reliability, offline regression tests, `uv` packaging, uv-based CI, safe `.env` pattern.
- **Next:** controlled real-Kilo smoke/evaluation after explicit approval; measure semantic quality and reliability on a larger real-provider dataset; compare prompt variants without using historical reports as scores; optional streaming/async only if a concrete consumer needs it.
- **Release polish:** review public API, package wheel, document consumer installation, verify supported Python versions, add consumer examples; no commit/push/deploy without explicit approval.

## Current limitations


- **Foundational, not production.** Single-shot; no retry/repair, streaming, `seed`, concurrency, auth, rate-limit/cost tracking, or DB.
- **Offline mock proves pipeline + deterministic logic, not real language-model accuracy.** Intent-classification quality, entity quality, and `confidence` calibration require a **real LLM** (and evaluation) — see PROJECT_DOCUMENTATION.md.
- **No fabrication is enforced**, but a semantically-wrong-but-schema-valid model answer isn't fully detectable; provider-resolved datetimes are recomputed.
- **Datetime** resolves a **deterministic subset** (Persian+English relative, `at 8 PM`, `20:00`, ISO date + tz; explicit reference + timezone). **No accurate Jalali/Shamsi absolute conversion claimed**; no full NLP dates, ranges, DST-exhaustive guarantees; unknown timezone never assumed; no silent "now".
- `confidence` is model-self-reported; `extra="ignore"`; `intent` open-set; `status=failed` reserved.
- Sync; small modules; no extra frameworks.

## Project status

**Foundational engine / active development.** The goal is a clean, understandable, testable core plus honest documentation of what works offline vs. what needs a real model — not an autonomous assistant. Built while learning AI Engineering; issues and discussion welcome. License: MIT.

Deep reference: **[PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md)**.

## Evaluation engine (offline-first; Persian + English; no API key)

Measures **semantic quality** of intent extraction, not just schema validity. See **`PROJECT_DOCUMENTATION.md`** + **`evals/`** + **`evals/README.fa.md`** (Persian).

```bash
# offline deterministic, reproducible, no network, no credentials (existing command preserved)
uv run python evals/run_eval.py                                   # evals/dataset.jsonl
uv run python evals/run_eval.py --persian                         # ~200 curated Persian cases (evals/persian_dataset.jsonl)
uv run python evals/run_eval.py --json --report evals/report.json # machine-readable report
# regenerate the Persian dataset
uv run python evals/make_persian_dataset.py

# real provider evaluation: EXPLICIT opt-in; spends credits; needs your `.env`
uv run python evals/run_eval.py --persian --mode real --provider kilo --confirm --report evals/report.json
```

**Two modes.** **Offline deterministic** uses controlled `MockProvider` + pure functions — measures **engine + deterministic correctness, NOT real LLM semantic accuracy**. **Real provider** runs the *same* dataset through `build_provider` (mock|kilo); explicit `--mode real --confirm`; never silently spends credits; no keys in reports. (Real mode is not run in CI/tests.)

**Metrics** (definitions in PROJECT_DOCUMENTATION.md): intent detection accuracy; intent precision/recall/F1 (multi-label); multi-intent accuracy; entity precision/recall/F1; datetime accuracy; clarification accuracy; unsupported/invented rate; schema validity; overall case pass rate; per-category. **Model `confidence` is never treated as proof of correctness.** Reports: total/passed/failed, per-category, failure examples, provider/model, timestamp, dataset version. **No secrets.** **No inflated 100% semantic claims** — offline numbers measure engine fidelity; real LLM accuracy requires `--mode real`. **Backward compatible** `uv run python evals/run_eval.py [DATASET]`.

**Kilo `kilo-auto/free`.** Real Kilo evaluation uses your existing `.env` (`LLM_PROVIDER=kilo`, `KILO_API_KEY`, `KILO_BASE_URL`, `KILO_MODEL`); nothing is changed; no key printed; no real call during development/testing.
