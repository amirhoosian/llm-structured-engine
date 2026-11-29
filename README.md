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
  → Provider                          (MockProvider | OpenAICompatibleProvider)            [provider.py]
  → parser.parse_provider_extraction  (strict JSON object + Pydantic v2; defined recovery) [parser.py]
  → engine.finalize                   (language; deterministic datetime; no-fabrication;
                                       clarification; status; multi-intent)                [engine.py]
      → language.detect_language      (Unicode-script; Persian digits)                     [language.py]
      → datetime_utils.resolve_datetime (tz-aware ISO-8601; never invents)                 [datetime_utils.py]
  → IntentExtractionResult            (Pydantic v2; validated JSON)                        [schemas.py]
```

Responsibilities are separated: **schemas** (`schemas.py`), **orchestration** (`engine.py`), **prompts** (`prompts.py`), **provider interface** (`provider.py`), **OpenAI-compatible provider** (`openai_provider.py`), **offline mock provider** (`mock_provider.py`), **parsing/validation** (`parser.py`), **date/time** (`datetime_utils.py`), **language** (`language.py`), **CLI** (`app.py`), **config** (`config.py`). **Synchronous**; no async mixing. No frontend, database, RAG, agents, LangChain/LangGraph. Modules kept small. Full reference: **[PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md)**.

### Provider architecture

`Provider` protocol: `complete(messages) -> raw string`. Selectable with `LLM_PROVIDER` / `--provider`:

- **MockProvider (default; `mock`)** — deterministic, **offline, no API key**. Returns a **safe schema-valid** payload, or **controlled** responses (`responder`, FIFO `responses`, `default_response`, `--mock-response[-file]`, `MOCK_RESPONSE`). Records calls. **Not a real LLM**; results are labeled `provider="mock"` + a warning, and still go through the *same* strict parser + validation + deterministic engine. **Offline mock tests do not prove real LLM accuracy.**
- **OpenAICompatibleProvider (`openai`; also powers `kilo`)** — **real** `openai.OpenAI` Chat Completions against any **OpenAI-compatible** `OPENAI_BASE_URL` (OpenAI, Ollama, LM Studio, vLLM, Groq, OpenRouter, …). `json_object` mode + strict re-validation. `OPENAI_API_KEY` required, **no hardcoded credentials**. Adding a key enables a real model **without rewriting the core engine**.

Backward-compatible aliases: `LLMClient`, `LLMError`, `StructuredOutput`, `parse_structured_output`, `extract_structured`, `ParseError`. `build_provider(config)`.

## Install & run — no API key needed

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

cp .env.example .env                 # safe template; a placeholder .env already exists; no secrets
# Python 3.11+
```

**Offline (default `LLM_PROVIDER=mock`, no key, no network):**
```bash
llm-structured-engine "Remind me tomorrow at 8 PM to call Ali." \
  --reference-datetime 2026-11-29T10:00:00+00:00 --timezone UTC

llm-structured-engine "فردا ساعت ۸ شب یادم بنداز به علی زنگ بزنم" \
  --reference-datetime 2026-11-29T10:00:00+03:30 --timezone Asia/Tehran

llm-structured-engine "یه جوک بگو و فردا ساعت ۹ شب یادم بنداز به علی زنگ بزنم"   # multi-intent
```

Also `python src/app.py "…"`, or `python -m app "…"`. Input: positional text, `--file PATH` (UTF-8), or stdin `-`. Validated JSON → **stdout** (`ensure_ascii=False`; Persian readable); errors → **stderr**, no tracebacks, no secrets. **`--reference-datetime` + `--timezone`** (or `REFERENCE_DATETIME`/`TIMEZONE`) for reliable relative-date resolution. `--compact`, `--indent`. **Exit codes:** `0` ok; `1` app/config/provider/parse error; `2` usage. Inject `--mock-response` for controlled offline demos/tests.

## Run the tests

```bash
pytest                 # offline; no API key; no network; mocked provider + mocked SDK
ruff check src tests   # static checks (if ruff installed)
python -m compileall -q src tests
```

## Kilo Gateway (real LLM, OpenAI-compatible)

[Kilo Gateway](https://kilo.ai) is supported as a first-class **`kilo`** provider via the same OpenAI-compatible path (existing `mock` + `openai` still work; nothing in the engine changes). Edit **only `.env`** (gitignored; never commit your key; nothing is hardcoded; your key is never printed):

```bash
LLM_PROVIDER=kilo
KILO_API_KEY=…                 # your key; entered ONLY in .env, never in chat
KILO_BASE_URL=https://ai-gateway.kilo.ai/api/v1
KILO_MODEL=…                   # a model available to your account; NO default
```

**Choose a model** by setting `KILO_MODEL` to an identifier available to your account (check your Kilo dashboard, or the gateway's model list with your key when ready; model availability depends on your account). No model name is hardcoded. **JSON mode:** `OPENAI_JSON_MODE=true` (default) sends `response_format={"type":"json_object"}`; **not every model supports it** — set `OPENAI_JSON_MODE=false` if your chosen model rejects it; output is strictly re-validated regardless. `OPENAI_TEMPERATURE`/`OPENAI_TIMEOUT` apply.

**First real test (not run automatically; you run it after adding your key):**
```bash
llm-structured-engine --provider kilo "یه جوک خنده‌دار بگو"
```
One short Persian intent-extraction request through the normal pipeline + schema validation; prints validated JSON with `"provider": "kilo"` and `"model": …`; fails gracefully on missing key, missing model, connectivity, auth, or invalid JSON; **never prints secrets**. **Switch back to offline mock:** `LLM_PROVIDER=mock` (no key needed).

## Configure a real provider later

## Configure a real provider later

Edit **only `.env`** (gitignored; never commit real credentials; nothing hardcoded):

```bash
LLM_PROVIDER=openai
OPENAI_API_KEY=…                 # real key; single place for credentials
OPENAI_BASE_URL=https://api.openai.com/v1   # or any OpenAI-compatible URL
OPENAI_MODEL=gpt-4o-mini
OPENAI_JSON_MODE=true            # false for providers without JSON mode
# OPENAI_TEMPERATURE=0.0  OPENAI_TIMEOUT=60.0
```

No code changes. Local free providers: `OPENAI_BASE_URL=http://localhost:11434/v1` (Ollama), `OPENAI_API_KEY=not-needed`. **Real-LLM semantic accuracy is not verified offline.**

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
python3 evals/run_eval.py                                   # evals/dataset.jsonl
python3 evals/run_eval.py --persian                         # ~200 curated Persian cases (evals/persian_dataset.jsonl)
python3 evals/run_eval.py --json --report evals/report.json # machine-readable report
# regenerate the Persian dataset
python3 evals/make_persian_dataset.py

# real provider evaluation: EXPLICIT opt-in; spends credits; needs your `.env`
python3 evals/run_eval.py --persian --mode real --provider kilo --confirm --report evals/report.json
```

**Two modes.** **Offline deterministic** uses controlled `MockProvider` + pure functions — measures **engine + deterministic correctness, NOT real LLM semantic accuracy**. **Real provider** runs the *same* dataset through `build_provider` (mock|openai|kilo); explicit `--mode real --confirm`; never silently spends credits; no keys in reports. (Real mode is not run in CI/tests.)

**Metrics** (definitions in PROJECT_DOCUMENTATION.md): intent detection accuracy; intent precision/recall/F1 (multi-label); multi-intent accuracy; entity precision/recall/F1; datetime accuracy; clarification accuracy; unsupported/invented rate; schema validity; overall case pass rate; per-category. **Model `confidence` is never treated as proof of correctness.** Reports: total/passed/failed, per-category, failure examples, provider/model, timestamp, dataset version. **No secrets.** **No inflated 100% semantic claims** — offline numbers measure engine fidelity; real LLM accuracy requires `--mode real`. **Backward compatible** `python3 evals/run_eval.py [DATASET]`.

**Kilo `kilo-auto/free`.** Real Kilo evaluation uses your existing `.env` (`LLM_PROVIDER=kilo`, `KILO_API_KEY`, `KILO_BASE_URL`, `KILO_MODEL`); nothing is changed; no key printed; no real call during development/testing.
