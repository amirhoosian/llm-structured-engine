# PROJECT_DOCUMENTATION.md — llm-structured-engine

Comprehensive reference for **Applied AI Engineering** learners. English. Verified against source + offline tests; nothing here claims real-LLM accuracy (no credentials used; no external calls in tests). Project is **sync**, Python **3.11+**, Pydantic **v2**, no extra frameworks.

---

## 1. Product goal

A **Natural Language Intent Extraction Engine**: ordinary human messages in **English + Persian** → **structured, validated JSON** representing **what the user intends to do**, usable by software. It is **not** a generic summarizer/keyword extractor and **not** a chatbot. One message may contain **multiple independent intents**. No DB/frontend/RAG/agents/LangChain/LangGraph/deployment.

## 2. Architecture (responsibilities separated)

```
CLI (app.py)
  → Config.from_env (.env; no hardcoded creds)
  → Provider (mock | KiloProvider)                          [provider.py]
  → prompts.build_messages (schema-embedded; reference+tz; no-invent; EN/FA; multi-intent)
  → Provider.complete(messages) -> raw string
  → parser.parse_provider_extraction (strict JSON + Pydantic; defined recovery)   [parser.py]
  → engine finalize (deterministic; no-fabrication; clarification; multi-intent) [engine.py]
      → language.detect_language                            [language.py]
      → datetime_utils.resolve_datetime                     [datetime_utils.py]
  → IntentExtractionResult (Pydantic) -> validated JSON stdout
```

**Sync/async:** everything synchronous; no async mixing. **Schemas/domain:** `schemas.py`. **Orchestration:** `engine.py`. **Prompt construction:** `prompts.py`. **Provider interface:** `provider.py`. **Kilo HTTP provider:** `kilo_provider.py`. **Offline mock provider:** `mock_provider.py`. **Provider factory:** `llm_client.py`. **Parsing/validation:** `parser.py`. **Date/time normalization:** `datetime_utils.py`. **CLI + wiring:** `app.py`. **Config:** `config.py`.

### Files (all `src/llm_structured_engine/*.py`, kept focused; preferably <200 lines)

- `schemas.py` — Pydantic v2 models + intent-id normalization + schema version.
- `engine.py` — `extract_intents(...)` / `extract_structured(...)`; validation; reference/tz; language; no-fabrication; clarification; status; provider labeling.
- `prompts.py` — `SYSTEM_PROMPT_TEMPLATE`, `USER_PROMPT_TEMPLATE`, `system_prompt`, `build_messages`; embeds `ProviderExtraction.model_json_schema()`.
- `provider.py` — generic `Provider` protocol, `ChatMessage`, `ProviderError`.
- `kilo_provider.py` — `KiloProvider` (real; genuine `httpx`; `POST /chat/completions`; Bearer auth; `response_format json_object`; usage capture; error wrap; empty/shape checks; no secret echo).
- `mock_provider.py` — `MockProvider` (deterministic; queue/responder/default; records calls; safe default; NOT a real LLM).
- `llm_client.py` — provider factory `build_provider(config)`; supports only `mock` and `kilo`.
- `parser.py` — strict object JSON + defined recovery + Pydantic validation; `ParseError`.
- `datetime_utils.py` — `resolve_datetime`, `parse_reference_datetime`, `resolve_timezone`, `is_valid_timezone`.
- `language.py` — `detect_language`, `normalize_unicode`, `normalize_digits`.
- `config.py` — `Config.from_env`; `LLM_PROVIDER`; `KILO_*`; `MOCK_RESPONSE`; no hardcoded credentials.
- `app.py` — `argparse` CLI; `main`; exit codes; `--provider`, `--mock-response[-file]`, `--reference-datetime`, `--timezone`, `--file`, `-`, `--compact`, `--indent`.

**Packaging:** `pyproject.toml`, setuptools package discovery under `src/`, `requires-python>=3.11`, `llm-structured-engine` console script, uv-managed `uv.lock`, runtime deps (`pydantic`, `python-dotenv`), optional `kilo` extra (`httpx`), dev extra (`pytest`, `ruff`, `httpx`). No unnecessary dependencies.

---

## 3. Domain schema (Pydantic v2)

`schemas.py`. `extra="ignore"`, `str_strip_whitespace`, `validate_assignment`. `original_input` **not** stripped.

### `IntentExtractionResult` (overall) — alias `StructuredOutput`
`original_input` (exact; `strip_whitespace=False`; required), `language: Language` (`en|fa|other|unknown`; default `unknown`), `intents: list[Intent]`, `status: ProcessingStatus` (`ok|needs_clarification|partial|no_intent|failed`; default `ok`), `warnings: list[str]`, `reference_datetime: str|null`, `timezone: str|null`, `provider: str`, `schema_version="1.0"`.

### `Intent`
`intent: str` normalized `lower_snake_case` (`normalize_intent_id`; `unknown`; **open set**; known `KNOWN_INTENTS` = `create_reminder`, `create_task`, `tell_joke`, `general_conversation`, `answer_question`, `unknown`); `task: str` (not fabricated; `""` if none); `entities: list[Entity]`; `datetime: DateTimeInfo|null`; `parameters: dict[str, JsonValue]`; `confidence: float` **0..1** (`ge=0, le=1`); `requires_clarification: bool`; `clarification_question: str|null`; `missing_fields: list[str]`; `warnings: list[str]`.

### `Entity`
`type: EntityType` (`person|organization|location|date|time|datetime|number|money|other`; strict); `name: str|null`; `value: JsonValue|null`; `raw_text: str|null`; `metadata: dict[str, JsonValue]`; requires ≥1 of name/value/raw_text.

### `DateTimeInfo`
`original_expression: str|null` (raw, preserved); `resolved_iso8601: str|null` (**tz-aware ISO-8601**; validator `datetime.fromisoformat` + `tzinfo`/`utcoffset` check); `is_resolved`; `timezone: str|null`; `reference_datetime: str|null`; `ambiguous`; `ambiguity_reason: str|null`; `missing: list[str]`; `precision` (`unknown|date|daypart|hour|minute|second`); consistency (`is_resolved` ⇔ `resolved_iso8601`).

### `ProviderExtraction` (provider contract; embedded in prompt; parsed)
`language: Language|null`, `intents: list[Intent]` (default `[]`). Engine fills result-level fields + recomputes `datetime`.

---

## 4. Provider abstraction (API-key-free; no faking)

`Provider` protocol (`provider.py`): `name: str`; `complete(messages) -> str`. Provider selection `LLM_PROVIDER` = **`mock` (default)** | `kilo`; CLI `--provider`. `build_provider(config, mock_response=...)` supports only these two. Core engine depends only on `Provider`. **No real external calls in tests; no API key required.**

### Offline `MockProvider` (`mock_provider.py`) — deterministic, NOT a real LLM
- `responder(messages)->str`, or `responses` queue (FIFO; single string ok), or `default_response`, else **safe schema-valid `{"language": null, "intents": []}`**. `name="mock"`. Records `.calls`. No network, no key. CLI `--mock-response` / `--mock-response-file` / `MOCK_RESPONSE`.
- **Never pretends mock == real LLM:** result `provider="mock"` + warning `"Provider is 'mock' (offline); results are NOT from a real LLM."`. Mock output is still run through the **same** strict parser + Pydantic + deterministic engine; it is not "simulated engine output".

### Real `KiloProvider` (`kilo_provider.py`) — not called offline
- Genuine third-party `httpx` (`httpx.Client(timeout=...)`); sync; `name="kilo"`; `POST {base_url}/chat/completions`.
- `api_key` required (**no hardcoded**; `ProviderError` if empty) and always sent as `Authorization: Bearer …`; `model` required; `temperature`, `timeout`, `json_mode` configurable. `httpx.TimeoutException`/`HTTPError` → `ProviderError`; non-2xx status → `ProviderError`; empty/non-string content → `ProviderError`; unexpected shape → `ProviderError`. No retry (documented limitation).
- `KILO_JSON_MODE=false` disables `response_format` for models without JSON mode; parser stays strict + lenient only on code-fence. **No `json_schema` strict mode** (only `json_object`); we re-validate with Pydantic.
- Error messages never include the key, request headers, or response body. Tests use `httpx.MockTransport`; no network.

### Kilo Gateway (`kilo`)

`PROVIDER_NAMES` includes only `mock` and `kilo`. `LLM_PROVIDER=kilo` constructs `KiloProvider` directly. Env: **`KILO_API_KEY`** (required; no hardcoded; never printed; entered only in `.env`; gitignored; not committed), **`KILO_BASE_URL`** (default `https://ai-gateway.kilo.ai/api/v1`), **`KILO_MODEL`** (required; no default; set a model available to your account; model identifiers are provider-specific; not verified offline; no real call made). `KILO_TEMPERATURE`/`KILO_TIMEOUT`/`KILO_JSON_MODE` apply. **JSON mode is not guaranteed for every Kilo model** — `KILO_JSON_MODE=false` disables `response_format`; strict Pydantic re-validation + defined parsing remains. **Missing `KILO_API_KEY` → `ProviderError(KILO_API_KEY…)`; missing `KILO_MODEL` → `ProviderError(KILO_MODEL…)`.** Result `provider="kilo"`, `model=KILO_MODEL`. **Offline tests use `httpx.MockTransport`; no network.** Switch back: `LLM_PROVIDER=mock`. First real test (user runs after adding key; not run here):

```bash
llm-structured-engine --provider kilo "یه جوک خنده‌دار بگو"
```

### Compatibility
`app.extract_structured` alias `engine.extract_intents`. `schemas.StructuredOutput` alias `IntentExtractionResult`. `parser.ParseError is schemas.StructuredOutputError`. `parser.parse_structured_output` alias. The rejected SDK integration is intentionally absent.

---

## 5. JSON parsing & validation (`parser.py`) — strict + defined recovery

`parse_json_object(raw) -> dict`; `parse_provider_extraction`; `parse_intent_extraction_result`; `parse_structured_output`. **`ParseError`.**

**Recovery policy (well-defined + tested), in order:**
1. reject empty/whitespace-only;
2. strip surrounding whitespace;
3. unwrap **one** ```json / ``` fenced block;
4. **strict `json.loads`; require top-level `dict`.**
**No arbitrary fragment extraction.** Rejected: **JSON arrays**, **primitives** (string/number/float/bool/null), invalid JSON, **trailing garbage**, **comments**, **trailing commas**, single quotes, **NaN/Infinity** (`parse_constant` + finite check), empty, non-string, **prose-wrapped**, **array-wrapped**, fenced arrays. **Schema validation** (`model_validate`) wrapped as `ParseError`. (Earlier prose-mining was intentionally removed.) `_CODE_FENCE_RE`. UTF-8.

---

## 6. Intent-extraction pipeline & no-fabrication (`engine.py`)

`extract_intents(text, provider, *, reference_datetime=None, timezone=None, language=None) -> IntentExtractionResult`.

1. **`_validate_input`**: string, non-empty after strip, not only-NUL; `original_input` preserved **exactly**. `EngineError`.
2. NFC normalize (`unicodedata`); original kept. `detect_language`.
3. **Reference + timezone**: `parse_reference_datetime`; `resolve_timezone`; invalid tz/reference → warning + unresolved (never assume). `reference_datetime` output ISO; `timezone` output IANA.
4. `prompts.build_messages(normalized, reference_datetime=..., timezone=..., language=...)`.
5. `provider.complete` → `ProviderError` wrapped `EngineError`.
6. `parse_provider_extraction`.
7. **`_finalize`** each intent independently (multi-intent preserved):
   - recompute `datetime` deterministically from `original_expression` + reference + tz; **provider `resolved_iso8601` ignored**; `original_expression` preserved; no invented time/date.
   - `intent` normalized; `confidence` validated; task not fabricated.
   - **clarification safety net**: `create_reminder` + empty `task` → `missing_fields+=task`; `create_reminder` + unresolved `datetime` → `missing_fields+=…`; `requires_clarification = provider_flag OR missing`; `clarification_question` generated (Persian if `fa`, else English) when none. Non-reminder intents not forced.
8. `_status`: `no_intent` (empty); `needs_clarification`; `partial` (intent warnings); `ok`. `failed` reserved. Overall `warnings` (+ per-intent); mock label; reference/tz notes.
9. **Reference warnings** when no reference; unknown timezone; unparseable reference. No silent timezone assumption.

**Original goal examples** are supported as **prompt + schema + engine guarantees**, not hardcoded input→output mappings. Offline tests verify pipeline + deterministic logic with **controlled mock responses**; **actual intent-classification accuracy requires a real LLM** (see §10).

- **A** `فردا ساعت ۸ شب یادم بنداز به علی زنگ بزنم` → `create_reminder`, task call Ali, person `علی`, resolved `…T20:00` +tz when reference+tz, no unnecessary clarification.
- **B** `فردا یادم بنداز با علی تماس بگیرم` → reminder + task + person + **time missing** → `requires_clarification`, no invented time.
- **C** `یه جوک بگو و فردا ساعت ۹ شب یادم بنداز…` → `tell_joke` + `create_reminder`, both preserved.
- **D** `یه جوک خنده‌دار بگو` → `tell_joke`/conversational, not reminder.
- **E** `Remind me tomorrow at 8 PM to call Ali.` → English equivalent.
- **F** `جمعه ساعت ۸ یادم بنداز` → reminder; **missing task** + **`Friday at 8`-style AM/PM / which-day ambiguity** → `requires_clarification`, `clarification_question`, no fabrication. (The exact strings aren't hardcoded.)

---

## 7. Date/time correctness (`datetime_utils.py`) — deterministic; no guessing

`resolve_datetime(original_expression, reference_datetime, timezone) -> DateTimeInfo`; `parse_reference_datetime`; `resolve_timezone`; `is_valid_timezone`. `zoneinfo.ZoneInfo`. `original_expression` always preserved.

**Resolved to tz-aware ISO-8601 only if ALL hold:** parseable expression; **known timezone** (explicit IANA `timezone`, OR tz-aware reference, never assumed); known day; known time; no ambiguity; **`reference_datetime` present when relative**. Otherwise `resolved_iso8601=null`, `is_resolved=false`, `missing[]`, `ambiguous`, `ambiguity_reason`. **No invented date/time.**

**Reference + timezone:** explicit `reference_datetime` (ISO; naive + `timezone` attached; naive + no tz → unusable; invalid → warning) + `timezone` (IANA). **Never silently assume unknown timezone**; invalid `timezone` → unresolved + warning, no fallback to a guessed zone. **Reference timezone used when no explicit `timezone`** (reference itself tz-aware). CLI `--reference-datetime` + `--timezone`; env `REFERENCE_DATETIME`/`TIMEZONE`; `engine` args.

**Supported deterministic subset (Persian + English):**
- Relative day: `today/امروز`, `tomorrow/فردا`, `day after tomorrow/پس‌فردا`, `yesterday/دیروز`, weekdays (`Friday`/`جمعه`…; `next/آینده`; needs reference; no guessing which day).
- Time: `H`, `HH:MM`, `at H`, `8 AM/PM`, `a.m/p.m`, 24h, Persian `ساعت H[:MM]`, dayparts `صبح/ظهر/عصر/شب`; **AM/PM not guessed** (`am_pm` missing + `ambiguous`).
- Absolute ISO `YYYY-MM-DD` + time (not Jalali).
- **Persian digits** (U+0660–9 / U+06F0–9 → ASCII).
- Precision `date|minute`…; `original` not replaced.

**Persian (Farsi):** `language.detect_language` (Persian letters `پ چ ژ گ ی ک` + Persian digits → `fa`; Latin → `en`; else `other`/`unknown`); prompt says EN→EN, FA→FA, **no translation**; UTF-8; `ensure_ascii=False`; NFC; ZWNJ(`\u200c`)/LRM/RLM handled in datetime matching; `original_input` preserved. Relative Persian + Persian digits resolved. **NOT claimed:** accurate Jalali/Shamsi **absolute** calendar conversion; full NLP date parsing; every colloquial phrasing. Persian *quality* ultimately depends on provider LLM for extraction, but **datetime resolution itself is deterministic**.

**Ambiguity** `Friday at 8` / `جمعه ساعت ۸`: no AM/PM guess; which-Friday unknown without reference; → unresolved + `ambiguous` + `missing` + clarification. Unknown timezone → unresolved. Missing time → no invented time.

---

## 8. CLI (`app.py`)

`llm-structured-engine` (console) / `python -m llm_structured_engine.app`. **sync.** `main(argv)->int`.

- Input: positional `text`, `--file PATH` (UTF-8), stdin `-` (or piped). Empty/whitespace → error.
- `--provider mock|kilo`, `--mock-response`, `--mock-response-file`, `--reference-datetime`, `--timezone`, `--compact`, `--indent N`.
- Config `Config.from_env()` (`.env`). `provider` CLI overrides `LLM_PROVIDER`.
- **stdout** validated JSON (`model_dump(mode="json")`, `ensure_ascii=False`); **stderr** errors, **no traceback**, **no secrets**.
- **Exit codes:** `0` success; `1` app/runtime (config, provider, parse, engine, I/O); `2` argparse usage. `original_input` exact; `provider`/`warnings` shown.
- **Offline:** `LLM_PROVIDER=mock`, no key needed. **Real:** `--provider kilo` + `KILO_API_KEY`/`KILO_MODEL` → error if missing (no key printed).

---

## 9. Configuration (`config.py`, `.env`, `.env.example`) — no hardcoded credentials

**Single `.env`** (gitignored; safe placeholder; no fake credentials) is the **only** place for future real credentials. `load_dotenv(".env")` (no override of real env). `.env.example` template. **Secrets never printed/logged.**

| Var | Default | Notes |
|---|---|---|
| `LLM_PROVIDER` | `mock` | `mock`\|`kilo` |
| `KILO_API_KEY` | — | required **only** `kilo`; no default; never hardcoded |
| `KILO_BASE_URL` | `https://ai-gateway.kilo.ai/api/v1` | Kilo gateway base URL |
| `KILO_MODEL` | — | required **only** `kilo`; no default |
| `KILO_TEMPERATURE` | `0.0` | 0 for structured |
| `KILO_TIMEOUT` | `60.0` | seconds; >0 |
| `KILO_JSON_MODE` | `true` | `json_object`; false for models w/o it |
| `MOCK_RESPONSE` | — | controlled mock raw response |
| `REFERENCE_DATETIME` / `TIMEZONE` | — | date/time context defaults |

Invalid provider/number/bool → `ConfigError`. `Config` frozen. `from_env(env=…, dotenv_path=…)` testable.

---

## 10. What requires a real LLM / API key (NOT verifiable offline)

The architecture enables a real provider; **offline tests don't prove model accuracy.** Requires `LLM_PROVIDER=kilo` + `KILO_API_KEY` + `KILO_MODEL` (+ base URL) and a real call:

- **Actual intent-classification accuracy** on real Persian/English (incl. colloquial, mixed, code-switching); `intent`/`task` quality; entity extraction quality; `confidence` calibration.
- **LLM producing schema-valid JSON** (mitigated by `json_object` + strict re-validation + no trusting resolved datetimes, but provider behavior varies).
- **Provider-specific JSON-mode** support (`KILO_JSON_MODE=false` fallback); provider `json_schema` strict mode not used.
- **Real `chat/completions` request/response** against a live endpoint (wrapper verified with `httpx.MockTransport`; no live call made).
- **Jalali/Shamsi absolute conversion**, **`zoneinfo` tz database freshness**, **all** NLP date phrasings (only deterministic subset + LLM fallback; LLM output still passed through deterministic resolver which can mark unresolved).
- **LLM semantic no-fabrication** beyond deterministic safeguards + prompt (we recompute datetime + require fields, but can't prove a model never invents `task`/entities; strict validation rejects malformed, not semantically wrong-but-valid).

### Known limitations
- Single-shot; **no retry/repair** on transient API error or invalid model JSON; no streaming; no `seed`.
- `confidence` is model-self-reported (not recalibrated); `status=failed` not produced by `engine` (CLI returns error); `partial` only for intent warnings.
- Deterministic datetime covers a **subset**; no Jalali absolute; no DST edge-case exhaustive tests; no `reference_datetime` auto-"now" (must be explicit); no `datetime` range/duration; no Persian month names (relies on LLM + preserved original).
- `extra="ignore"` silently drops unknown keys; `intent` open set (not a closed enum); `language` `other/unknown`.
- Mock is rule-free controlled/safe output, **not** NLU.
- No authentication/rate-limit/cost tracking; no concurrency; sync.
- Real smoke tests against Kilo require a real key and network access; none are run in CI or in this offline audit.

---

## 11. Testing (offline; no key; no network) + quality

`pytest` (config `pythonpath=src`, `testpaths=tests`). **All offline** (`MockProvider`, `httpx.MockTransport`). No real API.

- `test_schemas.py` — schema, normalization, confidence range, entity, DateTimeInfo ISO/tz, multi-intent, alias, rejection, JSON-schema-for-prompt, Persian.
- `test_parser.py` — object-only, fence, whitespace, **reject arrays/primitives/empty/invalid/trailing/comments/NaN/Infinity**, no-fragment-salvage, schema validation, provider parse, alias, **defined recovery**.
- `test_datetime.py` — Persian+English relative, ref+tz, Asia/Tehran/UTC, Persian digits, daypart, weekday, 24h, ISO, original preserved, **no invented time/date, AM/PM not guessed, which-Friday, unknown tz not assumed, naive-ref, invalid ref, empty**.
- `test_engine.py` — **examples A–F**, multi-intent, conversational, Persian/English, original preserved, language, no-fabrication, clarification, unknown tz, no-reference, mock-labeled, provider-error, invalid output, empty.
- `test_llm_client.py` — mock behavior, provider factory, missing key/model, unknown provider, text-task usage/json-mode, **no secret leak**.
- `test_kilo_provider.py` — real httpx request URL/headers/payload, Bearer auth, JSON mode, 401/403/429/5xx, timeout/connect errors, malformed JSON/shape, usage metadata, full pipeline, **no secret leak**.
- `test_config.py` — defaults, mock no key, provider, invalid, mock response.
- `test_app.py` — **offline CLI**, Persian+English, **multi-intent**, unicode, compact, stdin/file, empty, malformed/array reject, **exit codes**, missing key, no traceback.

**Commands:** `pytest`, `pytest -q`, `ruff check src tests`, `python -m compileall src`. Offline CLI checks in §8. (Earlier full suite run: see final report.)

---

## 12. Design decisions & rationale

- **Strict provider-schema validation + lenient ONLY code-fence**, not arbitrary fragment salvage (§5). 
- **Deterministic re-derivation of `datetime`** + ignoring provider-resolved value; strict no-invention; **never assume unknown tz** (§6/§7).
- **Clarification safety net** for `create_reminder`, honest `missing_fields`, generated concise bilingual question; no fabricated task (§6).
- **Multi-intent** list; nothing overwrites; `_finalize` per intent (§3/§6).
- **Provider protocol + mock + kilo**; default mock; no faking; clean offline; real provider added by config only (§4/§10).
- **Sync** simplicity; no unnecessary deps; Pydantic v2; `StrEnum`; `zoneinfo`.
- **`original_input` unstripped**; `original_expression` preserved; Persian Unicode normalized for matching only.
- **Provider-agnostic aliases** kept where useful (`StructuredOutput`, `parse_structured_output`, `extract_structured`).
- **Persian support** deterministic at language+digit+relative-time layer; **not** claiming Jalali conversion.
- **Credentials only in single `.env`**; gitignored; never printed.

---

## 13. Enabling a real provider later (no core rewrite)

```bash
# edit ONLY .env
LLM_PROVIDER=kilo
KILO_API_KEY=…              # real key; never commit
KILO_BASE_URL=https://ai-gateway.kilo.ai/api/v1
KILO_MODEL=…                # model available to your account
KILO_JSON_MODE=true         # false if the model lacks JSON mode
```
Then `uv run llm-structured-engine "…" --reference-datetime … --timezone Asia/Tehran`. No code changes; engine/provider contract unchanged; tests remain offline. Provide reference+timezone for reliable Persian/English relative-date resolution.

## 14. Quick run

```bash
uv sync --extra kilo --extra dev
uv run llm-structured-engine "Remind me tomorrow at 8 PM to call Ali." --provider mock \
  --reference-datetime 2026-11-29T10:00:00+00:00 --timezone UTC
uv run pytest -q
```

Offline mock; no API key; no network; Persian + English; multi-intent; strict validated JSON.

---

## Evaluation engine (Phase: semantic quality; offline-first; reuses provider abstraction)

`evals/`. **Reuses** `extract_intents`, Pydantic schemas, `build_provider`, `resolve_datetime`, `MockProvider`. No new deps. No `.env` change; no Kilo model change; no real API in dev/testing; no push/deploy. Backward-compatible `uv run python evals/run_eval.py [DATASET]`. Persian docs `evals/README.fa.md`. Per-file <200 where reasonable (scoring split `evals/scoring.py`).

**Architecture**
- `evals/dataset.py` — `EvalCase` (Pydantic v2) + `load_dataset` (JSONL; kind validation; duplicate-id; `kind∈{engine,datetime,language,parser,engine_reject}`) + `dataset_version` (sha256) + `CATEGORIES`. Cases NOT hardcoded in engine.
- `evals/scoring.py` — per-case `eval_engine`/`eval_datetime`/`eval_language`/`eval_parser`/`eval_engine_reject`, `CaseResult`, `run_case`, `_Counting`.
- `evals/metrics.py` — `prf`, `MetricBook`. 
- `evals/report.py` — `build_report` + `write_report` + `redact` (drops key/token/secret/password/credential keys; no secrets).
- `evals/run_eval.py` — `run`, `main`, modes. 
- `evals/dataset.jsonl` (111 regression) + `evals/persian_dataset.jsonl` (~200 curated Persian; `evals/make_persian_dataset.py`).

**Modes**
1. **offline_deterministic** (default): no creds/network; controlled `MockProvider` for `kind=engine` + pure funcs. Measures ENGINE + DETERMINISTIC correctness, **NOT real LLM semantic accuracy**. `is_real_llm_evaluation=false`, `track2...NOT EVALUATED`, `api_calls_made=0`. 
2. **real_provider**: same `kind=engine` cases via `build_provider(replace(config, provider=...))` (mock|kilo; e.g. **Kilo `kilo-auto/free`**, `KILO_API_KEY` from `.env`, never printed; provider+model recorded). **Explicit `--mode real --confirm`; refuses without `--confirm`; never silently spends credits; `_Counting` records `api_calls_made`.** Not run in tests (mocked). `is_real_llm_evaluation=true`. In real mode, `mock` is ignored; non-`engine` kinds skipped.

**CLI**: `uv run python evals/run_eval.py [--persian|DATASET] [--mode offline|real] [--provider kilo|mock] [--confirm] [--json] [--report PATH]`. No `API key` output.

**Metric definitions** (multi-label; `confidence` NOT correctness; micro-aggregated; empty==empty→1):
- `intent_detection_accuracy` = exact expected-intent-set match rate over intent-scored cases. `intent_precision=TP/(TP+FP)`, `intent_recall=TP/(TP+FN)`, `intent_f1=2PR/(P+R)`. `multi_intent_accuracy` = fraction with correct count + ids (multiple expected intents handled; no merging/loss). `entity_precision/recall/f1` on entity-name sets. `datetime_accuracy` on `datetime_resolved`+`datetime_iso`. `clarification_accuracy` on `requires_clarification`. `unsupported_invented_rate` = (schema-invalid OR invented task/entity/datetime OR unsupported→intent)/applicable; lower better. `schema_validity_rate`. `overall_case_pass_rate`. Per-category. Failure examples + categories. (Reported metrics computed; nothing manufactured.)

**Persian dataset** categories (≈14 required + `negative_no_invention`): single_intent, multiple_intents, ambiguous, missing_information, requires_clarification, persian_dates, relative_datetime, time_timezone, numbers_entities, informal_persian, mixed_language, conversational, unsupported, long_context, negation_correction, negative_no_invention. Persian `fa`, Persian digits, ZWNJ, relative `امروز/فردا/پس‌فردا/دیروز/جمعه/ساعت/صبح/شب`, `kilo-auto`... not hardcoded. Unknown timezone/no-reference → unresolved (not assumed). Jalali absolute NOT claimed.

**No inflated claims**: offline `1.0` == engine + controlled-mock fidelity, not real semantic accuracy. Real semantic accuracy only in `real_provider` + reported as measured.

**Tests** `tests/test_evals.py`: metric math (P/R/F1, micro, multi, confidence-not-correctness, empty), dataset validation, no-secret redaction, `build_report`/`write_report`, offline mode, backward-compat shape, CLI, real-provider mode + `--confirm` + mocked provider + no secrets.

**Verify**: `uv run pytest`, `uv run ruff check`, `uv run python -m compileall`, `uv run python evals/run_eval.py`, `uv run python evals/run_eval.py --persian`.

---

## Phase 1 — Evaluation observability & scoring audit (no metric semantics changed)

**Per-case diagnostics** (`evals/scoring.py::CaseResult`, additive; existing `_score`/`book`/`metrics` aggregation + `unsupported_invented_rate` unchanged). Each `CaseResult` + `failure_examples` now carries (all JSON-serializable; **no secrets**):
- `actual`: validated `IntentExtractionResult.model_dump(mode="json")`; `raw_provider`: raw provider string **only if a recording provider exposes it** (`_Counting.last_raw`; offline mock `None`; not invented); `_scrub_secrets` + `report.redact`; **no API keys/authorization/tokens**.
- `expected` (dataset labels unchanged; `evals/pilot_20.jsonl` not modified); `failures` exact; `expected_vs_actual` (intent ids, n_intents, entity names, language, requires_clarification, original).
- `metric_results`: per-metric `{applicable, predicted, expected, tp/fp/fn, passed, ...}` for **intent, multi_intent, entities, datetime, clarification, schema_validity, language, original_preserved**; `schema_validity`.
- `provider_failure` vs `invalid_output` vs semantic separated; `provider_failure` (no `actual`) vs `invalid_output` vs `intent_mismatch`/`multi_intent_loss`/`entity_mismatch`/`datetime_wrong`/`clarification_*`.
- `invented`: `{applicable, passed, violation, triggered_rules, applicable_rules, unsupported_intent, invented_content, missing_information}`.

**Invented-output diagnostics** (`_norm`; semantics unchanged; currently still `unsupported_invented_rate=invented_bad/invented_total`): exact `triggered_rules` per finding; separate `applicable_but_passed` vs `violation`; `invented_applicable`; rules `no_fabricated_datetime:resolved_iso8601.startswith('1999')`, `n_intents==0_and_no_expected_ids:but_intents_present`, `no_fabricated_task_or_task_empty:non_empty_task_and_no_expected_ids`. **Explicit distinction:** `unsupported_intent` (model shouldn't act / `n_intents==0`, no intent emitted) vs `invented_content` (unsupported/invented task/entity/datetime added) vs `missing_information` (`requires_clarification`, honest, NOT invention). 

**Entity scoring audit (CURRENT precise behavior; unchanged):** `eval_engine` `names={e.name for i in intents for e in i.entities if e.name}`; check `set(exp.entity_names) <= names`; `book.add_entity(names, set(exp.entity_names))`; `entity_precision=TP/(TP+FP)`, `entity_recall=TP/(TP+FN)`, `entity_f1`; micro; **exact `name` string match**; `value`/`raw_text` NOT matched; **`type` NOT scored**; **extra predicted names = FP always**; expected-only = FN; FP-only cases don't `fail`; missing `entity_names` → no entity metric. **Unicode/ZWNJ:** `schemas.Entity` `str_strip_whitespace` (no NFC); `language.normalize_unicode` (NFC + `\u200c`→space + digits) exists but **NOT applied in entity scoring**; no case-fold; no transliteration. **NO fuzzy matching / aliases / substring / Persian↔Latin equivalence introduced**; no labels changed. Per-case TP/FP/FN exposed. 

**No-fabrication audit + proposed reliable design (NOT yet implemented; existing `unsupported_invented_rate` kept):** weaknesses = `starts_with("1999")`, `task.strip() and not expected_ids`, `n_intents==0`, dependence on dataset `no_fabricated_*` flags, `_finalize` recomputes `datetime` from `original_expression` (provider `resolved_iso8601` overwritten) but `original_expression` can be invented + not verified vs input, `extra="ignore"`, no entity provenance check, conservative. Proposed (future, independently tested): keep `_finalize`, compare `original_expression` + `task` + `entity.name/value` against normalized input, re-run `resolve_datetime`, require known tz/ref + `is_resolved`, distinguish `unsupported_intent`/`invented_content`/`missing_information`, `_score no_fabrication`, expose `invented_case_id` + rule + `applicable`. 

**Real-LLM exception safety (Phase1 `_norm` prior + retained):** `provider_failure`/`invalid_output` not counted semantic/invented; no retry; `raw_provider` scrubbed; no exception text. 

**Tests** `tests/test_observability.py`: actual preserved, raw when available + redacted + `None` when not, secret scrub, `metric_results`, `expected_vs_actual`, invented rule + applicable-passed + unsupported/invented/missing, provider_failure vs invalid_output, scoring unchanged, JSON round-trip. **No real provider.**

**Real-pilot exposure:** rerun same `evals/pilot_20.jsonl` `--mode real --provider kilo --confirm`; new report `failure_examples[]` + `metric_results` + `invented` + `actual` + `raw_provider` (scrubbed) + `expected_vs_actual`; **existing `evals/pilot_20_report.json` not overwritten/modified; `.env`/Kilo unchanged.** 

**`accuracy_per_dimension no_fabrication` still `null`; `metric_results.no...` + `unsupported_invented_rate` expose it; not silently changed.**
