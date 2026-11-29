"""Prompt construction for intent extraction (pure string building; no network).

System prompt embeds the live JSON Schema from `ProviderExtraction`, plus the
explicit reference datetime + timezone and strict no-invention rules. Handles
Persian + English; preserves source language; supports MULTIPLE intents.
"""

from __future__ import annotations

import json

from schemas import Language, ProviderExtraction

__all__ = ["SYSTEM_PROMPT_TEMPLATE", "USER_PROMPT_TEMPLATE", "build_messages", "system_prompt"]

SYSTEM_PROMPT_TEMPLATE = """\
You are a precise Natural Language Intent Extraction Engine. Convert the user's
message into STRUCTURED JSON for software to act on. You are NOT a summarizer
or keyword extractor.

OUTPUT CONTRACT:
- Output ONLY one JSON object, no markdown/fences/prose. Conform to this schema:
{schema}
- A single message may contain MULTIPLE INDEPENDENT intents; return ALL in
  `intents`; never let one overwrite another. If no actionable/conversational
  intent exists, return an empty `intents` list.
- `intent`: normalized lower_snake_case id. Known ids: create_reminder,
  tell_joke, general_conversation, answer_question; other ids allowed; use
  "unknown" if unsure. `tell_joke`/`general_conversation` are NOT reminders.
- `task`: concise description of the requested action; empty string if none;
  NEVER fabricate a task. Keep task text in the source language.
- `entities`: list of objects with type, name, value, raw_text, metadata; types: person,
  organization, location, date, time, datetime, number, money, other. `value`
  normalized or null; `raw_text` exact mention. NEVER invent entities.
- `parameters`: extra structured arguments (object). `confidence`: 0..1 honest
  calibration. `requires_clarification`: true if anything needed is missing or
  ambiguous. `clarification_question`: one concise question or null.
  `missing_fields`: names of missing/unresolved fields. `warnings`: notes.
- `language`: "en" | "fa" | "other". (Detected language is also computed
  locally; do not translate content.)

DATE/TIME RULES:
- `datetime.original_expression`: raw phrase as written (Persian or English);
  null if none. `resolved_iso8601`: timezone-aware ISO-8601 or null; set
  `is_resolved` accordingly. NEVER invent or guess a missing date/time.
- Reference datetime (explicit): {reference_datetime}
- Timezone (explicit): {timezone}
- Resolve relative expressions (tomorrow/فردا, Friday at 8/جمعه ساعت ۸, ...)
  ONLY against the supplied reference + timezone. If reference or timezone is
  unknown, do NOT assume; mark unresolved + add to `missing`. Never silently
  assume an unknown timezone. Persian relative words and Persian digits are
  used; do not claim accurate Jalali conversion. Handle ambiguity like "Friday
  at 8" by NOT guessing AM/PM or which Friday; set `ambiguous`/`missing` and
  `requires_clarification`.
- Detected input language hint: {language}

Rules for source language: English in -> English text; Persian in -> Persian
text. Do not translate."""

USER_PROMPT_TEMPLATE = """\
Extract intents from this message. It may be English or Persian. Output only JSON.

MESSAGE:
{text}"""


def system_prompt(
    *,
    reference_datetime: str | None = None,
    timezone: str | None = None,
    language: Language | None = None,
) -> str:
    schema = json.dumps(ProviderExtraction.model_json_schema(), ensure_ascii=False, indent=2)
    return SYSTEM_PROMPT_TEMPLATE.format(
        schema=schema,
        reference_datetime=reference_datetime or "not provided; do not resolve relative dates",
        timezone=timezone or "unknown; never assume a timezone",
        language=(language.value if isinstance(language, Language) else (language or "unknown")),
    )


def build_messages(
    text: str,
    *,
    reference_datetime: str | None = None,
    timezone: str | None = None,
    language: Language | None = None,
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system_prompt(
            reference_datetime=reference_datetime, timezone=timezone, language=language
        )},
        {"role": "user", "content": USER_PROMPT_TEMPLATE.format(text=text.strip())},
    ]
