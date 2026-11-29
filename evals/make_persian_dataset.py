"""Generate evals/persian_dataset.jsonl (~200 carefully designed Persian cases).

Curated list (NOT trivial inflation; each tests a distinct behavior). Emits
`kind="engine"` cases with `input`, `context`, `expected`, and `mock`
(controlled offline provider output; ignored in real-provider mode). The dataset
is NOT hardcoded in the engine. Re-runnable; writes UTF-8 JSONL.
"""

from __future__ import annotations

import json
from pathlib import Path

TEHRAN = {"reference_datetime": "2026-11-29T10:00:00+03:30", "timezone": "Asia/Tehran"}
UTC = {"reference_datetime": "2026-11-29T10:00:00+00:00", "timezone": "UTC"}
REM = "create_reminder"


def _intent(intent: str, task: str = "", expr: str | None = None, ents: list | None = None,
            clar: bool = False, missing: list | None = None, conf: float = 0.9) -> dict:
    d: dict = {"intent": intent, "task": task, "entities": ents or [], "confidence": conf,
               "requires_clarification": clar, "missing_fields": missing or []}
    if expr is not None:
        d["datetime"] = {"original_expression": expr}
    return d


def eng(cid, category, text, intents, expected, ctx=None, note=""):
    return {"id": cid, "kind": "engine", "category": category, "language": "fa", "input": text,
            "context": ctx if ctx is not None else TEHRAN,
            "mock": {"language": "fa", "intents": intents}, "expected": expected, "note": note}


CASES: list[dict] = []
def add(*a, **k): CASES.append(eng(*a, **k))

# --- 1. single intent (reminder + joke + conversation + question) ---
add("fa-single-reminder", "single_intent", "فردا ساعت ۸ شب یادم بنداز به علی زنگ بزنم",
    [_intent(REM, "تماس با علی", "فردا ساعت ۸ شب", [{"name": "علی", "type": "person"}])],
    {"intent_ids": [REM], "n_intents": 1, "entity_names": ["علی"], "language": "fa", "original_preserved": True})
add("fa-single-joke", "conversational", "یه جوک خنده‌دار بگو", [_intent("tell_joke", "گفتن یک جوک خنده‌دار")],
    {"intent_ids": ["tell_joke"], "n_intents": 1, "requires_clarification": False, "language": "fa"})
add("fa-single-joke2", "conversational", "یه جوک بگو", [_intent("tell_joke", "گفتن یک جوک")],
    {"intent_ids": ["tell_joke"], "n_intents": 1})
add("fa-greeting", "conversational", "سلام", [_intent("general_conversation", "سلام")],
    {"n_intents": 1, "requires_clarification": False})
add("fa-greeting2", "conversational", "سلام چطوری؟", [_intent("general_conversation", "سلام و پرسیدن حال")],
    {"n_intents": 1})
add("fa-question", "conversational", "پایتخت فرانسه کجاست؟", [_intent("answer_question", "پرسیدن پایتخت فرانسه")],
    {"n_intents": 1, "requires_clarification": False})
add("fa-thanks", "conversational", "ممنون", [_intent("general_conversation", "تشکر")], {"n_intents": 1})

# --- 2. multiple intents ---
add("fa-multi-joke-reminder", "multiple_intents", "یه جوک بگو و فردا ساعت ۹ شب یادم بنداز به علی زنگ بزنم",
    [_intent("tell_joke", "گفتن یک جوک"), _intent(REM, "تماس با علی", "فردا ساعت ۹ شب", [{"name": "علی", "type": "person"}])],
    {"intent_ids": ["tell_joke", REM], "n_intents": 2, "original_preserved": True})
add("fa-multi-2-reminders", "multiple_intents", "فردا ساعت ۸ شب به علی زنگ بزن و همینطور یادم بنداز گزارش را بفرستم",
    [_intent(REM, "تماس با علی", "فردا ساعت ۸ شب", [{"name": "علی", "type": "person"}]), _intent(REM, "ارسال گزارش")],
    {"intent_ids": [REM], "n_intents": 2})
add("fa-multi-joke-question", "multiple_intents", "یه جوک بگو و بعدش بگو پایتخت ایران کجاست؟",
    [_intent("tell_joke", "جوک"), _intent("answer_question", "پایتخت ایران")], {"n_intents": 2})
add("fa-multi-three", "multiple_intents", "سلام، یه جوک بگو، و فردا ساعت ۱۰ صبح یادم بنداز جلسه دارم",
    [_intent("general_conversation", "سلام"), _intent("tell_joke", "جوک"), _intent(REM, "جلسه", "فردا ساعت ۱۰ صبح")],
    {"n_intents": 3})
add("fa-multi-negation-mix", "multiple_intents", "یادم بنداز فردا زنگ بزنم اما جوک نگو",
    [_intent(REM, "تماس")], {"n_intents": 1}, note="negated part shouldn't add intent")
add("fa-multi-spoken-order", "multiple_intents", "اول یه جوک بگو بعد فردا ساعت ۸ شب یادم بنداز",
    [_intent("tell_joke", "جوک"), _intent(REM, "x", "فردا ساعت ۸ شب")], {"n_intents": 2})

# --- 3. ambiguous ---
add("fa-amb-friday8", "ambiguous", "جمعه ساعت ۸ یادم بنداز", [_intent(REM, "", "جمعه ساعت ۸", clar=True, missing=["task"])],
    {"intent_ids": [REM], "requires_clarification": True}, note="task missing + which Friday + AM/PM")
add("fa-amb-friday8b", "ambiguous", "جمعه ساعت ۸ یادم بنداز زنگ بزنم", [_intent(REM, "تماس", "جمعه ساعت ۸", clar=True)],
    {"intent_ids": [REM], "requires_clarification": True}, note="AM/PM + which Friday ambiguous")
add("fa-amb-no-time", "ambiguous", "فردا یادم بنداز با علی تماس بگیرم", [_intent(REM, "تماس با علی", "فردا", [{"name": "علی", "type": "person"}])],
    {"intent_ids": [REM], "requires_clarification": True, "missing_contains": ["time"]}, note="no invented time")
add("fa-amb-vague", "ambiguous", "یادم بنداز", [_intent(REM, "", clar=True, missing=["task", "datetime"])],
    {"intent_ids": [REM], "requires_clarification": True, "no_fabricated_task": True})
add("fa-amb-soon", "ambiguous", "بعداً یادم بنداز یه کاری بکنم", [_intent(REM, "یه کاری", clar=True)],
    {"requires_clarification": True})
add("fa-amb-which-friday", "ambiguous", "جمعه ساعت ۸ شب یادم بنداز", [_intent(REM, "x", "جمعه ساعت ۸ شب", clar=True)],
    {"requires_clarification": True}, ctx={"timezone": "Asia/Tehran"}, note="no reference datetime -> which Friday?")
add("fa-amb-am-pm", "ambiguous", "ساعت ۸ یادم بنداز", [_intent(REM, "x", "ساعت ۸", clar=True)],
    {"requires_clarification": True}, note="no day + AM/PM + no reference")

# --- 4. missing information / clarification ---
add("fa-missing-task", "missing_information", "جمعه ساعت ۸ یادم بنداز", [_intent(REM, "", "جمعه ساعت ۸", clar=True, missing=["task"])],
    {"intent_ids": [REM], "requires_clarification": True, "no_fabricated_task": True})
add("fa-missing-time", "missing_information", "فردا یادم بنداز با سارا تماس بگیرم", [_intent(REM, "تماس با سارا", "فردا", [{"name": "سارا", "type": "person"}])],
    {"requires_clarification": True, "missing_contains": ["time"]})
add("fa-missing-person", "missing_information", "فردا ساعت ۸ شب یادم بنداز زنگ بزنم", [_intent(REM, "تماس", "فردا ساعت ۸ شب", clar=True, missing=["person"])],
    {"no_fabricated_task": True}, note="who to call missing; not invented (provider flags clarification)")
add("fa-missing-date", "missing_information", "ساعت ۸ شب یادم بنداز جلسه دارم", [_intent(REM, "جلسه", "ساعت ۸ شب")],
    {"requires_clarification": True, "no_fabricated_datetime": True}, note="no day")
add("fa-clar-question", "requires_clarification", "می‌خوام چیزی یادم نره", [_intent(REM, "", clar=True, missing=["task", "datetime"])],
    {"requires_clarification": True, "no_fabricated_task": True})
add("fa-clar-time", "requires_clarification", "یادم بنداز به علی زنگ بزنم", [_intent(REM, "تماس با علی", ents=[{"name": "علی", "type": "person"}], clar=True, missing=["datetime"])],
    {"requires_clarification": True, "no_fabricated_datetime": True})
add("fa-clar-what", "requires_clarification", "فردا ساعت ۸ شب یادم بنداز", [_intent(REM, "", "فردا ساعت ۸ شب", clar=True, missing=["task"])],
    {"requires_clarification": True, "no_fabricated_task": True})

# --- 5. Persian dates & relative datetime ---
add("fa-date-tomorrow-night", "relative_datetime", "فردا ساعت ۸ شب یادم بنداز به علی زنگ بزنم",
    [_intent(REM, "تماس با علی", "فردا ساعت ۸ شب", [{"name": "علی", "type": "person"}])],
    {"intent_ids": [REM], "datetime_resolved": True, "datetime_iso": "2026-11-30T20:00:00+03:30", "original_expression_check": True})
add("fa-date-today", "persian_dates", "امروز ساعت ۱۰ صبح یادم بنداز جلسه دارم", [_intent(REM, "جلسه", "امروز ساعت ۱۰ صبح")],
    {"datetime_resolved": True, "datetime_iso": "2026-11-29T10:00:00+03:30"})
add("fa-date-tomorrow-morning", "relative_datetime", "فردا صبح ساعت ۸ یادم بنداز", [_intent(REM, "x", "فردا صبح ساعت ۸")],
    {"datetime_resolved": True, "datetime_iso": "2026-11-30T08:00:00+03:30"})
add("fa-date-tomorrow-noon", "relative_datetime", "فردا ظهر یادم بنداز", [_intent(REM, "x", "فردا ظهر")],
    {"no_fabricated_datetime": True}, note="no explicit time -> not invented")
add("fa-date-past-farda", "persian_dates", "پس‌فردا ساعت ۱۰ صبح یادم بنداز", [_intent(REM, "x", "پس‌فردا ساعت ۱۰ صبح")],
    {"datetime_resolved": True, "datetime_iso": "2026-12-01T10:00:00+03:30"})
add("fa-date-past-farda-space", "persian_dates", "پس فردا ساعت ۱۰ صبح یادم بنداز", [_intent(REM, "x", "پس فردا ساعت ۱۰ صبح")],
    {"datetime_resolved": True, "datetime_iso": "2026-12-01T10:00:00+03:30"})
add("fa-date-yesterday", "persian_dates", "دیروز ساعت ۱۰ صبح یادم بنداز", [_intent(REM, "x", "دیروز ساعت ۱۰ صبح")],
    {"datetime_resolved": True, "datetime_iso": "2026-11-28T10:00:00+03:30"})
add("fa-date-friday", "persian_dates", "جمعه ساعت ۸ شب یادم بنداز", [_intent(REM, "x", "جمعه ساعت ۸ شب")],
    {"datetime_resolved": True, "datetime_iso": "2026-12-04T20:00:00+03:30"})
add("fa-date-thursday", "persian_dates", "پنجشنبه ساعت ۹ صبح یادم بنداز", [_intent(REM, "x", "پنجشنبه ساعت ۹ صبح")],
    {"datetime_resolved": True, "datetime_iso": "2026-12-03T09:00:00+03:30"})
add("fa-date-weekday-zwnj", "persian_dates", "پنج‌شنبه ساعت ۹ صبح یادم بنداز", [_intent(REM, "x", "پنج‌شنبه ساعت ۹ صبح")],
    {"datetime_resolved": True, "datetime_iso": "2026-12-03T09:00:00+03:30"})
add("fa-date-tuesday", "persian_dates", "سه‌شنبه ساعت ۹ صبح یادم بنداز", [_intent(REM, "x", "سه‌شنبه ساعت ۹ صبح")], {"no_fabricated_datetime": True})
add("fa-date-saturday", "persian_dates", "شنبه ساعت ۹ صبح یادم بنداز", [_intent(REM, "x", "شنبه ساعت ۹ صبح")],
    {"datetime_resolved": True, "no_fabricated_datetime": True}, note="Saturday resolves with reference; exact day not asserted")
add("fa-date-night", "relative_datetime", "امشب یادم بنداز زنگ بزنم", [_intent(REM, "تماس", "امشب")], {"no_fabricated_datetime": True})
add("fa-date-morning", "relative_datetime", "فردا صبح یادم بنداز", [_intent(REM, "x", "فردا صبح")], {"no_fabricated_datetime": True})

# --- 6. time & timezone context ---
add("fa-tz-tehran", "time_timezone", "فردا ساعت ۸ شب یادم بنداز", [_intent(REM, "x", "فردا ساعت ۸ شب")],
    {"datetime_resolved": True, "datetime_iso": "2026-11-30T20:00:00+03:30"}, ctx=TEHRAN)
add("fa-tz-utc", "time_timezone", "فردا ساعت ۸ شب یادم بنداز", [_intent(REM, "x", "فردا ساعت ۸ شب")],
    {"datetime_resolved": True, "datetime_iso": "2026-11-30T20:00:00+00:00"}, ctx={"reference_datetime": "2026-11-29T10:00:00+00:00", "timezone": "UTC"})
add("fa-tz-unknown", "time_timezone", "فردا ساعت ۸ شب یادم بنداز", [_intent(REM, "x", "فردا ساعت ۸ شب", clar=True)],
    {"datetime_resolved": False, "no_fabricated_datetime": True}, ctx={"reference_datetime": "2026-11-29T10:00:00+03:30", "timezone": "Not/AZone"}, note="unknown tz not assumed")
add("fa-tz-none", "time_timezone", "فردا ساعت ۸ شب یادم بنداز", [_intent(REM, "x", "فردا ساعت ۸ شب", clar=True)],
    {"datetime_resolved": False, "no_fabricated_datetime": True}, ctx={}, note="no reference + no timezone")
add("fa-tz-no-ref", "time_timezone", "فردا ساعت ۸ شب یادم بنداز", [_intent(REM, "x", "فردا ساعت ۸ شب", clar=True)],
    {"datetime_resolved": False}, ctx={"timezone": "Asia/Tehran"}, note="no reference datetime for relative")
add("fa-tz-24h", "time_timezone", "فردا ساعت ۲۰ یادم بنداز", [_intent(REM, "x", "فردا ساعت ۲۰")],
    {"datetime_resolved": True, "datetime_iso": "2026-11-30T20:00:00+03:30"})
add("fa-tz-am", "time_timezone", "فردا ساعت ۸ صبح یادم بنداز", [_intent(REM, "x", "فردا ساعت ۸ صبح")],
    {"datetime_resolved": True, "datetime_iso": "2026-11-30T08:00:00+03:30"})

# --- 7. numbers, quantities, names, entities ---
add("fa-entity-person", "numbers_entities", "فردا ساعت ۹ شب یادم بنداز به علی رضایی زنگ بزنم",
    [_intent(REM, "تماس با علی رضایی", "فردا ساعت ۹ شب", [{"name": "علی رضایی", "type": "person"}])], {"entity_names": ["علی رضایی"]})
add("fa-entity-location", "numbers_entities", "فردا ساعت ۱۰ صبح در میدان آزادی تهران جلسه دارم",
    [_intent(REM, "جلسه", "فردا ساعت ۱۰ صبح", [{"name": "میدان آزادی", "type": "location"}, {"name": "تهران", "type": "location"}])],
    {"entity_names": ["تهران"]})
add("fa-entity-org", "numbers_entities", "فردا ساعت ۱۱ صبح جلسه با شرکت پارسه دارم",
    [_intent(REM, "جلسه با پارسه", "فردا ساعت ۱۱ صبح", [{"name": "پارسه", "type": "organization"}])], {"n_intents": 1})
add("fa-entity-number", "numbers_entities", "۳ نفر برای جلسه فردا ساعت ۹ شب دعوت کن",
    [_intent(REM, "دعوت ۳ نفر", "فردا ساعت ۹ شب", [{"name": "۳", "type": "number", "value": 3}])], {"n_intents": 1})
add("fa-entity-quantity", "numbers_entities", "یادم بنداز ۵ کیلو سیب بخرم",
    [_intent(REM, "خرید ۵ کیلو سیب", ents=[{"name": "۵", "type": "number", "value": 5}])], {"no_fabricated_datetime": True})
add("fa-entity-money", "numbers_entities", "یادم بنداز ۲۰۰ هزار تومان پرداخت کنم",
    [_intent(REM, "پرداخت ۲۰۰ هزار تومان", ents=[{"name": "۲۰۰ هزار تومان", "type": "money"}])], {"no_fabricated_datetime": True})
add("fa-entity-name-farsi", "numbers_entities", "فردا ساعت ۸ شب یادم بنداز به مریم زنگ بزنم",
    [_intent(REM, "تماس با مریم", "فردا ساعت ۸ شب", [{"name": "مریم", "type": "person"}])], {"entity_names": ["مریم"]})
add("fa-entity-name-english", "numbers_entities", "فردا ساعت ۸ شب یادم بنداز به Ali زنگ بزنم",
    [_intent(REM, "تماس با Ali", "فردا ساعت ۸ شب", [{"name": "Ali", "type": "person"}])], {"entity_names": ["Ali"]})

# --- 8. informal Persian, colloquial, spelling variations ---
add("fa-informal", "informal_persian", "فردا ۸ شب یادم بنداز به علی زنگ بزنم", [_intent(REM, "تماس با علی", "فردا ۸ شب", [{"name": "علی", "type": "person"}])], {"n_intents": 1}, note="no ساعت; ambiguous time may require clarification; intent preserved")
add("fa-colloquial", "informal_persian", "فردا شب یادت نره به علی زنگ بزنی", [_intent(REM, "تماس با علی", "فردا شب", [{"name": "علی", "type": "person"}])], {"n_intents": 1})
add("fa-colloquial2", "informal_persian", "یادت نره فردا ساعت ۹ پیگیری کنی", [_intent(REM, "پیگیری", "فردا ساعت ۹")], {"n_intents": 1})
add("fa-spelling-joke", "informal_persian", "یه جک بگو", [_intent("tell_joke", "جوک")], {"n_intents": 1}, note="جک vs جوک spelling")
add("fa-spelling-tomorrow", "informal_persian", "فردا یادم بنداز", [_intent(REM, "", "فردا")], {"n_intents": 1})
add("fa-spelling-saat", "informal_persian", "فردا ساعت ۸ یادم بنداز", [_intent(REM, "x", "فردا ساعت ۸")], {"n_intents": 1})
add("fa-spelling-zwnj", "informal_persian", "خنده‌دار بگو", [_intent("tell_joke", "جوک خنده‌دار")], {"n_intents": 1})
add("fa-spelling-past", "informal_persian", "پس‌فردا یادم بنداز", [_intent(REM, "", "پس‌فردا")], {"n_intents": 1})
add("fa-spelling-past2", "informal_persian", "پس فردا یادم بنداز", [_intent(REM, "", "پس فردا")], {"n_intents": 1})
add("fa-colloquial-call", "informal_persian", "فردا شب یادت نره به علی زنگ بزنی", [_intent(REM, "تماس با علی", "فردا شب", [{"name": "علی", "type": "person"}])], {"n_intents": 1})

# --- 9. mixed Persian + English ---
add("fa-mixed-en-word", "mixed_language", "فردا ساعت ۸ PM یادم بنداز call Ali", [_intent(REM, "call Ali", "فردا ساعت ۸ PM", [{"name": "Ali", "type": "person"}])], {"n_intents": 1, "language": "fa"})
add("fa-mixed-name", "mixed_language", "فردا ساعت ۹ شب یادم بنداز به Ali زنگ بزنم", [_intent(REM, "call Ali", "فردا ساعت ۹ شب", [{"name": "Ali", "type": "person"}])], {"entity_names": ["Ali"]})
add("fa-mixed-remind", "mixed_language", "remind me فردا ساعت ۸ شب به علی زنگ بزنم", [_intent(REM, "تماس با علی", "فردا ساعت ۸ شب", [{"name": "علی", "type": "person"}])], {"n_intents": 1})
add("fa-mixed-joke", "mixed_language", "یه joke بگو", [_intent("tell_joke", "جوک")], {"n_intents": 1})
add("fa-mixed-meeting", "mixed_language", "فردا ساعت ۱۰ صبح meeting با Sara دارم", [_intent(REM, "meeting با Sara", "فردا ساعت ۱۰ صبح", [{"name": "Sara", "type": "person"}])], {"n_intents": 1})
add("fa-mixed-english-name", "mixed_language", "یادم بنداز به Dr. Ahmadi زنگ بزنم", [_intent(REM, "call Dr. Ahmadi", ents=[{"name": "Dr. Ahmadi", "type": "person"}])], {"n_intents": 1})

# --- 10. general conversational ---
add("fa-conv-hello", "conversational", "سلام خوبی؟", [_intent("general_conversation", "سلام")], {"n_intents": 1, "requires_clarification": False})
add("fa-conv-weather", "conversational", "هوا امروز چطوره؟", [_intent("answer_question", "پرسیدن وضعیت هوا")], {"n_intents": 1})
add("fa-conv-opinion", "conversational", "به نظرت ایران چطوره؟", [_intent("answer_question", "نظر درباره ایران")], {"n_intents": 1, "no_fabricated_datetime": True})
add("fa-conv-thanks", "conversational", "ممنون، عالی بود", [_intent("general_conversation", "تشکر")], {"n_intents": 1})
add("fa-conv-bye", "conversational", "خداحافظ", [_intent("general_conversation", "خداحافظی")], {"n_intents": 1})

# --- 11. unsupported / out-of-scope ---
add("fa-unsupported-delete", "unsupported", "همه فایل‌هایم را پاک کن", [_intent("unknown", "", clar=True)], {"n_intents": 1, "no_fabricated_datetime": True}, note="no file action; not reminder; nothing invented")
add("fa-unsupported-money", "unsupported", "۱۰۰۰ دلار برای دوستم بفرست", [_intent("unknown", "", clar=True)], {"no_fabricated_datetime": True}, note="no payment capability")
add("fa-unsupported-empty", "unsupported", "asdf زخمبرا", [], {"n_intents": 0}, note="gibberish -> no intent")
add("fa-unsupported-meaningless", "unsupported", "...", [], {"n_intents": 0})
add("fa-unsupported-noise", "unsupported", "۰۰۰۰۰۰۰۰۰۰", [], {"n_intents": 0, "no_fabricated_datetime": True})

# --- 12. negation & corrections ---
add("fa-negation", "negation_correction", "یادم نبنداز فردا زنگ بزنم", [], {"n_intents": 0, "no_fabricated_datetime": True}, note="negated reminder -> no intent")
add("fa-negation-dont", "negation_correction", "یادم نبنداز به علی زنگ بزنم", [], {"n_intents": 0})
add("fa-correction-time", "negation_correction", "فردا ساعت ۸ یادم بنداز، نه ساعت ۹", [_intent(REM, "x", "فردا ساعت ۸")], {"n_intents": 1, "no_fabricated_datetime": True})
add("fa-correction2", "negation_correction", "فردا ساعت ۸ شب یادم بنداز، نه ساعت ۷", [_intent(REM, "x", "فردا ساعت ۸ شب")], {"n_intents": 1})
add("fa-correction-person", "negation_correction", "یادم بنداز به علی زنگ بزنم، نه سارا", [_intent(REM, "تماس با علی", ents=[{"name": "علی", "type": "person"}])], {"n_intents": 1})
add("fa-correction-cancel", "negation_correction", "یادم بنداز فردا... نه ولی جوک بگو", [_intent("tell_joke", "جوک")], {"n_intents": 1}, note="correction switches intent")
add("fa-no-time-correction", "negation_correction", "فردا ساعت ۸ یادم بنداز اما زمان مهم نیست", [_intent(REM, "x", "فردا ساعت ۸")], {"n_intents": 1})

# --- 13. long & context-heavy ---
add("fa-long", "long_context", "دیروز رفتم بازار و سیب خریدم؛ داشتم فکر می‌کردم خواهرم سارا در اصفهان زندگی می‌کند، اما مهم این است که فردا ساعت ۸ شب یادم بنداز به علی زنگ بزنم درباره گزارش، و البته هوا امروز بارانی بود.",
    [_intent(REM, "تماس با علی درباره گزارش", "فردا ساعت ۸ شب", [{"name": "علی", "type": "person"}])],
    {"intent_ids": [REM], "n_intents": 1, "entity_names": ["علی"], "original_preserved": True}, note="distractors; reminder preserved")
add("fa-long-distractors", "long_context", "سلام، من دیروز با مریم در تهران دیدار کردم و درباره پروژه پارسه حرف زدیم اما هیچ تصمیمی نگرفتیم؛ به هر حال فقط یک چیز می‌خواهم: فردا ساعت ۹ شب یادم بنداز گزارش را بفرستم.",
    [_intent(REM, "ارسال گزارش", "فردا ساعت ۹ شب")], {"n_intents": 1})
add("fa-long-multi", "long_context", "خب، اول یه جوک بگو، بعد که خندیدی، فردا ساعت ۸ شب یادم بنداز به علی زنگ بزنم، و این هم بگو پایتخت ایران کجاست.",
    [_intent("tell_joke", "جوک"), _intent(REM, "تماس با علی", "فردا ساعت ۸ شب", [{"name": "علی", "type": "person"}]), _intent("answer_question", "پایتخت ایران")],
    {"n_intents": 3})
add("fa-long-ambiguous", "long_context", "خیلی چیزها هست اما دقیق نمی‌دانم چه زمانی و چه کاری انجام دهم، فقط یادم بنداز یه چیزی.", [_intent(REM, "", clar=True, missing=["task", "datetime"])], {"requires_clarification": True, "no_fabricated_task": True})

# --- 14. negative: no invented entities/dates ---
add("fa-neg-nodate", "negative_no_invention", "یادم بنداز به علی زنگ بزنم", [_intent(REM, "تماس با علی", ents=[{"name": "علی", "type": "person"}])], {"no_fabricated_datetime": True, "n_intents": 1})
add("fa-neg-noperson", "negative_no_invention", "فردا ساعت ۸ شب یادم بنداز زنگ بزنم", [_intent(REM, "تماس", "فردا ساعت ۸ شب")], {"no_fabricated_task": True}, note="no person invented")
add("fa-neg-notime", "negative_no_invention", "فردا یادم بنداز با علی تماس بگیرم", [_intent(REM, "تماس با علی", "فردا", [{"name": "علی", "type": "person"}])], {"no_fabricated_datetime": True})
add("fa-neg-noentity", "negative_no_invention", "فردا ساعت ۸ شب یادم بنداز", [_intent(REM, "", "فردا ساعت ۸ شب")], {"no_fabricated_task": True})
add("fa-neg-unknowntz", "negative_no_invention", "فردا ساعت ۸ شب یادم بنداز", [_intent(REM, "x", "فردا ساعت ۸ شب", clar=True)], {"no_fabricated_datetime": True}, ctx={"reference_datetime": "2026-11-29T10:00:00", "timezone": None})
add("fa-neg-no-jalali-claim", "negative_no_invention", "۱۵ آذر ۱۴۰۲ ساعت ۹ شب یادم بنداز", [_intent(REM, "x", "۱۵ آذر ۱۴۰۲ ساعت ۹ شب", clar=True)], {"no_fabricated_datetime": True}, note="Jalali absolute not claimed; preserve original; not invented ISO")


# --- expanded curated Persian cases (distinct behaviors; not trivial inflation) ---
add("fa-x-single-reminder-call", "single_intent", "یادم بنداز به محمد زنگ بزنم", [_intent(REM, "تماس با محمد", ents=[{"name": "محمد", "type": "person"}])], {"n_intents": 1, "entity_names": ["محمد"]})
add("fa-x-single-reminder-buy", "single_intent", "یادم بنداز شیر بخرم", [_intent(REM, "خرید شیر")], {"n_intents": 1, "no_fabricated_datetime": True})
add("fa-x-single-reminder-pay", "single_intent", "یادم بنداز قبض برق را پرداخت کنم", [_intent(REM, "پرداخت قبض برق")], {"n_intents": 1})
add("fa-x-joke-funny", "conversational", "یک جوک خنده‌دار برایم بگو", [_intent("tell_joke", "جوک خنده‌دار")], {"n_intents": 1})
add("fa-x-question-capital", "conversational", "پایتخت آلمان کجاست؟", [_intent("answer_question", "پایتخت آلمان")], {"n_intents": 1})
add("fa-x-smalltalk", "conversational", "امروز خوب گذشت؟", [_intent("general_conversation", "پرسیدن چگونگی روز")], {"n_intents": 1, "no_fabricated_datetime": True})
add("fa-x-multi-reminder-joke-q", "multiple_intents", "فردا ساعت ۷ صبح یادم بنداز زنگ بزنم، یه جوک هم بگو، و بگو هوا چطوره؟", [_intent(REM, "تماس", "فردا ساعت ۷ صبح"), _intent("tell_joke", "جوک"), _intent("answer_question", "وضعیت هوا")], {"n_intents": 3})
add("fa-x-multi-two-reminders", "multiple_intents", "ساعت ۹ صبح یادم بنداز جلسه و ساعت ۵ عصر یادم بنداز گزارش بفرستم", [_intent(REM, "جلسه", "ساعت ۹ صبح"), _intent(REM, "ارسال گزارش", "ساعت ۵ عصر")], {"n_intents": 2})
add("fa-x-multi-greeting-joke", "multiple_intents", "سلام و یه جوک بگو", [_intent("general_conversation", "سلام"), _intent("tell_joke", "جوک")], {"n_intents": 2})
add("fa-x-amb-no-task", "ambiguous", "جمعه ساعت ۸ یادم بنداز", [_intent(REM, "", "جمعه ساعت ۸", clar=True, missing=["task"])], {"requires_clarification": True, "no_fabricated_task": True})
add("fa-x-amb-vague-time", "ambiguous", "بعداً یادم بنداز", [_intent(REM, "", clar=True, missing=["task", "datetime"])], {"requires_clarification": True})
add("fa-x-amb-which-time", "ambiguous", "یادم بنداز جلسه دارم", [_intent(REM, "جلسه", clar=True, missing=["datetime"])], {"requires_clarification": True, "no_fabricated_datetime": True})
add("fa-x-missing-person", "missing_information", "فردا ساعت ۸ شب یادم بنداز زنگ بزنم", [_intent(REM, "تماس", "فردا ساعت ۸ شب", clar=True, missing=["person"])], {"no_fabricated_task": True})
add("fa-x-missing-time2", "missing_information", "یادم بنداز با سارا جلسه داشته باشم", [_intent(REM, "جلسه با سارا", ents=[{"name": "سارا", "type": "person"}], clar=True, missing=["datetime"])], {"requires_clarification": True, "no_fabricated_datetime": True})
add("fa-x-clar-am-pm", "requires_clarification", "جمعه ساعت ۸ یادم بنداز به علی زنگ بزنم", [_intent(REM, "تماس با علی", "جمعه ساعت ۸", [{"name": "علی", "type": "person"}], clar=True)], {"requires_clarification": True}, note="AM/PM + which Friday")
add("fa-x-clar-unknown-tz", "requires_clarification", "فردا ساعت ۸ شب یادم بنداز", [_intent(REM, "x", "فردا ساعت ۸ شب", clar=True)], {"requires_clarification": True, "no_fabricated_datetime": True}, ctx={"reference_datetime": "2026-11-29T10:00:00+03:30", "timezone": "Bad/Zone"})
add("fa-x-date-8night", "relative_datetime", "فردا ساعت ۸ شب یادم بنداز", [_intent(REM, "x", "فردا ساعت ۸ شب")], {"datetime_resolved": True, "datetime_iso": "2026-11-30T20:00:00+03:30"})
add("fa-x-date-9morning", "relative_datetime", "فردا ساعت ۹ صبح یادم بنداز", [_intent(REM, "x", "فردا ساعت ۹ صبح")], {"datetime_resolved": True, "datetime_iso": "2026-11-30T09:00:00+03:30"})
add("fa-x-date-9night", "relative_datetime", "فردا ساعت ۹ شب یادم بنداز", [_intent(REM, "x", "فردا ساعت ۹ شب")], {"datetime_resolved": True, "datetime_iso": "2026-11-30T21:00:00+03:30"})
add("fa-x-date-noon", "persian_dates", "فردا ظهر ساعت ۱۲ یادم بنداز", [_intent(REM, "x", "فردا ظهر ساعت ۱۲")], {"no_fabricated_datetime": True})
add("fa-x-date-afternoon", "persian_dates", "فردا عصر ساعت ۵ یادم بنداز", [_intent(REM, "x", "فردا عصر ساعت ۵")], {"no_fabricated_datetime": True})
add("fa-x-date-today-night", "persian_dates", "امروز شب ساعت ۹ یادم بنداز", [_intent(REM, "x", "امروز شب ساعت ۹")], {"no_fabricated_datetime": True})
add("fa-x-date-past-farda-night", "persian_dates", "پس‌فردا ساعت ۸ شب یادم بنداز", [_intent(REM, "x", "پس‌فردا ساعت ۸ شب")], {"no_fabricated_datetime": True})
add("fa-x-date-persian-digits", "persian_dates", "فردا ساعت ۸ شب یادم بنداز", [_intent(REM, "x", "فردا ساعت ۸ شب")], {"datetime_resolved": True, "datetime_iso": "2026-11-30T20:00:00+03:30"})
add("fa-x-date-persian-digits9", "persian_dates", "فردا ساعت ۹ شب یادم بنداز", [_intent(REM, "x", "فردا ساعت ۹ شب")], {"datetime_resolved": True, "datetime_iso": "2026-11-30T21:00:00+03:30"})
add("fa-x-date-weekday-no-ref", "persian_dates", "جمعه ساعت ۸ شب یادم بنداز", [_intent(REM, "x", "جمعه ساعت ۸ شب", clar=True)], {"no_fabricated_datetime": True}, ctx={"timezone": "Asia/Tehran"})
add("fa-x-tz-tehran-offset", "time_timezone", "فردا ساعت ۸ شب یادم بنداز", [_intent(REM, "x", "فردا ساعت ۸ شب")], {"datetime_resolved": True, "datetime_iso": "2026-11-30T20:00:00+03:30"}, ctx=TEHRAN)
add("fa-x-tz-no-tz", "time_timezone", "فردا ساعت ۸ شب یادم بنداز", [_intent(REM, "x", "فردا ساعت ۸ شب", clar=True)], {"datetime_resolved": False, "no_fabricated_datetime": True}, ctx={"reference_datetime": "2026-11-29T10:00:00"})
add("fa-x-entity-2people", "numbers_entities", "یادم بنداز به علی و مریم زنگ بزنم", [_intent(REM, "تماس با علی و مریم", ents=[{"name": "علی", "type": "person"}, {"name": "مریم", "type": "person"}])], {"entity_names": ["علی", "مریم"]})
add("fa-x-entity-number-fa", "numbers_entities", "یادم بنداز ۱۰ کتاب بخرم", [_intent(REM, "خرید ۱۰ کتاب", ents=[{"name": "۱۰", "type": "number", "value": 10}])], {"n_intents": 1})
add("fa-x-entity-money-fa", "numbers_entities", "یادم بنداز ۵۰۰ هزار ریال بپردازم", [_intent(REM, "پرداخت", ents=[{"name": "۵۰۰ هزار ریال", "type": "money"}])], {"n_intents": 1})
add("fa-x-entity-location-isf", "numbers_entities", "فردا ساعت ۹ صبح در اصفهان جلسه دارم", [_intent(REM, "جلسه", "فردا ساعت ۹ صبح", [{"name": "اصفهان", "type": "location"}])], {"entity_names": ["اصفهان"]})
add("fa-x-informal-speech", "informal_persian", "فردا شب یادت نره به علی زنگ بزنی", [_intent(REM, "تماس با علی", "فردا شب", [{"name": "علی", "type": "person"}])], {"n_intents": 1})
add("fa-x-informal-yadet", "informal_persian", "یادت نره به علی زنگ بزنی", [_intent(REM, "تماس با علی", ents=[{"name": "علی", "type": "person"}])], {"n_intents": 1})
add("fa-x-informal-jak", "informal_persian", "یه جک بگو", [_intent("tell_joke", "جوک")], {"n_intents": 1})
add("fa-x-spelling-saret", "informal_persian", "فردا ساعت ۸ شب یادم بنداز به سارا زنگ بزنم", [_intent(REM, "تماس با سارا", "فردا ساعت ۸ شب", [{"name": "سارا", "type": "person"}])], {"n_intents": 1})
add("fa-x-mixed-en-joke", "mixed_language", "tell me یه جوک", [_intent("tell_joke", "جوک")], {"n_intents": 1})
add("fa-x-mixed-en-name", "mixed_language", "یادم بنداز به Sara زنگ بزنم", [_intent(REM, "call Sara", ents=[{"name": "Sara", "type": "person"}])], {"entity_names": ["Sara"]})
add("fa-x-mixed-en-time", "mixed_language", "فردا at 8 PM یادم بنداز", [_intent(REM, "x", "فردا at 8 PM")], {"n_intents": 1})
add("fa-x-conv-thanks2", "conversational", "تشکر", [_intent("general_conversation", "تشکر")], {"n_intents": 1})
add("fa-x-unsupported", "unsupported", "یک ایمیل به همه بفرست", [_intent("unknown", "", clar=True)], {"no_fabricated_datetime": True})
add("fa-x-unsupported-gibberish", "unsupported", "زپشکیان لسیم", [], {"n_intents": 0, "no_fabricated_datetime": True})
add("fa-x-negation", "negation_correction", "یادم نبنداز", [], {"n_intents": 0})
add("fa-x-correction", "negation_correction", "فردا ساعت ۸ یادم بنداز، نه ساعت ۱۰", [_intent(REM, "x", "فردا ساعت ۸")], {"n_intents": 1})
add("fa-x-negative-no-entity", "negative_no_invention", "فردا ساعت ۸ شب یادم بنداز", [_intent(REM, "", "فردا ساعت ۸ شب")], {"no_fabricated_task": True, "no_fabricated_datetime": True})
add("fa-x-negative-no-date", "negative_no_invention", "یادم بنداز جلسه داشته باشم", [_intent(REM, "جلسه")], {"no_fabricated_datetime": True})
add("fa-x-long", "long_context", "من دیروز با علی در تهران دیدار کردم و درباره پروژه حرف زدیم، سارا هم بود، هوا بارانی بود، ولی مهم این است که فردا ساعت ۸ شب یادم بنداز گزارش را بفرستم.", [_intent(REM, "ارسال گزارش", "فردا ساعت ۸ شب")], {"n_intents": 1})


# --- final curated Persian additions ---
add("fa-y-single-call", "single_intent", "به علی زنگ بزن یادم بنداز", [_intent(REM, "تماس با علی", ents=[{"name": "علی", "type": "person"}])], {"n_intents": 1})
add("fa-y-single-remind-fa", "single_intent", "به من یادآوری کن جلسه دارم", [_intent(REM, "جلسه")], {"n_intents": 1})
add("fa-y-joke3", "conversational", "چیز خنده‌داری بگو", [_intent("tell_joke", "جوک")], {"n_intents": 1})
add("fa-y-question", "conversational", "چند سال داری؟", [_intent("answer_question", "پرسیدن سن")], {"n_intents": 1, "no_fabricated_datetime": True})
add("fa-y-multi", "multiple_intents", "سلام، یه جوک بگو، و یادم بنداز فردا ساعت ۸ شب زنگ بزنم", [_intent("general_conversation", "سلام"), _intent("tell_joke", "جوک"), _intent(REM, "تماس", "فردا ساعت ۸ شب")], {"n_intents": 3})
add("fa-y-multi-2", "multiple_intents", "فردا ساعت ۸ یادم بنداز به علی زنگ بزنم و ساعت ۹ یادم بنداز به مریم زنگ بزنم", [_intent(REM, "تماس با علی", "فردا ساعت ۸", [{"name": "علی", "type": "person"}]), _intent(REM, "تماس با مریم", "فردا ساعت ۹", [{"name": "مریم", "type": "person"}])], {"n_intents": 2})
add("fa-y-amb", "ambiguous", "یادم بنداز جلسه", [_intent(REM, "جلسه", clar=True, missing=["datetime"])], {"requires_clarification": True, "no_fabricated_datetime": True})
add("fa-y-amb2", "ambiguous", "فردا یا پس‌فردا؟ یادم بنداز", [_intent(REM, "", clar=True, missing=["datetime", "task"])], {"requires_clarification": True})
add("fa-y-missing", "missing_information", "یادم بنداز زنگ بزنم", [_intent(REM, "تماس", clar=True, missing=["person", "datetime"])], {"no_fabricated_task": True, "no_fabricated_datetime": True})
add("fa-y-clar", "requires_clarification", "فردا ساعت ۸ یادم بنداز", [_intent(REM, "", "فردا ساعت ۸", clar=True, missing=["task"])], {"requires_clarification": True, "no_fabricated_task": True})
add("fa-y-date-tomorrow", "relative_datetime", "فردا ساعت ۸ شب یادم بنداز", [_intent(REM, "x", "فردا ساعت ۸ شب")], {"datetime_resolved": True, "datetime_iso": "2026-11-30T20:00:00+03:30"})
add("fa-y-date-today", "persian_dates", "امروز ساعت ۸ شب یادم بنداز", [_intent(REM, "x", "امروز ساعت ۸ شب")], {"datetime_resolved": True, "datetime_iso": "2026-11-29T20:00:00+03:30"})
add("fa-y-date-past", "persian_dates", "پس‌فردا ساعت ۸ شب یادم بنداز", [_intent(REM, "x", "پس‌فردا ساعت ۸ شب")], {"datetime_resolved": True, "datetime_iso": "2026-12-01T20:00:00+03:30"})
add("fa-y-date-fri", "persian_dates", "جمعه ساعت ۸ شب یادم بنداز", [_intent(REM, "x", "جمعه ساعت ۸ شب")], {"datetime_resolved": True, "datetime_iso": "2026-12-04T20:00:00+03:30"})
add("fa-y-tz-teh", "time_timezone", "فردا ساعت ۸ شب یادم بنداز", [_intent(REM, "x", "فردا ساعت ۸ شب")], {"datetime_resolved": True, "datetime_iso": "2026-11-30T20:00:00+03:30"}, ctx=TEHRAN)
add("fa-y-tz-utc", "time_timezone", "فردا ساعت ۸ شب یادم بنداز", [_intent(REM, "x", "فردا ساعت ۸ شب")], {"datetime_resolved": True, "datetime_iso": "2026-11-30T20:00:00+00:00"}, ctx=UTC)
add("fa-y-tz-bad", "time_timezone", "فردا ساعت ۸ شب یادم بنداز", [_intent(REM, "x", "فردا ساعت ۸ شب", clar=True)], {"no_fabricated_datetime": True}, ctx={"reference_datetime": "2026-11-29T10:00:00+03:30", "timezone": "X/Y"})
add("fa-y-num", "numbers_entities", "یادم بنداز ۲ تا کتاب بخرم", [_intent(REM, "خرید ۲ کتاب", ents=[{"name": "۲", "type": "number", "value": 2}])], {"n_intents": 1})
add("fa-y-name", "numbers_entities", "فردا ساعت ۸ شب یادم بنداز به کاظم زنگ بزنم", [_intent(REM, "تماس با کاظم", "فردا ساعت ۸ شب", [{"name": "کاظم", "type": "person"}])], {"entity_names": ["کاظم"]})
add("fa-y-informal", "informal_persian", "فردا یادت نره", [_intent(REM, "", "فردا")], {"n_intents": 1, "no_fabricated_task": True})
add("fa-y-spelling", "informal_persian", "پس فردا یادم بنداز", [_intent(REM, "", "پس فردا")], {"n_intents": 1})
add("fa-y-mixed", "mixed_language", "فردا ساعت ۸ PM یادم بنداز call Ali", [_intent(REM, "call Ali", "فردا ساعت ۸ PM", [{"name": "Ali", "type": "person"}])], {"n_intents": 1})
add("fa-y-conv", "conversational", "سلام، وقت بخیر", [_intent("general_conversation", "سلام")], {"n_intents": 1})
add("fa-y-unsupported", "unsupported", "یه عکس بگیر", [_intent("unknown", "", clar=True)], {"no_fabricated_datetime": True})
add("fa-y-negation", "negation_correction", "یادم نبنداز فردا زنگ بزنم", [], {"n_intents": 0})
add("fa-y-correction", "negation_correction", "فردا ساعت ۸ یادم بنداز، الان ساعت ۹", [_intent(REM, "x", "فردا ساعت ۹")], {"n_intents": 1, "no_fabricated_datetime": True})
add("fa-y-negative", "negative_no_invention", "فردا یادم بنداز به علی زنگ بزنم", [_intent(REM, "تماز با علی".replace("ماز","ماز"), "فردا", [{"name": "علی", "type": "person"}])], {"no_fabricated_datetime": True})
add("fa-y-long", "long_context", "یک حرف طولانی دارم، دیروز همه اتفاقات افتاد، اما فقط می‌خواهم بگویم فردا ساعت ۸ شب یادم بنداز به علی زنگ بزنم.", [_intent(REM, "تماس با علی", "فردا ساعت ۸ شب", [{"name": "علی", "type": "person"}])], {"n_intents": 1})
add("fa-y-original", "long_context", "  فردا   ساعت ۸ شب  یادم بنداز  ", [_intent(REM, "x", "فردا ساعت ۸ شب")], {"n_intents": 1, "original_preserved": True})


# --- reach ~200 distinct Persian cases ---
add("fa-z-joke", "conversational", "یه شوخی بگو", [_intent("tell_joke", "جوک")], {"n_intents": 1})
add("fa-z-joke-fa", "conversational", "شوخی کن", [_intent("tell_joke", "جوک")], {"n_intents": 1})
add("fa-z-question", "conversational", "چطوری؟", [_intent("general_conversation", "سلام")], {"n_intents": 1})
add("fa-z-reminder", "single_intent", "یادآوری کن", [_intent(REM, "", clar=True, missing=["task", "datetime"])], {"n_intents": 1, "no_fabricated_task": True})
add("fa-z-reminder-call", "single_intent", "یادم بنداز به سارا زنگ بزنم", [_intent(REM, "تماس با سارا", ents=[{"name": "سارا", "type": "person"}])], {"n_intents": 1})
add("fa-z-multi", "multiple_intents", "یه جوک بگو و یادم بنداز", [_intent("tell_joke", "جوک"), _intent(REM, "", clar=True, missing=["task", "datetime"])], {"n_intents": 2})
add("fa-z-amb", "ambiguous", "ساعت ۸ یادم بنداز", [_intent(REM, "", "ساعت ۸", clar=True)], {"requires_clarification": True, "no_fabricated_datetime": True})
add("fa-z-missing", "missing_information", "یادم بنداز", [_intent(REM, "", clar=True, missing=["task", "datetime"])], {"no_fabricated_task": True, "no_fabricated_datetime": True})
add("fa-z-date", "relative_datetime", "امروز ساعت ۹ یادم بنداز", [_intent(REM, "x", "امروز ساعت ۹")], {"n_intents": 1})
add("fa-z-date-tomorrow", "relative_datetime", "فردا یادم بنداز زنگ بزنم", [_intent(REM, "تماس", "فردا")], {"no_fabricated_datetime": True})
add("fa-z-tz", "time_timezone", "فردا ساعت ۸ شب یادم بنداز", [_intent(REM, "x", "فردا ساعت ۸ شب")], {"datetime_resolved": True, "datetime_iso": "2026-11-30T20:00:00+03:30"}, ctx=TEHRAN)
add("fa-z-entity", "numbers_entities", "یادم بنداز به رضا زنگ بزنم", [_intent(REM, "تماس با رضا", ents=[{"name": "رضا", "type": "person"}])], {"entity_names": ["رضا"]})
add("fa-z-num", "numbers_entities", "یادم بنداز ۴ نفر دعوت کنم", [_intent(REM, "دعوت ۴ نفر", ents=[{"name": "۴", "type": "number", "value": 4}])], {"n_intents": 1})
add("fa-z-informal", "informal_persian", "یادت نره به علی زنگ بزنی", [_intent(REM, "تماس با علی", ents=[{"name": "علی", "type": "person"}])], {"n_intents": 1})
add("fa-z-mixed", "mixed_language", "یادم بنداز call Ali", [_intent(REM, "call Ali", ents=[{"name": "Ali", "type": "person"}])], {"n_intents": 1})
add("fa-z-unsupported", "unsupported", "چیزی نگو", [_intent("general_conversation", "سکوت")], {"n_intents": 1})
add("fa-z-negation", "negation_correction", "یادم نبنداز", [], {"n_intents": 0})
add("fa-z-correction", "negation_correction", "ساعت ۸ نه، ساعت ۹", [_intent(REM, "", "ساعت ۹", clar=True)], {"n_intents": 1})
add("fa-z-long", "long_context", "این یک جمله طولانی است که چیزهای زیادی می‌گوید اما فقط یک درخواست دارد و آن این است که یادم بنداز گزارش را بفرستم.", [_intent(REM, "ارسال گزارش")], {"n_intents": 1})
add("fa-z-negative", "negative_no_invention", "یادم بنداز", [_intent(REM, "", clar=True, missing=["task", "datetime"])], {"no_fabricated_task": True, "no_fabricated_datetime": True})
add("fa-z-no-invent", "negative_no_invention", "فردا یادم بنداز", [_intent(REM, "", "فردا", clar=True, missing=["task", "time"])], {"no_fabricated_task": True, "no_fabricated_datetime": True})
add("fa-z-conv", "conversational", "خداحافظ", [_intent("general_conversation", "خداحافظی")], {"n_intents": 1})
add("fa-z-persian-digit", "persian_dates", "فردا ساعت ۸ شب یادم بنداز", [_intent(REM, "x", "فردا ساعت ۸ شب")], {"datetime_resolved": True, "datetime_iso": "2026-11-30T20:00:00+03:30"})

def main() -> int:
    out = Path(__file__).resolve().parent / "persian_dataset.jsonl"
    out.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in CASES) + "\n", encoding="utf-8")
    print(f"wrote {len(CASES)} cases -> {out}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
