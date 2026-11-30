"""Deterministic date/time normalization tests (no network). Persian + English."""

from __future__ import annotations

from llm_structured_engine.datetime_utils import is_valid_timezone, resolve_datetime

REF_UTC = "2026-11-29T10:00:00+00:00"            # a Sunday
REF_TEHRAN = "2026-11-29T10:00:00+03:30"         # Asia/Tehran offset


def test_persian_relative_tomorrow_at_night_tehran() -> None:
    # Example A: "فردا ساعت ۸ شب" -> tomorrow 20:00 Asia/Tehran
    d = resolve_datetime("فردا ساعت ۸ شب", REF_TEHRAN, "Asia/Tehran")
    assert d.is_resolved and d.resolved_iso8601 == "2026-11-30T20:00:00+03:30"
    assert d.original_expression == "فردا ساعت ۸ شب"
    assert d.timezone == "Asia/Tehran" and not d.ambiguous and d.missing == []


def test_english_relative_tomorrow_at_8pm() -> None:
    d = resolve_datetime("tomorrow at 8 PM", REF_UTC, "UTC")
    assert d.is_resolved and d.resolved_iso8601 == "2026-11-30T20:00:00+00:00"


def test_persian_digits() -> None:
    d = resolve_datetime("فردا ساعت ۹ شب", REF_TEHRAN, "Asia/Tehran")
    assert d.is_resolved and d.resolved_iso8601 == "2026-11-30T21:00:00+03:30"


def test_today_yesterday_day_after_tomorrow() -> None:
    assert resolve_datetime("امروز ساعت ۱۰ صبح", REF_UTC, "UTC").resolved_iso8601 == "2026-11-29T10:00:00+00:00"
    assert resolve_datetime("today at 10 AM", REF_UTC, "UTC").resolved_iso8601 == "2026-11-29T10:00:00+00:00"
    assert resolve_datetime("دیروز ساعت ۱۰ صبح", REF_UTC, "UTC").resolved_iso8601 == "2026-11-28T10:00:00+00:00"
    assert resolve_datetime("yesterday at 10 AM", REF_UTC, "UTC").resolved_iso8601 == "2026-11-28T10:00:00+00:00"
    assert resolve_datetime("پس‌فردا ساعت ۱۰ صبح", REF_UTC, "UTC").resolved_iso8601 == "2026-12-01T10:00:00+00:00"
    assert resolve_datetime("day after tomorrow at 10 AM", REF_UTC, "UTC").resolved_iso8601 == "2026-12-01T10:00:00+00:00"


def test_weekday_resolution_with_reference() -> None:
    # reference is Sunday 2026-11-29; Friday -> 2026-12-04; needs AM/PM marker
    d = resolve_datetime("Friday at 8 PM", REF_UTC, "UTC")
    assert d.is_resolved and d.resolved_iso8601 == "2026-12-04T20:00:00+00:00"
    fa = resolve_datetime("جمعه ساعت ۸ شب", REF_UTC, "UTC")
    assert fa.is_resolved and fa.resolved_iso8601 == "2026-12-04T20:00:00+00:00"


def test_persian_weekday_names_are_not_confused() -> None:
    # Reference is Sunday 2026-11-29.
    # "شنبه" (Saturday) must not be extracted from "یکشنبه" (Sunday), etc.
    assert resolve_datetime("یکشنبه ساعت ۸ شب", REF_UTC, "UTC").resolved_iso8601 == "2026-11-29T20:00:00+00:00"
    assert resolve_datetime("شنبه ساعت ۸ شب", REF_UTC, "UTC").resolved_iso8601 == "2026-12-05T20:00:00+00:00"
    assert resolve_datetime("سه شنبه ساعت ۸ شب", REF_UTC, "UTC").resolved_iso8601 == "2026-12-01T20:00:00+00:00"
    assert resolve_datetime("دوشنبه ساعت ۸ شب", REF_UTC, "UTC").resolved_iso8601 == "2026-11-30T20:00:00+00:00"


def test_morning_evening_night() -> None:
    assert resolve_datetime("فردا ساعت ۸ صبح", REF_UTC, "UTC").resolved_iso8601 == "2026-11-30T08:00:00+00:00"
    assert resolve_datetime("فردا ساعت ۸ شب", REF_UTC, "UTC").resolved_iso8601 == "2026-11-30T20:00:00+00:00"
    assert resolve_datetime("tomorrow at 8 AM", REF_UTC, "UTC").resolved_iso8601 == "2026-11-30T08:00:00+00:00"


def test_explicit_24h_time() -> None:
    assert resolve_datetime("tomorrow 20:00", REF_UTC, "UTC").resolved_iso8601 == "2026-11-30T20:00:00+00:00"
    assert resolve_datetime("2026-12-01 14:30", None, "UTC").resolved_iso8601 == "2026-12-01T14:30:00+00:00"


def test_iso_date_absolute() -> None:
    assert resolve_datetime("2026-12-01 at 9 AM", None, "UTC").resolved_iso8601 == "2026-12-01T09:00:00+00:00"


def test_original_expression_preserved() -> None:
    d = resolve_datetime("Friday at 8", REF_UTC, "UTC")
    assert d.original_expression == "Friday at 8" and d.resolved_iso8601 is None


# --- no invention / ambiguity --------------------------------------------

def test_missing_time_not_invented() -> None:
    # Example B: tomorrow, no time -> unresolved + missing time; NOT a fabricated time
    d = resolve_datetime("فردا", REF_TEHRAN, "Asia/Tehran")
    assert not d.is_resolved and d.resolved_iso8601 is None and "time" in d.missing
    d2 = resolve_datetime("tomorrow", REF_UTC, "UTC")
    assert not d2.is_resolved and "time" in d2.missing


def test_missing_date_not_invented() -> None:
    d = resolve_datetime("ساعت ۸ شب", REF_TEHRAN, "Asia/Tehran")
    assert not d.is_resolved and "date" in d.missing


def test_friday_at_8_ambiguous_am_pm_not_guessed() -> None:
    # Example F style: no AM/PM -> ambiguous; not resolved
    d = resolve_datetime("Friday at 8", REF_UTC, "UTC")
    assert not d.is_resolved and d.ambiguous and "am_pm" in d.missing
    fa = resolve_datetime("جمعه ساعت ۸", REF_UTC, "UTC")
    assert not fa.is_resolved and fa.ambiguous and "am_pm" in fa.missing


def test_which_weekday_unknown_without_reference() -> None:
    d = resolve_datetime("Friday at 8 PM", None, "UTC")
    assert not d.is_resolved and "reference_datetime" in d.missing
    fa = resolve_datetime("جمعه ساعت ۸ شب", None, None)
    assert not fa.is_resolved and not fa.is_resolved


def test_relative_day_needs_reference() -> None:
    d = resolve_datetime("tomorrow at 8 PM", None, "UTC")
    assert not d.is_resolved and "reference_datetime" in d.missing
    assert not d.is_resolved


def test_unknown_timezone_never_assumed() -> None:
    d = resolve_datetime("tomorrow at 8 PM", REF_UTC, "Not/AZone")
    assert not d.is_resolved and "timezone" in d.missing and d.timezone is None
    # no timezone + no tz-aware reference -> cannot produce tz-aware timestamp
    d2 = resolve_datetime("tomorrow at 8 PM", "2026-11-29T10:00:00", None)
    assert not d2.is_resolved and "timezone" in d2.missing


def test_reference_timezone_used_when_no_explicit_timezone() -> None:
    # tz-aware reference supplies tz when no explicit timezone
    d = resolve_datetime("tomorrow at 8 PM", REF_TEHRAN, None)
    assert d.is_resolved and d.resolved_iso8601 == "2026-11-30T20:00:00+03:30"


def test_invalid_reference_datetime() -> None:
    d = resolve_datetime("tomorrow at 8 PM", "not-a-date", "UTC")
    assert not d.is_resolved


def test_empty_expression() -> None:
    assert not resolve_datetime(None).is_resolved
    assert resolve_datetime(None).missing == ["datetime"]
    assert resolve_datetime(None).original_expression is None
    empty = resolve_datetime("")
    assert not empty.is_resolved and empty.missing == ["datetime"]
    assert empty.original_expression == ""  # original preserved (not dropped)
    assert not resolve_datetime("  ").is_resolved


def test_is_valid_timezone() -> None:
    assert is_valid_timezone("Asia/Tehran") and is_valid_timezone("UTC")
    assert not is_valid_timezone("Not/AZone") and not is_valid_timezone("") and not is_valid_timezone(None)
