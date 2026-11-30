"""Deterministic date/time normalization (no external services, no guessing).

Resolves a WELL-DEFINED SUBSET of relative Persian + English expressions to
timezone-aware ISO-8601. Requires an explicit reference datetime + timezone.
Unknown/ambiguous -> resolved_iso8601=null, is_resolved=false, flags set.
Preserves original expression. NOT a full natural-language date parser.

Persian support = relative words (امروز/فردا/پس‌فردا/دیروز/جمعه/ساعت/صبح/شب...)
+ Persian digit normalization. Accurate Jalali/Shamsi ABSOLUTE date conversion
is NOT implemented and NOT claimed.
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .language import normalize_digits, normalize_unicode
from .schemas import DateTimeInfo, DateTimePrecision

__all__ = ["is_valid_timezone", "parse_reference_datetime", "resolve_datetime", "resolve_timezone"]

_TODAY = {"today", "امروز"}
_TOMORROW = {"tomorrow", "فردا"}
_DAY_AFTER_TOMORROW = {"day after tomorrow", "پس فردا", "پس‌فردا", "پسفردا"}
_YESTERDAY = {"yesterday", "دیروز"}
_DAYPARTS = {"صبح", "ظهر", "عصر", "شب"}

_WEEKDAYS = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4, "saturday": 5, "sunday": 6,
    "دوشنبه": 0, "سه شنبه": 1, "چهارشنبه": 2, "پنجشنبه": 3, "پنج شنبه": 3, "جمعه": 4, "شنبه": 5, "یکشنبه": 6, "یک شنبه": 6,
}
_RELATIVE_DAY_WORDS = _TODAY | _TOMORROW | _YESTERDAY | _DAY_AFTER_TOMORROW | set(_WEEKDAYS)

_ISO_DATE_RE = re.compile(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b")
_TIME_RE = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?|am|pm)\b", re.IGNORECASE)
_PERSIAN_TIME_RE = re.compile(r"ساعت\s*(\d{1,2})(?::(\d{2}))?")
_TIME_24_RE = re.compile(r"\b(\d{1,2}):(\d{2})\b")
_AT_TIME_RE = re.compile(r"\bat\s+(\d{1,2})(?::(\d{2}))?\b", re.IGNORECASE)
_NEXT_RE = re.compile(r"\b(next|آینده)\b", re.IGNORECASE)


def is_valid_timezone(name: str | None) -> bool:
    if not name:
        return False
    try:
        ZoneInfo(name)
        return True
    except (ZoneInfoNotFoundError, ValueError, KeyError):
        return False


def resolve_timezone(timezone: str | None, reference: datetime | None) -> tuple[tzinfo | None, str | None]:
    """Return (tzinfo, tzname); (None, None) if unknown. Never assumes a tz."""
    if timezone:
        try:
            return ZoneInfo(timezone), timezone
        except (ZoneInfoNotFoundError, ValueError, KeyError):
            return None, None
    if reference is not None and reference.tzinfo is not None:
        return reference.tzinfo, str(reference.tzinfo)
    return None, None


def parse_reference_datetime(value: str | datetime | None, timezone: str | None) -> datetime | None:
    """Parse reference to a tz-aware datetime; None if impossible."""
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        s = normalize_digits(str(value).strip()).replace("Z", "+00:00")
        try:
            dt = datetime.fromisoformat(s)
        except ValueError:
            return None
    if dt.tzinfo is None:
        tz, _ = resolve_timezone(timezone, None)
        if tz is None:
            return None
        dt = dt.replace(tzinfo=tz)
    return dt


def _norm(expr: str) -> str:
    return normalize_unicode(expr).lower()


def _detect_daypart(norm: str) -> str | None:
    for w in _DAYPARTS:
        if w in norm:
            return w
    return None


def _apply_daypart(hour: int, minute: int, daypart: str | None) -> tuple[int, int]:
    if daypart == "شب":  # night
        if hour == 12:
            return 0, minute
        return (hour + 12 if hour < 12 else hour), minute
    if daypart == "ظهر":  # noon
        return (max(hour, 12)), minute
    if daypart == "عصر":  # evening
        return (hour + 12 if hour < 12 else hour), minute
    if daypart == "صبح":  # morning
        return (0 if hour == 12 else hour), minute
    return hour, minute


def _extract_time(norm: str) -> tuple[int, int, bool] | None:
    """Return (hour, minute, ampm_known); ampm_known=False => ambiguous AM/PM."""
    daypart = _detect_daypart(norm)

    m = _TIME_RE.search(norm)  # explicit English AM/PM
    if m:
        hour = int(m.group(1)); minute = int(m.group(2) or 0)
        ampm = m.group(3).lower().replace(".", "")
        if ampm.startswith("p") and hour < 12:
            hour += 12
        if ampm.startswith("a") and hour == 12:
            hour = 0
        return hour, minute, True

    mp = _PERSIAN_TIME_RE.search(norm)  # Persian "ساعت H[:MM]" + optional daypart
    if mp:
        hour = int(mp.group(1)); minute = int(mp.group(2) or 0); orig = hour
        hour, minute = _apply_daypart(hour, minute, daypart)
        return hour, minute, daypart is not None or orig >= 13 or orig == 0

    m24 = _TIME_24_RE.search(norm)  # bare 24h HH:MM
    if m24:
        hour = int(m24.group(1)); minute = int(m24.group(2)); orig = hour
        hour, minute = _apply_daypart(hour, minute, daypart)
        return hour, minute, daypart is not None or orig >= 13 or orig == 0

    mat = _AT_TIME_RE.search(norm)  # English "at H[:MM]" without AM/PM -> ambiguous
    if mat:
        hour = int(mat.group(1)); minute = int(mat.group(2) or 0); orig = hour
        hour, minute = _apply_daypart(hour, minute, daypart)
        return hour, minute, daypart is not None or orig >= 13 or orig == 0

    return None


def _extract_day(norm: str, reference: datetime | None) -> tuple[date | None, bool, str | None]:
    """Return (date, ambiguous, note). date=None if unknown. No guessing."""
    for phrase in _DAY_AFTER_TOMORROW:  # check before plain "tomorrow"/"فردا"
        if phrase in norm:
            return _shift(reference, 2)
    if any(w in norm for w in _TOMORROW):
        return _shift(reference, 1)
    if any(w in norm for w in _TODAY):
        return _shift(reference, 0)
    if any(w in norm for w in _YESTERDAY):
        return _shift(reference, -1)

    iso = _ISO_DATE_RE.search(norm)
    if iso:
        try:
            return date(int(iso.group(1)), int(iso.group(2)), int(iso.group(3))), False, None
        except ValueError:
            return None, True, "invalid explicit date"

    # Longest names first so e.g. "یکشنبه" (Sunday) is not matched as "شنبه"
    # (Saturday), and "سه شنبه" is not matched as "شنبه".
    for name, wd in sorted(_WEEKDAYS.items(), key=lambda item: len(item[0]), reverse=True):
        if name in norm:
            if reference is None:
                return None, True, "weekday needs reference datetime to know which day"
            base = reference.date()
            delta = (wd - base.weekday()) % 7
            if _NEXT_RE.search(norm) and delta == 0:
                delta = 7
            return base + timedelta(days=delta), False, None

    return None, False, "no day"


def _shift(reference: datetime | None, offset: int) -> tuple[date | None, bool, str | None]:
    if reference is None:
        return None, True, "relative day needs reference_datetime"
    return reference.date() + timedelta(days=offset), False, None


def resolve_datetime(
    original_expression: str | None,
    reference_datetime: str | datetime | None = None,
    timezone: str | None = None,
) -> DateTimeInfo:
    """Resolve `original_expression` to tz-aware ISO-8601 when deterministically possible."""
    expr = (original_expression or "").strip()
    info = DateTimeInfo(original_expression=original_expression, timezone=timezone)
    if not expr:
        info.missing = ["datetime"]
        return info

    norm = _norm(expr)
    reference = parse_reference_datetime(reference_datetime, timezone)
    tz, tzname = resolve_timezone(timezone, reference)
    info.timezone = tzname
    if reference is not None:
        info.reference_datetime = reference.isoformat()

    day, day_ambiguous, day_note = _extract_day(norm, reference)
    time = _extract_time(norm)
    missing: list[str] = []

    if tz is None:
        missing.append("timezone")
    if day is None:
        missing.append("date")
        info.ambiguous = info.ambiguous or day_ambiguous
        if day_note and day_note != "no day":
            info.ambiguous = True
            info.ambiguity_reason = day_note
    if time is None:
        missing.append("time")
    elif not time[2]:  # AM/PM not known
        missing.append("am_pm")
        info.ambiguous = True
        info.ambiguity_reason = info.ambiguity_reason or "AM/PM not specified"
    if reference is None and any(w in norm for w in _RELATIVE_DAY_WORDS):
        missing.append("reference_datetime")

    info.missing = sorted(set(missing))
    info.precision = DateTimePrecision.MINUTE if time else DateTimePrecision.DATE

    if info.missing or day is None or time is None or tz is None:
        info.is_resolved = False
        info.resolved_iso8601 = None
        return info

    hour, minute, _ = time
    resolved = datetime(day.year, day.month, day.day, hour, minute, tzinfo=tz)
    info.resolved_iso8601 = resolved.isoformat()
    info.is_resolved = True
    info.ambiguous = False
    return info
