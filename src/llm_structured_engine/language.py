"""Deterministic, dependency-free language detection + Persian normalization.

We do not rely on the LLM for `language`; we compute it from Unicode scripts.
Persian (Farsi) vs. generic Arabic distinguished by Persian-specific letters
and Persian digits. Nothing here claims full linguistic analysis.
"""

from __future__ import annotations

import unicodedata

from .schemas import Language

__all__ = ["PERSIAN_DIGITS", "detect_language", "normalize_digits", "normalize_unicode"]

# Arabic-Indic (U+0660-0669) and Persian (U+06F0-06F9) digits -> ASCII.
_DIGIT_MAP = {ord(c): str(i) for i, c in enumerate("٠١٢٣٤٥٦٧٨٩")}
_DIGIT_MAP.update({ord(c): str(i) for i, c in enumerate("۰۱۲۳۴۵۶۷۸۹")})

# Persian-specific letters (not shared with standard Arabic): پ چ ژ گ ی(U+06CC) ک(U+06A9).
_PERSIAN_LETTERS = {"پ", "چ", "ژ", "گ", "ی", "ک"}
# Persian-specific letters + common Persian words (shares Arabic script, so letters alone aren't enough).
_PERSIAN_WORDS = {
    "امروز", "فردا", "پس فردا", "پس‌فردا", "دیروز", "جمعه", "شنبه", "یکشنبه", "یک شنبه",
    "دوشنبه", "سه شنبه", "سه‌شنبه", "چهارشنبه", "پنجشنبه", "پنج شنبه", "پنج‌شنبه",
    "ساعت", "صبح", "ظهر", "عصر", "شب", "یادم", "یادت", "بنداز", "یادآوری", "نره",
    "جلسه", "تماس", "زنگ", "بزنم", "بزنی", "جوک", "خنده", "خنده‌دار", "سلام", "لطفاً", "با", "و",
}

_PERSIAN_RANGES = ((0x0600, 0x06FF), (0x0750, 0x077F), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF))
_LATIN_RE_LETTER = lambda ch: ch.isascii() and ch.isalpha()

PERSIAN_DIGITS = "۰۱۲۳۴۵۶۷۸۹"


def normalize_digits(text: str) -> str:
    """Convert Persian/Arabic-Indic digits to ASCII 0-9."""
    return text.translate(_DIGIT_MAP)


def normalize_unicode(text: str) -> str:
    """NFC-normalize, convert digits, unify ZWNJ variants, collapse spaces."""
    text = unicodedata.normalize("NFC", text)
    text = normalize_digits(text)
    text = text.replace("\u200c", " ").replace("\u200e", "").replace("\u200f", "")  # ZWNJ/LRM/RLM
    return " ".join(text.split())


def _is_persian_char(ch: str) -> bool:
    return ch in _PERSIAN_LETTERS


def _is_arabic_char(ch: str) -> bool:
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in _PERSIAN_RANGES)


def detect_language(text: str) -> Language:
    """fa if Persian letters/digits present; en if Latin; other/unknown fallback."""
    if not text or not text.strip():
        return Language.UNKNOWN
    has_persian_char = any(_is_persian_char(ch) for ch in text)
    has_persian_digit = any(ch in PERSIAN_DIGITS for ch in text)
    has_persian_word = any(w in text for w in _PERSIAN_WORDS)
    if has_persian_char or has_persian_digit or has_persian_word:
        return Language.PERSIAN
    if any(_LATIN_RE_LETTER(ch) for ch in text):
        return Language.ENGLISH
    if any(_is_arabic_char(ch) for ch in text):
        return Language.OTHER
    return Language.UNKNOWN
