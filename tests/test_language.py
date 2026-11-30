"""Deterministic Unicode-script language detection + Persian normalization."""

from __future__ import annotations

from llm_structured_engine.language import detect_language, normalize_digits, normalize_unicode
from llm_structured_engine.schemas import Language


def test_english() -> None:
    assert detect_language("Remind me tomorrow at 8 PM to call Ali.") is Language.ENGLISH
    assert detect_language("tell me a funny joke") is Language.ENGLISH


def test_persian_specific_letters() -> None:
    assert detect_language("یه جوک خنده‌دار بگو") is Language.PERSIAN       # ی + ZWNJ
    assert detect_language("فردا ساعت ۸ شب یادم بنداز به علی زنگ بزنم") is Language.PERSIAN
    assert detect_language("پارسه چهارشنبه جوژه گژ") is Language.PERSIAN     # پ چ ش ژ گ


def test_persian_shared_arabic_script_words() -> None:
    # no Persian-only letter, but Persian words / digits present
    assert detect_language("امروز فردا جمعه") is Language.PERSIAN
    assert detect_language("خنده‌دار") is Language.PERSIAN
    assert detect_language("سلام") is Language.PERSIAN
    assert detect_language("ساعت ۸") is Language.PERSIAN


def test_persian_digits() -> None:
    assert normalize_digits("۰۱۲۳۴۵۶۷۸۹") == "0123456789"
    assert normalize_digits("٠١٢٣٤٥٦٧٨٩") == "0123456789"
    assert detect_language("۱۲۳۴۵") is Language.PERSIAN


def test_mixed_language() -> None:
    assert detect_language("فردا meeting دارم با Ali") is Language.PERSIAN   # Persian present
    assert detect_language("hello سلام") is Language.PERSIAN


def test_normalize_unicode_zwnj_and_digits() -> None:
    assert normalize_unicode("خنده‌دار") == "خنده دار"
    assert normalize_unicode("فردا ساعت ۸ شب") == "فردا ساعت 8 شب"


def test_empty_and_unknown() -> None:
    assert detect_language("") is Language.UNKNOWN
    assert detect_language("   ") is Language.UNKNOWN
