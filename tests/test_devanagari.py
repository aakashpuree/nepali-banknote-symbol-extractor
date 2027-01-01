from nepali_banknote_scanner.devanagari import (
    DEV_DIGITS,
    ascii_to_devanagari_serial,
    devanagari_to_ascii_serial,
    is_devanagari_digit,
    to_ascii_digits,
    to_devanagari_digits,
)


def test_digit_table_has_ten_devanagari_digits() -> None:
    assert len(DEV_DIGITS) == 10
    assert DEV_DIGITS == "०१२३४५६७८९"


def test_ascii_conversion_preserves_leading_zeroes() -> None:
    assert to_ascii_digits("०७०८०२") == "070802"
    assert to_devanagari_digits("070802") == "०७०८०२"
    assert devanagari_to_ascii_serial("०००००१") == "000001"
    assert ascii_to_devanagari_serial("000001") == "०००००१"


def test_conversion_leaves_other_characters_untouched() -> None:
    assert to_ascii_digits("रु ५०० / २०८१") == "रु 500 / 2081"
    assert to_devanagari_digits("Rs 500 / 2081") == "Rs ५०० / २०८१"


def test_serial_validation_requires_exactly_six_digits() -> None:
    for bad in ("१२३४५", "१२३४५६७", "123456", "१२३४५a"):
        try:
            devanagari_to_ascii_serial(bad)
        except ValueError:
            pass
        else:  # pragma: no cover - failure path
            raise AssertionError(f"expected ValueError for {bad!r}")


def test_is_devanagari_digit() -> None:
    assert all(is_devanagari_digit(ch) for ch in DEV_DIGITS)
    assert not is_devanagari_digit("5")
    assert not is_devanagari_digit("१२")
    assert not is_devanagari_digit("")
