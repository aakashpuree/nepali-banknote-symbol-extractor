"""Devanagari digit helpers.

Nepali banknotes print their serial numbers with Devanagari digits
(० १ २ ३ ४ ५ ६ ७ ८ ९).  The application always reports the serial number as
exactly six ASCII digits while preserving leading zeroes.
"""

from __future__ import annotations

DEV_DIGITS = "०१२३४५६७८९"
ASCII_DIGITS = "0123456789"

_DEV_TO_ASCII = str.maketrans({dev: ascii_digit for dev, ascii_digit in zip(DEV_DIGITS, ASCII_DIGITS)})
_ASCII_TO_DEV = str.maketrans({ascii_digit: dev for dev, ascii_digit in zip(DEV_DIGITS, ASCII_DIGITS)})

# Nepali banknote serial numbers are six digits long.
SERIAL_LENGTH = 6


def is_devanagari_digit(char: str) -> bool:
    return len(char) == 1 and "०" <= char <= "९"


def to_ascii_digits(text: str) -> str:
    """Convert Devanagari digits to ASCII digits, leaving all other characters intact."""
    return text.translate(_DEV_TO_ASCII)


def to_devanagari_digits(text: str) -> str:
    """Convert ASCII digits to Devanagari digits, leaving all other characters intact."""
    return text.translate(_ASCII_TO_DEV)


def devanagari_to_ascii_serial(digits: str) -> str:
    """Validate and convert a string of Devanagari digits to an ASCII serial number."""
    if len(digits) != SERIAL_LENGTH or any(not is_devanagari_digit(ch) for ch in digits):
        raise ValueError(f"Expected {SERIAL_LENGTH} Devanagari digits, got {digits!r}")
    return to_ascii_digits(digits)


def ascii_to_devanagari_serial(digits: str) -> str:
    """Validate and convert an ASCII serial number to Devanagari digits."""
    if len(digits) != SERIAL_LENGTH or any(ch not in ASCII_DIGITS for ch in digits):
        raise ValueError(f"Expected {SERIAL_LENGTH} ASCII digits, got {digits!r}")
    return to_devanagari_digits(digits)
