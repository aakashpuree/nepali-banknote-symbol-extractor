"""Offline Nepali banknote verification and Devanagari serial reader."""

from .devanagari import DEV_DIGITS, SERIAL_LENGTH, to_ascii_digits, to_devanagari_digits
from .pipeline import BanknoteScanner, scan_array, scan_image, scan_path

__version__ = "0.2.0"

__all__ = [
    "BanknoteScanner",
    "DEV_DIGITS",
    "SERIAL_LENGTH",
    "scan_array",
    "scan_image",
    "scan_path",
    "to_ascii_digits",
    "to_devanagari_digits",
    "__version__",
]
