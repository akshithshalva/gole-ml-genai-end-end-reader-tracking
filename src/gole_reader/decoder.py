from __future__ import annotations
from dataclasses import dataclass
from .gole_adapter import validate_pair_labels

@dataclass
class DecodeResult:
    tracking_number: str
    padded_number: str
    pair_count: int
    expected_digits: int | None


def decode_tracking_id(pair_labels: list[str], expected_digits: int | None = None,
                       min_pairs: int | None = None) -> DecodeResult:
    """Validate and decode left-to-right pair labels as an exact decimal string.

    expected_digits is essential when an odd-length source ID may itself begin with
    zero: Gole's even-pair padding is otherwise indistinguishable from a real leading 0.
    min_pairs is passed by the official package for rendering/formatting use cases.
    """
    if expected_digits is not None and not 1 <= expected_digits <= 21:
        raise ValueError("expected_digits must be between 1 and 21")
    if len(pair_labels) > 11:
        raise ValueError("At most 11 Gole pairs are allowed for a 21-digit identifier")
    if min_pairs is not None and len(pair_labels) < min_pairs:
        raise ValueError("Pair count is below the configured minimum")
    padded = validate_pair_labels(pair_labels)
    if len(padded) != 2 * len(pair_labels):
        raise ValueError("Decoder returned an invalid digit count")
    if expected_digits is not None:
        if not 1 <= expected_digits <= 21:
            raise ValueError("expected_digits must be between 1 and 21")
        if expected_digits not in (len(padded), len(padded) - 1):
            raise ValueError("Expected length is incompatible with detected pair count")
        # For an odd-length original number, Gole prepends a format-padding zero.
        if expected_digits % 2:
            if not padded.startswith("0"):
                raise ValueError("Odd-length Gole encoding must have one leading pad zero")
            decoded = padded[1:]
        else:
            decoded = padded
    else:
        # Do not silently strip a zero: without source length metadata, preserve all digits.
        decoded = padded
    if not decoded.isdigit() or not 1 <= len(decoded) <= 21:
        raise ValueError("Decoded identifier must contain 1..21 decimal digits")
    return DecodeResult(decoded, padded, len(pair_labels), expected_digits)
