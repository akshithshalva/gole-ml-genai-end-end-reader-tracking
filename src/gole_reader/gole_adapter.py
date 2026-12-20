"""Thin Python bridge to the official @gole-number-system/gole-core package.

No Gole mapping is implemented in Python. The Node package performs all conversion.
"""
from __future__ import annotations
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ADAPTER = ROOT / "src" / "node" / "gole_adapter.js"


def _node(*args: str) -> str:
    proc = subprocess.run(["node", str(ADAPTER), *args], cwd=ROOT,
                          check=True, capture_output=True, text=True)
    return proc.stdout.strip()


def gole_pairs(decimal_digits: str) -> list[str]:
    # golePairs is the source of truth; read its output from a tiny inline Node invocation.
    script = ("import {golePairs} from '@gole-number-system/gole-core'; "
              f"console.log(JSON.stringify(golePairs({json.dumps(decimal_digits)})));")
    proc = subprocess.run(["node", "--input-type=module", "-e", script], cwd=ROOT,
                          check=True, capture_output=True, text=True)
    return json.loads(proc.stdout)


def to_gole(decimal_digits: str, min_pairs: int | None = None) -> str:
    opts = "" if min_pairs is None else f", {{minPairs:{int(min_pairs)}}}"
    script = ("import {toGole} from '@gole-number-system/gole-core'; "
              f"console.log(toGole({json.dumps(decimal_digits)}{opts}));")
    proc = subprocess.run(["node", "--input-type=module", "-e", script], cwd=ROOT,
                          check=True, capture_output=True, text=True)
    return proc.stdout.strip()


def decode_pairs(pairs: list[str]) -> str:
    """Decode pair glyphs independently to avoid JS Number precision loss."""
    return _node("decode", ",".join(pairs))


def validate_pair_labels(labels: list[str]) -> str:
    if not labels:
        raise ValueError("No Gole glyphs were recognised")
    if any(len(x) != 2 or not x.isdigit() for x in labels):
        raise ValueError("Every recognised class must be a two-digit label 00..99")
    return decode_pairs(labels)
