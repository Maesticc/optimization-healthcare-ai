"""Checks for the training scripts' command-line values.

A wrong value (a batch size of 0, a validation share of 1, a model name that
is a path) fails at once with a clear message, instead of crashing mid-run or
writing somewhere unexpected. Pure Python, so it is tested without PyTorch.
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

_FOLDER_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}")


def _number(text: str, kind: type):
    try:
        value = kind(text)
    except ValueError:
        what = "a whole number" if kind is int else "a number"
        raise argparse.ArgumentTypeError(f"must be {what}, not {text!r}") from None
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(f"must be a finite number, not {text!r}")
    return value


def positive_int(text: str) -> int:
    value = _number(text, int)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be 1 or more, not {value}")
    return value


def non_negative_int(text: str) -> int:
    value = _number(text, int)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be 0 or more, not {value}")
    return value


def int_between(low: int, high: int):
    """A type for a whole number from `low` to `high`."""

    def check(text: str) -> int:
        value = _number(text, int)
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(f"must be from {low} to {high}, not {value}")
        return value

    return check


def open_fraction(text: str) -> float:
    """A number above 0 and below 1."""
    value = _number(text, float)
    if not 0 < value < 1:
        raise argparse.ArgumentTypeError(f"must be above 0 and below 1, not {value}")
    return value


def fraction_up_to_one(text: str) -> float:
    """A number above 0 and at most 1."""
    value = _number(text, float)
    if not 0 < value <= 1:
        raise argparse.ArgumentTypeError(f"must be above 0 and at most 1, not {value}")
    return value


def folder_name(text: str) -> str:
    """A plain folder name, so the output cannot land outside its parent folder."""
    if not _FOLDER_NAME.fullmatch(text) or text.endswith("."):
        raise argparse.ArgumentTypeError(
            "must be a plain folder name such as e5-small-yale-v2 "
            f"(letters, digits, '.', '_' and '-'), not {text!r}"
        )
    return text


def new_model_dir(models_dir: Path, name: str, overwrite: bool) -> Path:
    """Where to save a model; an existing one is only replaced when asked."""
    out_dir = models_dir / name
    if out_dir.exists() and not overwrite:
        raise SystemExit(
            f"{out_dir} already exists. Choose another --name, "
            "or add --overwrite to replace it."
        )
    return out_dir
