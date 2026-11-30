"""Assessor-side case. Only prompt and inputs may cross the worker boundary."""

import math
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    prompt: str
    inputs: dict[str, bytes]
    answer: dict
    grade: Callable[[dict], bool]


def close(actual, expected, atol=1e-6, rtol=0.0):
    """Compare JSON-shaped results, with tolerance in units of the reference."""
    if isinstance(expected, bool) or expected is None or isinstance(expected, str):
        return type(actual) is type(expected) and actual == expected
    if isinstance(expected, (int, float)):
        if type(actual) not in (float, int):
            return False
        try:
            return math.isfinite(actual) and abs(actual - expected) <= (
                atol + rtol * abs(expected)
            )
        except OverflowError:
            return False
    if isinstance(expected, (tuple, list)):
        return (
            isinstance(actual, (tuple, list))
            and len(actual) == len(expected)
            and all(close(a, e, atol, rtol) for a, e in zip(actual, expected))
        )
    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and actual.keys() == expected.keys()
            and all(close(actual[k], e, atol, rtol) for k, e in expected.items())
        )
    raise TypeError(f"non-JSON reference type: {type(expected).__name__}")
