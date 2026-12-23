"""Small compatibility helpers so the app also runs on Python 3.9."""

from __future__ import annotations

import sys
from collections.abc import Iterable, Iterator
from itertools import zip_longest
from typing import Any

_MISSING = object()


def zip_strict(*iterables: Iterable[Any]) -> Iterator[tuple]:
    """``zip(*iterables, strict=True)``: raise ValueError if the iterables have different lengths.

    Uses the built-in on Python >= 3.10, and an equivalent check on 3.9.
    """
    if sys.version_info >= (3, 10):
        return zip(*iterables, strict=True)  # noqa: B905
    return _zip_strict_py39(*iterables)


def _zip_strict_py39(*iterables: Iterable[Any]) -> Iterator[tuple]:
    for items in zip_longest(*iterables, fillvalue=_MISSING):
        if any(x is _MISSING for x in items):
            raise ValueError("zip_strict: arguments have different lengths")
        yield items
