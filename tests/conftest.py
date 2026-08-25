"""Shared pytest fixtures for the LRUCache suite.

Wires ``solution/`` onto ``sys.path`` so ``import lru`` resolves to
``solution/lru.py`` (no ``__init__.py`` there by design), and exposes a
controllable ``FakeClock`` so every TTL/expiry assertion is deterministic --
no real sleeps, no direct ``time.*`` reads in expiry assertions.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Make `import lru` resolve to solution/lru.py regardless of pytest's rootdir.
_SOLUTION_DIR = Path(__file__).resolve().parent.parent / "solution"
if str(_SOLUTION_DIR) not in sys.path:
    sys.path.insert(0, str(_SOLUTION_DIR))


class FakeClock:
    """A callable, mutable monotonic clock for deterministic TTL tests.

    ``clock()`` returns the current fake time ``t``; ``advance(dt)`` moves it
    forward; assigning ``clock.t`` sets it absolutely. The clock only changes
    when a test tells it to, so expiry is fully controlled.
    """

    def __init__(self, t: float = 1000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> float:
        self.t += dt
        return self.t


@pytest.fixture
def clock() -> FakeClock:
    """A fresh FakeClock starting at t=1000.0 for each test."""
    return FakeClock(1000.0)
