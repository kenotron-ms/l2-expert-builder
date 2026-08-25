"""LRUCache core: O(1) live counter + deadline min-heap for order-independent purge.

Insertion-origin TTL, exclusive-deadline rule (now >= deadline => expired) so
ttl=0 is immediate expiry by construction, not special-cased. All time reads go
through the injected clock.

Design that survives the crux edge case (#27: len must be O(1) AND live-accurate
even though expired entries linger and recency reordering scrambles insertion
order):

  * self._live: an integer counting entries currently believed live. __len__
    returns it in O(1). Any path that removes a live entry (access-expiry,
    eviction, overwrite) adjusts it. This makes len O(1) regardless of store
    ordering -- the failure mode of approach 2 (recency != deadline order) cannot
    corrupt a counter that is maintained on every remove.

  * A lazy min-heap of (deadline, seq, key) lets us purge expired entries in
    amortized O(log n) WITHOUT scanning, and independent of recency order -- the
    heap is ordered by deadline, not by LRU position. Stale heap entries (from
    overwrites/removes) are skipped via a per-key sequence/version check.

  * _sweep_expired(now) pops all heap heads with deadline <= now, and for each
    that is still the current version and still present, drops it and decrements
    _live. Each heap entry is pushed once and popped once => amortized O(1) per
    op even though a single sweep may pop several. Reads still self-heal on the
    exact key they touch, so correctness never depends on the sweep running.

Every remove of a LIVE entry funnels through _remove_live(key) so _live stays
exact. That single choke point is what makes O(1) len robust.
"""

from __future__ import annotations

import heapq
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

_MISSING = object()


class _Entry:
    __slots__ = ("deadline", "value", "version")

    def __init__(self, value: Any, deadline: float | None, version: int) -> None:
        self.value = value
        self.deadline = deadline
        self.version = version


class LRUCache:
    """Capacity-bounded LRU cache with lazy insertion-TTL and an exact stats contract.

    TTL origin (spec 1.6(A)): TTL is measured from insertion (``ttl_policy =
    'insertion'``); every put -- insert or update -- stamps a fresh TTL window and
    reads (get/peek) never extend it.

    ttl=0 (spec 1.6(B)): ``ttl=0`` means immediate expiry (NOT "no expiry"):
    construction and put succeed, but the entry is reported absent by
    get/peek/``in`` and excluded from ``len``; ``ttl=None`` never expires.

    Thread-safety: This class is NOT thread-safe; concurrent mutation may race the
    internal counter/heap. Callers must provide external synchronization.
    """

    ttl_policy = "insertion"

    def __init__(
        self,
        capacity: int,
        ttl: float | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Create a cache holding up to ``capacity`` live entries.

        ``ttl`` (seconds) is the insertion-TTL window: ``None`` never expires,
        ``0`` means immediate expiry, ``>0`` expires that long after each put.
        ``clock`` is the injected monotonic time source (all time reads use it).
        Raises ``ValueError`` for a non-int/``bool``/``< 1`` capacity or negative ttl.
        """
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise ValueError("capacity must be an int >= 1")
        if ttl is not None and ttl < 0:
            raise ValueError("ttl must be >= 0 or None")
        self._cap = capacity
        self._ttl = ttl
        self._clock = clock
        # Recency-ordered store: key -> _Entry (OrderedDict for move_to_end).
        self._data: OrderedDict[Any, _Entry] = OrderedDict()
        self._heap: list[tuple[float, int, Any]] = []
        self._seq = 0
        self._live = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    # ---- expiry helpers -------------------------------------------------
    def _expired(self, deadline: float | None, now: float) -> bool:
        return deadline is not None and now >= deadline

    def _deadline(self, now: float) -> float | None:
        return None if self._ttl is None else now + self._ttl

    def _remove_live(self, key: Any) -> None:
        """Single choke point: drop a currently-live key and fix the counter."""
        if self._data.pop(key, None) is not None:
            self._live -= 1

    def _sweep_expired(self, now: float) -> None:
        """Amortized purge of expired heads via the deadline heap."""
        heap = self._heap
        data = self._data
        while heap and heap[0][0] <= now:
            _deadline, version, key = heapq.heappop(heap)
            entry = data.get(key)
            if entry is None:
                continue  # already gone
            if entry.version != version:
                continue  # stale heap record (overwritten); its live version
                # has its own heap entry
            if self._expired(entry.deadline, now):
                self._remove_live(key)

    def _touch_and_check(self, key: Any, now: float) -> _Entry | None:
        """Return the live entry for key, or None (dropping if expired)."""
        entry = self._data.get(key)
        if entry is None:
            return None
        if self._expired(entry.deadline, now):
            self._remove_live(key)
            return None
        return entry

    # ---- public API -----------------------------------------------------
    def put(self, key: Any, value: Any) -> None:
        """Insert or update key, stamping a fresh insertion-TTL window.

        Updating an existing key refreshes recency without growth or eviction;
        inserting a new key evicts LRU live entries once over capacity.
        """
        now = self._clock()
        self._sweep_expired(now)
        deadline = self._deadline(now)
        self._seq += 1
        version = self._seq
        existing = self._data.get(key)
        if existing is not None:
            # Update in place: no growth, no eviction. Re-stamp TTL window.
            existing.value = value
            existing.deadline = deadline
            existing.version = version
            self._data.move_to_end(key)
            if deadline is not None:
                heapq.heappush(self._heap, (deadline, version, key))
            return
        # New key.
        self._data[key] = _Entry(value, deadline, version)
        self._data.move_to_end(key)
        self._live += 1
        if deadline is not None:
            heapq.heappush(self._heap, (deadline, version, key))
        # Evict LRU live entries beyond capacity (single choke point).
        while self._live > self._cap:
            oldest_key = next(iter(self._data))
            self._remove_live(oldest_key)
            self._evictions += 1

    def get(self, key: Any, default: Any = None) -> Any:
        """Return value for key, refreshing recency; count hit/miss.

        Expired or absent keys return ``default`` and count as a miss; a live
        hit moves the key to most-recently-used.
        """
        now = self._clock()
        entry = self._touch_and_check(key, now)
        if entry is None:
            self._misses += 1
            return default
        self._data.move_to_end(key)
        self._hits += 1
        return entry.value

    def peek(self, key: Any, default: Any = None) -> Any:
        """Read value WITHOUT refreshing recency or touching hits/misses.

        Expired or absent keys return ``default``.
        """
        now = self._clock()
        entry = self._touch_and_check(key, now)
        if entry is None:
            return default
        return entry.value

    def __contains__(self, key: Any) -> bool:
        """Membership test WITHOUT recency refresh or counter changes.

        Expired keys report absent (and are lazily dropped).
        """
        now = self._clock()
        return self._touch_and_check(key, now) is not None

    def __len__(self) -> int:
        """Live entry count in O(1) (expired ghosts excluded)."""
        now = self._clock()
        self._sweep_expired(now)
        return self._live

    def stats(self) -> dict[str, int]:
        """Return a FRESH snapshot dict of ``hits``, ``misses``, ``evictions``."""
        return {
            "hits": self._hits,
            "misses": self._misses,
            "evictions": self._evictions,
        }
