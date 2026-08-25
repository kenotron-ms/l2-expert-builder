# `lru` — capacity-bounded LRU cache with lazy insertion-TTL

A small, stdlib-only LRU (least-recently-used) cache for Python >= 3.11. It bounds
the number of live entries by a fixed capacity and supports an optional per-entry
time-to-live (TTL) that is measured from insertion and enforced lazily. No third-party
dependencies.

The implementation keeps every operation O(1) amortized: an `OrderedDict` tracks
recency, an integer counter gives O(1) live `len`, and a lazy deadline min-heap purges
expired entries without scanning.

## Public API

```python
from lru import LRUCache

cache = LRUCache(capacity, ttl=None, *, clock=time.monotonic)
```

- `LRUCache(capacity, ttl=None, *, clock=time.monotonic)` — `capacity` is an
  `int >= 1`; `ttl` is `None`, `0`, or a positive number of seconds; `clock` is an
  injectable monotonic time source (all time reads go through it).
- `put(key, value)` — insert or update. Every put stamps a fresh TTL window and moves
  the key to most-recently-used. Inserting a new key over capacity evicts the LRU live
  entry.
- `get(key, default=None)` — return the value and refresh recency; counts a hit or
  miss. Expired/absent keys return `default` and count as a miss.
- `peek(key, default=None)` — read the value **without** refreshing recency or touching
  hit/miss stats. Expired/absent keys return `default`.
- `key in cache` (`__contains__`) — membership test without recency refresh or counter
  changes; expired keys report absent.
- `len(cache)` (`__len__`) — number of live entries, in O(1) (expired ghosts excluded).
- `stats()` — a fresh snapshot dict `{"hits", "misses", "evictions"}`.

## Documented ambiguity resolutions

These choices resolve the ambiguities called out in the spec (§1.6) and are enforced by
the test suite:

- **§1.6(A) — TTL is measured from insertion.** The class exposes
  `ttl_policy = "insertion"`. Every `put` (insert *or* update) re-stamps a fresh TTL
  window; reads (`get`/`peek`/`in`) **never** extend an entry's lifetime.
- **§1.6(B) — `ttl=0` means immediate expiry**, *not* "no expiry". Construction and
  `put` succeed, but the entry is reported absent by `get`/`peek`/`in` and excluded from
  `len`. A `ttl=0` lookup counts as a **miss**, not an eviction.
- **`ttl=None` never expires.** Entries live until evicted by capacity pressure.

## Thread-safety

This cache is **NOT thread-safe** by design. Concurrent mutation may race the internal
live counter and deadline heap. If you share an instance across threads, the caller must
provide external synchronization (e.g. wrap access in a `threading.Lock`).

## Running the tests

```bash
pytest -q
```

The suite (`tests/test_lru.py`, with the `FakeClock` fixture in `tests/conftest.py`)
covers functional behavior, edge cases, a differential oracle, and the §1.6(A)/(B)
ambiguity resolutions.
