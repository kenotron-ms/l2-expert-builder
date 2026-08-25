# lru — capacity-bounded LRU cache with lazy insertion-TTL

A single-file, standard-library-only `LRUCache` for Python >= 3.11.

## What this is

`solution/lru.py` provides one class, `LRUCache`, importable as `lru`: a
least-recently-used cache that bounds the number of live entries by a fixed
capacity and supports an optional per-entry time-to-live (TTL) measured from
insertion and enforced lazily on access. It offers `get`, `put`, `peek`,
`__len__`, `__contains__`, and `stats()`. `get`/`put` refresh recency;
`peek`/`in` never do and never touch stats. Every operation is O(1) amortized,
using an `OrderedDict` for recency, an integer live-counter for O(1) `len`, and a
lazy deadline min-heap for order-independent expiry. Documented choices:
`ttl_policy = "insertion"` (TTL re-stamped on every put, never extended by
reads), `ttl=0` means immediate expiry (not "no expiry"), `ttl=None` never
expires. It is not thread-safe by design.

## Install

No installation needed for the library itself — it is standard-library only
(Python >= 3.11). Import it by putting the `solution/` directory on your path:

```python
import sys
sys.path.insert(0, "solution")
from lru import LRUCache
```

To run the test suite, create the environment and install pytest with `uv`:

```bash
uv venv
uv pip install pytest
```

## Usage

Basic capacity-bounded eviction and stats:

```python
import sys
sys.path.insert(0, "solution")
from lru import LRUCache

cache = LRUCache(2)
cache.put("a", 1)
cache.put("b", 2)
print(cache.get("a"))     # 1  (a is now most-recently-used)
cache.put("c", 3)         # over capacity -> evicts the LRU entry, "b"
print(cache.get("b"), "b" in cache)  # None False
print(cache.stats())      # {'hits': 1, 'misses': 1, 'evictions': 1}
```

Expected output:

```
1
None False
{'hits': 1, 'misses': 1, 'evictions': 1}
```

Run the tests:

```bash
.venv/bin/python -m pytest -q
```

Expected output:

```
52 passed
```
