"""pytest suite for ``solution/lru.py`` (imported as ``lru``).

Translates the spike harnesses (``slot_1/spike_check.py``,
``slot_1/fuzz_check.py``, ``slot_2/harness.py``) into deterministic pytest
tests. Every expiry assertion is driven by the injected ``FakeClock`` fixture
(see ``conftest.py``) -- no real sleeps, no direct ``time.*`` reads.

Test names map to the SPEC acceptance criteria (AC-*) and the two documented
ambiguity resolutions:
  * spec 1.6(A) -- TTL measured from insertion; every put re-stamps.
  * spec 1.6(B) -- ttl=0 means immediate expiry (NOT "no expiry").
"""

from __future__ import annotations

import random
from collections import OrderedDict
from typing import Any

import lru
import pytest
from conftest import FakeClock

LRUCache = lru.LRUCache


# --------------------------------------------------------------------------
# Construction & validation (AC-14 / AC-15)
# --------------------------------------------------------------------------
@pytest.mark.parametrize("bad", [0, -1, True, False, 2.0, 1.5, "3", None, [3]])
def test_invalid_capacity_raises_valueerror(bad: Any, clock: FakeClock) -> None:
    with pytest.raises(ValueError):
        LRUCache(bad, clock=clock)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_ttl", [-1, -0.001])
def test_negative_ttl_raises_valueerror(bad_ttl: float, clock: FakeClock) -> None:
    with pytest.raises(ValueError):
        LRUCache(2, ttl=bad_ttl, clock=clock)


@pytest.mark.parametrize("good", [1, 2, 1000])
def test_valid_capacity_constructs(good: int, clock: FakeClock) -> None:
    c = LRUCache(good, clock=clock)
    assert len(c) == 0


def test_ttl_zero_and_none_construct(clock: FakeClock) -> None:
    # ttl=0 (immediate expiry) and ttl=None (never) both construct fine.
    assert LRUCache(2, ttl=0, clock=clock) is not None
    assert LRUCache(2, ttl=None, clock=clock) is not None


# --------------------------------------------------------------------------
# API surface (AC-1 / AC-3 / AC-11)
# --------------------------------------------------------------------------
def test_api_methods_present_and_callable(clock: FakeClock) -> None:
    c = LRUCache(2, clock=clock)
    for name in ("get", "put", "peek", "stats"):
        assert callable(getattr(c, name))
    assert hasattr(c, "__contains__")
    assert hasattr(c, "__len__")


def test_ttl_policy_is_insertion() -> None:
    assert LRUCache.ttl_policy == "insertion"


# --------------------------------------------------------------------------
# Capacity bound & LRU eviction (AC-4 / AC-5)
# --------------------------------------------------------------------------
def test_capacity_bound_never_exceeded(clock: FakeClock) -> None:
    c = LRUCache(2, ttl=None, clock=clock)
    c.put("a", 1)
    c.put("b", 2)
    c.put("c", 3)  # over capacity -> evict exactly one
    assert len(c) == 2


def test_new_key_at_capacity_evicts_true_lru(clock: FakeClock) -> None:
    c = LRUCache(2, ttl=None, clock=clock)
    c.put("x", 1)
    c.put("y", 2)
    c.get("x")  # x becomes MRU, y is now LRU
    c.put("zz", 3)  # must evict y (the true LRU)
    assert "y" not in c
    assert c.get("x") == 1
    assert c.get("zz") == 3
    assert c.stats()["evictions"] == 1


def test_capacity_one(clock: FakeClock) -> None:
    c = LRUCache(1, clock=clock)
    c.put("x", 1)
    c.put("y", 2)
    assert len(c) == 1
    assert "x" not in c
    assert c.get("y") == 2
    assert c.stats()["evictions"] == 1


def test_update_existing_at_capacity_no_growth_or_eviction(clock: FakeClock) -> None:
    c = LRUCache(2, clock=clock)
    c.put("a", 1)
    c.put("b", 2)
    ev_before = c.stats()["evictions"]
    c.put("a", 99)  # update existing key while full
    assert len(c) == 2
    assert c.stats()["evictions"] == ev_before
    assert c.peek("b") == 2
    assert c.peek("a") == 99
    # Updating 'a' refreshed its recency -> 'b' is now the victim.
    c.put("c", 3)
    assert "b" not in c


# --------------------------------------------------------------------------
# Recency semantics (AC-6 / AC-7)
# --------------------------------------------------------------------------
def test_get_and_put_promote_mru(clock: FakeClock) -> None:
    c = LRUCache(2, clock=clock)
    c.put("a", 1)
    c.put("b", 2)
    c.get("a")  # a MRU, b LRU
    c.put("c", 3)  # evict b
    assert "b" not in c
    assert "a" in c


def test_peek_and_contains_do_not_promote(clock: FakeClock) -> None:
    c = LRUCache(2, clock=clock)
    c.put("a", 1)
    c.put("b", 2)
    _ = c.peek("a")  # must NOT promote a
    _ = "a" in c  # must NOT promote a
    c.put("c", 3)  # a is still LRU -> evicted
    assert "a" not in c


# --------------------------------------------------------------------------
# Stats contract (AC-8 / AC-20..AC-24)
# --------------------------------------------------------------------------
def test_get_hit_increments_hits_only(clock: FakeClock) -> None:
    c = LRUCache(3, clock=clock)
    c.put("a", 1)
    before = c.stats()
    c.get("a")
    after = c.stats()
    assert after["hits"] == before["hits"] + 1
    assert after["misses"] == before["misses"]


def test_get_miss_increments_misses_only(clock: FakeClock) -> None:
    c = LRUCache(3, clock=clock)
    before = c.stats()
    c.get("absent")
    after = c.stats()
    assert after["misses"] == before["misses"] + 1
    assert after["hits"] == before["hits"]


def test_put_peek_len_contains_never_touch_hitmiss(clock: FakeClock) -> None:
    c = LRUCache(3, ttl=5, clock=clock)
    c.put("p", 1)
    before = c.stats()
    c.put("q", 2)
    _ = c.peek("p")
    _ = "p" in c
    _ = len(c)
    after = c.stats()
    assert before["hits"] == after["hits"]
    assert before["misses"] == after["misses"]


def test_eviction_counter_only_on_capacity_removal(clock: FakeClock) -> None:
    c = LRUCache(2, ttl=None, clock=clock)
    c.put("a", 1)
    c.put("b", 2)
    assert c.stats()["evictions"] == 0
    c.put("c", 3)  # capacity eviction
    assert c.stats()["evictions"] == 1


def test_stats_snapshot_is_fresh_and_isolated(clock: FakeClock) -> None:
    c = LRUCache(2, clock=clock)
    c.put("a", 1)
    c.get("a")
    snap = c.stats()
    snap["hits"] = 9999
    snap["evictions"] = 4242
    assert c.stats()["hits"] != 9999
    assert c.stats()["evictions"] != 4242
    assert c.stats() is not c.stats()  # a fresh dict each call


def test_stats_counters_are_nonnegative_ints(clock: FakeClock) -> None:
    c = LRUCache(2, clock=clock)
    c.put("a", 1)
    c.get("a")
    c.get("missing")
    for v in c.stats().values():
        assert isinstance(v, int) and not isinstance(v, bool)
        assert v >= 0


# --------------------------------------------------------------------------
# TTL: liveness, boundary, insertion-origin (AC-10 / AC-11 / AC-13)
# --------------------------------------------------------------------------
def test_live_before_deadline(clock: FakeClock) -> None:
    clock.t = 1000.0
    c = LRUCache(2, ttl=10, clock=clock)
    c.put("a", 1)
    clock.t = 1005.0  # before deadline 1010
    assert c.get("a") == 1
    assert len(c) == 1
    assert "a" in c
    assert c.peek("a") == 1


def test_deadline_is_exclusive(clock: FakeClock) -> None:
    # Live at deadline-eps, gone AT the deadline (now >= deadline => expired).
    clock.t = 0.0
    c = LRUCache(4, ttl=10, clock=clock)
    c.put("k", 9)
    clock.t = 9.999
    assert c.get("k") == 9
    clock.t = 10.0  # == deadline
    assert c.get("k", "X") == "X"
    assert c.peek("k", "X") == "X"
    assert ("k" in c) is False
    assert len(c) == 0


def test_ttl_none_never_expires_after_huge_jump(clock: FakeClock) -> None:
    clock.t = 0.0
    c = LRUCache(2, ttl=None, clock=clock)
    c.put("n", 7)
    clock.t = 10**9
    assert c.get("n") == 7
    assert len(c) == 1
    assert "n" in c


def test_16A_update_restamps_ttl_window(clock: FakeClock) -> None:
    """spec 1.6(A): a put (update) re-stamps a fresh insertion-TTL window."""
    clock.t = 0.0
    c = LRUCache(3, ttl=10, clock=clock)
    c.put("u", 1)  # deadline 10
    clock.t = 9.0
    c.put("u", 2)  # re-stamp: new deadline 19
    clock.t = 15.0  # past old deadline 10, before new 19
    assert c.get("u") == 2  # still live thanks to re-stamp


def test_16A_reads_do_not_extend_ttl(clock: FakeClock) -> None:
    """spec 1.6(A): reads (get) never extend the insertion-TTL window."""
    clock.t = 0.0
    c = LRUCache(3, ttl=10, clock=clock)
    c.put("r", 1)  # deadline 10
    clock.t = 5.0
    c.get("r")
    c.get("r")
    clock.t = 10.0  # original deadline regardless of the intervening reads
    assert c.get("r", "X") == "X"


# --------------------------------------------------------------------------
# TTL=0 immediate expiry (AC-12, spec 1.6(B))
# --------------------------------------------------------------------------
def test_16B_ttl_zero_immediate_expiry_static_clock(clock: FakeClock) -> None:
    """spec 1.6(B): ttl=0 => entry gone immediately, even with a static clock.

    The clock never advances here, proving ttl=0 is *immediate expiry*, not
    the "no expiry" reading.
    """
    clock.t = 500.0
    c = LRUCache(3, ttl=0, clock=clock)
    c.put("z", 42)  # must not raise
    assert c.get("z", "X") == "X"
    assert c.peek("z", "X") == "X"
    assert ("z" in c) is False
    assert len(c) == 0
    # Clock still static -> still gone (not merely "not yet expired").
    assert c.get("z", "X") == "X"


def test_16B_ttl_zero_miss_not_eviction(clock: FakeClock) -> None:
    c = LRUCache(2, ttl=0, clock=clock)
    c.put("a", 1)
    assert c.get("a") is None
    assert c.stats()["misses"] >= 1
    assert c.stats()["evictions"] == 0


# --------------------------------------------------------------------------
# Expiry is a miss, not an eviction (AC-22)
# --------------------------------------------------------------------------
def test_expiry_counts_as_miss_not_eviction(clock: FakeClock) -> None:
    clock.t = 0.0
    c = LRUCache(3, ttl=5, clock=clock)
    c.put("m", 1)
    clock.t = 5.0
    _ = c.get("m", "X")
    st = c.stats()
    assert st["misses"] == 1
    assert st["evictions"] == 0


def test_peek_in_len_dont_touch_stats_on_expiry(clock: FakeClock) -> None:
    clock.t = 0.0
    c = LRUCache(3, ttl=5, clock=clock)
    c.put("p", 1)
    clock.t = 5.0  # expired
    before = c.stats()
    _ = c.peek("p", "X")
    _ = "p" in c
    _ = len(c)
    after = c.stats()
    assert before == after


def test_len_excludes_expired_ghosts(clock: FakeClock) -> None:
    clock.t = 0.0
    c = LRUCache(3, ttl=10, clock=clock)
    c.put("a", 1)
    c.put("b", 2)
    clock.t = 100.0  # both expired
    assert len(c) == 0


# --------------------------------------------------------------------------
# Default returns & stored-None disambiguation (AC-17 / AC-18)
# --------------------------------------------------------------------------
def test_get_and_peek_return_default_on_miss(clock: FakeClock) -> None:
    c = LRUCache(2, clock=clock)
    assert c.get("nope", "DEF") == "DEF"
    assert c.peek("nope", "DEF") == "DEF"


def test_stored_none_value_disambiguation(clock: FakeClock) -> None:
    clock.t = 0.0
    c = LRUCache(3, ttl=10, clock=clock)
    c.put("none", None)
    assert "none" in c  # present while live
    assert c.get("none", "DEF") is None  # live -> real None, not default
    clock.t = 10.0
    assert ("none" in c) is False  # expired -> absent
    assert c.get("none", "DEF") == "DEF"


def test_none_key_supported(clock: FakeClock) -> None:
    c = LRUCache(3, clock=clock)
    c.put(None, 7)
    assert c.get(None) == 7
    assert None in c


# --------------------------------------------------------------------------
# Instance isolation (AC-26)
# --------------------------------------------------------------------------
def test_two_instances_share_no_state(clock: FakeClock) -> None:
    a = LRUCache(2, clock=clock)
    b = LRUCache(2, clock=clock)
    a.put("a", 1)
    assert "a" not in b
    assert b.stats()["hits"] == 0
    assert b.stats()["evictions"] == 0


# --------------------------------------------------------------------------
# CRUX (AC-27): O(1) len stays accurate under recency reordering
# --------------------------------------------------------------------------
def test_crux_len_accurate_with_reordered_recency(clock: FakeClock) -> None:
    clock.t = 0.0
    c = LRUCache(1000, ttl=10, clock=clock)
    c.put("A", 1)  # dl 10
    c.put("B", 2)  # dl 10
    c.put("C", 3)  # dl 10
    clock.t = 3.0
    c.put("A", 11)  # re-stamp -> dl 13
    c.put("B", 22)  # re-stamp -> dl 13
    c.get("C")  # C still dl 10, but now most-recently-used (recency scrambled)
    clock.t = 10.0  # C expires (dl 10 <= 10); A, B live (dl 13)
    assert len(c) == 2  # excludes expired despite recency reorder
    assert ("C" in c) is False
    assert c.get("A") == 11
    assert c.get("B") == 22


# --------------------------------------------------------------------------
# Reference oracle + randomized differential/fuzz tests
# --------------------------------------------------------------------------
class _RefLRU:
    """Dead-simple ground-truth LRU (no laziness), used only as a test oracle.

    Mirrors slot_2/approach_1 semantics: OrderedDict recency, left-end LRU
    victim, insertion-TTL, expiry != eviction. Kept inline here (NOT shipped
    in ``solution/``) purely for the differential test.
    """

    def __init__(self, capacity: int, ttl: float | None, clock: Any) -> None:
        self.cap = capacity
        self.ttl = ttl
        self.clock = clock
        self.data: OrderedDict[Any, tuple[Any, float | None]] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def _expired(self, exp: float | None) -> bool:
        return exp is not None and self.clock() >= exp

    def _stamp(self) -> float | None:
        return None if self.ttl is None else self.clock() + self.ttl

    def get(self, key: Any, default: Any = None) -> Any:
        if key in self.data:
            _v, exp = self.data[key]
            if self._expired(exp):
                del self.data[key]
                self.misses += 1
                return default
            self.data.move_to_end(key)
            self.hits += 1
            return self.data[key][0]
        self.misses += 1
        return default

    def put(self, key: Any, value: Any) -> None:
        if key in self.data and not self._expired(self.data[key][1]):
            self.data[key] = (value, self._stamp())
            self.data.move_to_end(key)
            return
        if key in self.data:
            del self.data[key]  # expired ghost, drop without counting eviction
        if len(self.data) >= self.cap:
            self.data.popitem(last=False)
            self.evictions += 1
        self.data[key] = (value, self._stamp())

    def peek(self, key: Any, default: Any = None) -> Any:
        if key in self.data:
            _v, exp = self.data[key]
            if self._expired(exp):
                del self.data[key]
                return default
            return self.data[key][0]
        return default

    def __contains__(self, key: Any) -> bool:
        if key in self.data:
            if self._expired(self.data[key][1]):
                del self.data[key]
                return False
            return True
        return False

    def __len__(self) -> int:
        expired = [k for k, (_v, exp) in self.data.items() if self._expired(exp)]
        for k in expired:
            del self.data[k]
        return len(self.data)

    def stats(self) -> dict[str, int]:
        return {"hits": self.hits, "misses": self.misses, "evictions": self.evictions}


@pytest.mark.parametrize("seed", [0, 1, 7, 1234, 99999])
def test_fuzz_len_matches_live_contains(seed: int) -> None:
    """len() must equal the number of keys reported live by 'in' at every step.

    This is the invariant that broke slot_1/approach_2 (recency vs deadline
    order). Time is advanced only through the fake clock.
    """
    rng = random.Random(seed)
    cap = 8
    now = [0.0]
    c = LRUCache(cap, ttl=5, clock=lambda: now[0])
    keys = [f"k{i}" for i in range(20)]

    for _ in range(2000):
        op = rng.random()
        k = rng.choice(keys)
        if op < 0.35:
            c.put(k, rng.randint(0, 999))
        elif op < 0.55:
            c.get(k)
        elif op < 0.70:
            c.peek(k)
        elif op < 0.82:
            _ = k in c
        elif op < 0.90:
            _ = len(c)
        else:
            now[0] += rng.choice([0, 1, 2, 3, 6])

        n_len = len(c)
        n_contains = sum(1 for key in keys if key in c)
        assert n_len == n_contains, f"len={n_len} vs contains-live={n_contains}"
        assert n_len <= cap


@pytest.mark.parametrize("seed", [0, 1, 1234])
def test_differential_against_reference_oracle(seed: int) -> None:
    """Randomized differential test vs an independent reference LRU.

    Asserts value agreement, victim identity (via membership), len, and the
    exact hit/miss/eviction counters over a long random op sequence.
    """
    rng = random.Random(seed)
    cap = 5
    now = [1.0]
    clk = lambda: now[0]
    cache = LRUCache(cap, ttl=None, clock=clk)
    ref = _RefLRU(cap, ttl=None, clock=clk)
    keyspace = list(range(8))
    prev = (0, 0, 0)

    for _ in range(4000):
        op = rng.random()
        k = rng.choice(keyspace)
        if op < 0.45:
            assert cache.get(k) == ref.get(k)
        elif op < 0.85:
            cache.put(k, k * 10)
            ref.put(k, k * 10)
        elif op < 0.93:
            assert cache.peek(k) == ref.peek(k)
        else:
            assert (k in cache) == (k in ref)

        assert len(cache) == len(ref)
        assert len(cache) <= cap
        st = cache.stats()
        cur = (st["hits"], st["misses"], st["evictions"])
        assert all(
            isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in cur
        )
        assert cur[0] >= prev[0] and cur[1] >= prev[1] and cur[2] >= prev[2]
        prev = cur

    assert cache.stats() == ref.stats()
