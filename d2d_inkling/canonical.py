"""Canonical ordering of the jointly relabeled Rx/Tx entities.

The 8 diagonal (Rx, Tx) pairs are placed into one canonical order computed
from whitelisted inputs only (rate weights plus event features). The SAME
permutation applies to the Rx and Tx axes, so under any joint relabeling
``sigma`` of the pairs the canonical arrays are byte-identical to the ones
computed on the unlabeled inputs — except inside proven swap groups, whose
members have byte-identical complete inputs and are forced to share one
representative beam by the integrated model.

Ordering rules (deterministic, equivariant):
  1. rate weight DESCENDING (float64 compare);
  2. among equal weights, the direct-link causal history: newest direct
     strength (float64, -inf when unobserved) DESCENDING, then the number of
     usable direct observations DESCENDING, then the direct link's event
     bytes ``events[o, o].tobytes()`` (deterministic total-order backstop;
     unobserved direct links compare by their all-zero bytes);
  3. remaining ties: one round of lexicographic refinement over each
     entity's COMPLETE allowed input — the sorted multiset of
     (neighbour key, link bytes) pairs over its row and its column;
  4. candidates with identical refinement keys form swap groups only when a
     direct joint-swap test proves their complete inputs byte-identical.
"""
import struct

import numpy as np

from .schema import STRENGTH


def _link_bytes(events: np.ndarray, r: int, j: int) -> bytes:
    """Deterministic byte fingerprint of one link's [K, 39] event block."""
    return np.ascontiguousarray(events[r, j]).tobytes()


def _serialize_key(weight: float, strength: float, count: int, direct: bytes) -> bytes:
    """Fixed-width byte serialization of a stage-2 entity key."""
    return (struct.pack(">d", float(weight)) + struct.pack(">d", float(strength))
            + struct.pack(">q", int(count)) + direct)


def _refinement_key(o: int, cur_key: list, events: np.ndarray, direct: bytes) -> bytes:
    """Multiset key over entity o's complete allowed input (one round).

    Sorting the (neighbour key, link bytes) pairs makes the key invariant to
    how the neighbours are indexed, hence equivariant under joint relabeling.
    """
    n = events.shape[0]
    rows = sorted((cur_key[j], _link_bytes(events, o, j)) for j in range(n))
    cols = sorted((cur_key[r], _link_bytes(events, r, o)) for r in range(n))
    return direct + b"".join(key + block for key, block in rows + cols)


def _swap_identical(events: np.ndarray, valid: np.ndarray, has_prev: np.ndarray,
                    observed: np.ndarray, a: int, b: int) -> bool:
    """Whether jointly swapping rows/cols a<->b leaves the arrays byte-identical."""
    idx = np.arange(events.shape[0])
    idx[a], idx[b] = idx[b], idx[a]
    return (np.array_equal(events[idx][:, idx], events)
            and np.array_equal(valid[idx][:, idx], valid)
            and np.array_equal(has_prev[idx][:, idx], has_prev)
            and np.array_equal(observed[idx][:, idx], observed))


def _swappable(events: np.ndarray, valid: np.ndarray, has_prev: np.ndarray,
               observed: np.ndarray, members: list) -> bool:
    """Joint-swap invariance of a whole candidate group.

    Adjacent transpositions of the member list generate every internal
    permutation, so checking those is equivalent to checking all of them.
    """
    return all(_swap_identical(events, valid, has_prev, observed, a, b)
               for a, b in zip(members, members[1:]))


def _greedy_groups(events: np.ndarray, valid: np.ndarray, has_prev: np.ndarray,
                   observed: np.ndarray, candidates: list) -> list:
    """Maximal jointly-swappable groups over tied candidates, built greedily."""
    groups, current = [], []
    for o in candidates:
        if current and _swappable(events, valid, has_prev, observed, current + [o]):
            current.append(o)
        else:
            if current:
                groups.append(current)
            current = [o]
    if current:
        groups.append(current)
    return groups


def compute_canonical_order(weights: np.ndarray, events: np.ndarray, valid: np.ndarray,
                            has_prev: np.ndarray, observed: np.ndarray
                            ) -> tuple[np.ndarray, tuple]:
    """Return (order int64[N], swap_groups tuple of tuples of canonical slots).

    ``order[i]`` is the original index placed at canonical slot ``i``; the same
    permutation applies to the Rx and Tx axes. Computed from allowed inputs
    only (weights + event features). ``swap_groups`` lists canonical slots
    whose complete allowed inputs are byte-identical under joint swaps.
    """
    events = np.asarray(events)
    valid = np.asarray(valid)
    has_prev = np.asarray(has_prev)
    observed = np.asarray(observed)
    n = len(weights)
    w = np.asarray(weights, dtype=np.float64)
    direct = [_link_bytes(events, o, o) for o in range(n)]
    strength = np.full(n, -np.inf)
    counts = np.zeros(n, dtype=np.int64)
    for o in range(n):
        if valid[o, o, 0]:
            strength[o] = float(np.float64(events[o, o, 0, STRENGTH]))
        counts[o] = int(valid[o, o].sum())
    key = [(-float(w[o]), -float(strength[o]), -int(counts[o]), direct[o]) for o in range(n)]
    cur_key = [_serialize_key(w[o], -float(strength[o]), -int(counts[o]), direct[o])
               for o in range(n)]
    ranked = sorted(range(n), key=lambda o: key[o])
    order: list = []
    groups: list = []
    start = 0
    while start < n:
        stop = start + 1
        while stop < n and key[ranked[stop]] == key[ranked[start]]:
            stop += 1
        block = list(ranked[start:stop])
        if len(block) > 1:
            key3 = {o: _refinement_key(o, cur_key, events, direct[o]) for o in block}
            block.sort(key=lambda o: key3[o])
            lo = 0
            while lo < len(block):
                hi = lo + 1
                while hi < len(block) and key3[block[hi]] == key3[block[lo]]:
                    hi += 1
                for group in _greedy_groups(events, valid, has_prev, observed, block[lo:hi]):
                    if len(group) > 1:
                        groups.append(group)
                    order.extend(sorted(group))
                lo = hi
        else:
            order.append(block[0])
        start = stop
    order_arr = np.asarray(order, dtype=np.int64)
    slot = np.empty(n, dtype=np.int64)
    slot[order_arr] = np.arange(n)
    swap_groups = tuple(sorted(tuple(sorted(int(slot[o]) for o in g)) for g in groups))
    return order_arr, swap_groups


def apply_order(events: np.ndarray, valid: np.ndarray, has_prev: np.ndarray,
                observed: np.ndarray, weights: np.ndarray, order: np.ndarray) -> tuple:
    """Permute raw arrays into canonical slots (same permutation on both axes)."""
    idx = np.asarray(order, dtype=np.int64)
    return (np.ascontiguousarray(events[idx][:, idx]),
            np.ascontiguousarray(valid[idx][:, idx]),
            np.ascontiguousarray(has_prev[idx][:, idx]),
            np.ascontiguousarray(observed[idx][:, idx]),
            np.ascontiguousarray(np.asarray(weights)[idx]))
