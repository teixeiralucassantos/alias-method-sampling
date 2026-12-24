"""Vose's alias method - built from scratch - sampling from a
discrete probability distribution with `n` outcomes in O(1) per
sample, after an O(n) preprocessing step, rather than the O(log n)
a sorted-cumulative-distribution binary search would take per
sample (or O(n) for a naive linear scan).

## The two-table trick

The method builds two parallel tables of size `n`: `probability[i]`
and `alias[i]`. To sample, pick a uniformly random index `i` in
`0..n-1` and flip a biased coin with probability `probability[i]`:
on heads, return outcome `i`; on tails, return outcome `alias[i]`.
Both steps are O(1), and this always-exactly-two-outcomes-per-slot
structure is what makes it possible at all - the key insight is
that *any* discrete distribution over `n` outcomes can be
rewritten as a uniform choice among `n` slots, each itself a
two-outcome (Bernoulli) choice between its own outcome and at most
one "alias" outcome borrowed from elsewhere.

## Building the tables (Vose's version)

Scale every probability by `n` (so the average is exactly 1), then
partition outcomes into a **small** worklist (scaled probability
< 1) and a **large** worklist (scaled probability >= 1). Repeatedly
pop one small and one large outcome: the small one's slot is
filled with its own scaled probability and the large outcome as
its alias (since the slot needs `1 - probability[small]` more
mass, borrowed from the large outcome); the large outcome's
remaining probability is reduced by that borrowed amount and it's
reclassified as small or large accordingly. This terminates in
O(n) total work since each iteration fully resolves one small
outcome's slot.
"""

from __future__ import annotations

import random

__all__ = ["AliasMethodSampler"]


class AliasMethodSampler:
    """Samples outcome indices `0..n-1` according to the given
    (not necessarily normalized) `weights`, in O(1) per sample
    after O(n) preprocessing."""

    def __init__(self, weights: list[float]) -> None:
        if not weights:
            raise ValueError("at least one weight is required")
        if any(w < 0 for w in weights):
            raise ValueError("weights must be non-negative")
        total = sum(weights)
        if total <= 0:
            raise ValueError("at least one weight must be positive")

        n = len(weights)
        scaled = [w * n / total for w in weights]

        self._probability = [0.0] * n
        self._alias = [0] * n

        small = [i for i, p in enumerate(scaled) if p < 1.0]
        large = [i for i, p in enumerate(scaled) if p >= 1.0]

        while small and large:
            small_index = small.pop()
            large_index = large.pop()

            self._probability[small_index] = scaled[small_index]
            self._alias[small_index] = large_index

            scaled[large_index] = scaled[large_index] + scaled[small_index] - 1.0
            if scaled[large_index] < 1.0:
                small.append(large_index)
            else:
                large.append(large_index)

        for leftover in large:
            self._probability[leftover] = 1.0
        for leftover in small:
            self._probability[leftover] = 1.0

        self._n = n

    def sample(self, rng: "random.Random | None" = None) -> int:
        """Returns a random outcome index, in O(1)."""
        generator = rng if rng is not None else random
        index = generator.randrange(self._n)
        if generator.random() < self._probability[index]:
            return index
        return self._alias[index]
