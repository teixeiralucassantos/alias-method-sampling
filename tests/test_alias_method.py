import random

import pytest

from alias_method_sampling import AliasMethodSampler


class TestAliasMethodSampler:
    def test_rejects_empty_weights(self):
        with pytest.raises(ValueError):
            AliasMethodSampler([])

    def test_rejects_negative_weights(self):
        with pytest.raises(ValueError):
            AliasMethodSampler([-1, 2])

    def test_rejects_all_zero_weights(self):
        with pytest.raises(ValueError):
            AliasMethodSampler([0, 0])

    def test_a_single_outcome_always_samples_itself(self):
        sampler = AliasMethodSampler([5])
        rng = random.Random(1)
        assert all(sampler.sample(rng) == 0 for _ in range(100))

    def test_a_zero_weight_outcome_is_never_sampled(self):
        sampler = AliasMethodSampler([0, 10, 0, 10])
        rng = random.Random(1)
        results = {sampler.sample(rng) for _ in range(5000)}
        assert results == {1, 3}

    def test_equal_weights_sample_every_outcome(self):
        sampler = AliasMethodSampler([1, 1, 1, 1])
        rng = random.Random(1)
        results = {sampler.sample(rng) for _ in range(2000)}
        assert results == {0, 1, 2, 3}


class TestSampledFrequenciesMatchExpectedProbabilities:
    def test_many_weight_distributions_sample_at_the_right_frequencies(self):
        """The core correctness property: over many trials, the
        empirical frequency of each outcome must match its
        true probability (weight / total) within a generous
        statistical tolerance - across distributions with skewed,
        uniform, and zero-weight outcomes. This is exactly what
        would catch a bug in Vose's small/large worklist
        partitioning or the probability/alias table construction,
        since a subtly wrong table still samples *something*, just
        not at the right rate."""
        rng = random.Random(42)
        test_cases = [
            [1, 1, 1, 1],
            [10, 1, 1, 1],
            [1, 2, 3, 4, 5],
            [0, 5, 0, 5],
            [1, 1000],
        ]

        for weights in test_cases:
            sampler = AliasMethodSampler(weights)
            n = len(weights)
            total = sum(weights)
            expected = [w / total for w in weights]

            trials = 50000
            counts = [0] * n
            for _ in range(trials):
                counts[sampler.sample(rng)] += 1

            for i in range(n):
                observed = counts[i] / trials
                if expected[i] == 0:
                    assert observed < 0.01
                else:
                    assert abs(observed - expected[i]) < 0.03
