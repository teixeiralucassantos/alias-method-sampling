# alias-method-sampling

Vose's alias method - built entirely from scratch - sampling from
a discrete probability distribution with `n` outcomes in O(1) per
sample, after an O(n) preprocessing step.

## Decisions worth knowing

- **Two parallel tables of size `n`**: `probability[i]` and
  `alias[i]`. To sample, pick a uniformly random index `i` and
  flip a biased coin with probability `probability[i]`: on heads,
  return `i`; on tails, return `alias[i]`. Both steps are O(1).
- **Any discrete distribution can be rewritten as a uniform
  choice among `n` two-outcome (Bernoulli) slots** - the insight
  that makes O(1) sampling possible at all, instead of the O(log n)
  a sorted-cumulative-distribution binary search would need.
- **Building the tables**: scale every weight by `n / total` (so
  the average is exactly 1), partition into "small" (< 1) and
  "large" (>= 1) worklists, and repeatedly pair one small outcome
  with one large outcome - the small one's slot borrows just
  enough probability mass from the large one to reach 1, and the
  large outcome's remaining mass is reclassified. This resolves
  one slot per iteration, giving O(n) total construction time.

## Usage

```python
from alias_method_sampling import AliasMethodSampler

items = ["Common Sword", "Rare Shield", "Epic Staff", "Legendary Crown"]
sampler = AliasMethodSampler([700, 250, 45, 5])
sampler.sample()   # an index into items, at the given weighted rate
```

## Tests

`pytest` (7 tests) plus an end-to-end demo: a game loot-table
scenario with sharply skewed weights, and several weight
distributions (uniform, skewed, zero-weight outcomes) where
sampled frequencies over tens of thousands of trials are checked
against their expected probabilities within a statistical
tolerance.

- `test_many_weight_distributions_sample_at_the_right_frequencies`
  is the strongest available correctness check - confirming
  empirical sampling frequencies match true probabilities across
  several distributions, which is exactly what would catch a bug
  in the small/large worklist partitioning or the probability/alias
  table construction (a subtly wrong table still samples
  *something*, just not at the right rate).

## Known limitations

- Statistical tests use a generous tolerance and a fixed seed, so
  they are reproducible but are, like any statistical test, not an
  absolute proof of correctness for every possible input.
- Weights are not required to be normalized (summing to 1), but
  must be non-negative with at least one positive value.
