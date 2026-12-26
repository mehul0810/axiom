# Nano 1.1 results at 100M targets

**Hold further training.** The [scale criteria](PLAN.md) required seven
public passes. Nano 1.1 had none. The 480-case comparison shows improvement
on short answers, but the model remains unsuitable for routine use.

## Candidate and controls

The final local export has 65,389,057 parameters. Training completed 49,907
updates with 100,001,849 targets on Apple Silicon with MLX 0.33.0. The
[training manifest](experiment.json) fixes the mixture and array digests.
The trainer resumed from step 25 and later continued in memory after an
overnight suspension. Elapsed time in metadata includes paused time.

- Export SHA-256 is `7d4753bc4fc4f6843e8011abe90adf059107ab508f8494137016014e324f4925`.
- The [five-model comparison](../../evals/PUBLIC.md) reused four SHA-pinned
  historical results on the original public and regression packets. All five
  ran fresh on the independent 480 cases. Models received identical ordered
  prompts with greedy decoding, a 2,048-token context and a 384-token cap.
- The four Python examples seen during packet integration were replaced
  before freezing. One candidate math record was excluded by overlap screening.
  These checks do not establish that the original outside models never saw
  similar tasks. Treat this packet as regression material for future work.
- The local reports under `local/public/nano11-*.json` include untrusted
  answers. Keep them private. The gate verified counts, prompt identities,
  token budgets and transfer grades. Six selected Nano responses reproduced
  exactly in the independent CLI invocation, two per packet.

| Raw model | Public pilot /21 | Additions /49 | Public total /70 | Regression /48 | Fresh /480 |
|---|---:|---:|---:|---:|---:|
| Axiom 65M | 0 | 0 | 0 | 0 | 0 |
| Axiom 156M | 0 | 0 | 0 | 0 | 0 |
| Nano 1.0 | 0 | 0 | 0 | 0 | 1 |
| Nano 1.1 | 0 | 0 | 0 | 1 | 16 |
| Qwen3.5-4B 4-bit | 12 | 26 | 38 | 30 | 365 |

These are selected local tasks. The public results are not leaderboard scores.

| Fresh category, 60 each | Nano 1.0 | Nano 1.1 | Raw Qwen |
|---|---:|---:|---:|
| Python | 1 | 5 | 46 |
| PHP | 0 | 1 | 49 |
| JavaScript | 0 | 4 | 41 |
| Math | 0 | 4 | 52 |
| Reasoning | 0 | 2 | 45 |
| JSON | 0 | 0 | 46 |
| Tools | 0 | 0 | 35 |
| Instructions | 0 | 0 | 51 |

There were 16 gains and one loss (blind11-python-57) relative to Nano 1.0,
with five categories improving. The prespecified paired sign test gives
p = 0.000275. Cases share wording patterns, so this figure is descriptive
for this packet. An exploratory check randomly reassigned replies to prompts
within each category 10,000 times using NumPy's default generator seeded
1101. Expected matches under reassignment were 3.88, with a central 95%
range of 1 to 8. This control tests reply alignment, not general reasoning.

## Failure analysis

Mean loss on 1,024 familiar development records went from 9.793 at
initialization to 3.677, 2.081, 0.855 and 0.807 at the four boundaries.
Educational text loss improved to 4.342 at 25M but ended at 5.053.
Retrieval loss fell to 0.550. On public RepoQA, none of ten answers was
a name from the prompt. Six replies began with the training prefix
`compute_`. This suggests memorization of the generator's naming convention.
Schema loss reached 0.001, yet the model failed all fresh JSON and tool cases.

The candidate reached the output cap on five public, four regression
and twenty fresh prompts. No replies were empty. A separate source-blind
CLI reviewer observed correct arithmetic and ordering, invalid JSON and
an incorrect Python output prediction. Keep the application defaults unchanged.

For the next small controlled study, hold out entire generators, identifier
styles and real source repositories before training. Compare prompt-grounded
copying and typed output validity on those development splits. Require
progress there before spending more tokens on this mixture.
