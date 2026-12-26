# Nano 1.6 experiment

Freeze the new evaluation independently of training. Keep all versions
installed and leave defaults unchanged. The reference is 1.5, including
its weaknesses. Track 1.3 separately as the earlier retention baseline.
Never use benchmark answers, Qwen, model-authored labels, web data or
external teachers for training. Allow protected prompts only as exclusions.

## Training and selection

- Train structured reasoning on verified operations, intermediate references,
  and evidence paths. Use the frozen 1.5 weights for fallback. Document any
  deterministic structure imposed on the decoder. No external executor
  or calculator at inference. Report the full system separately from its
  unchanged underlying language generator.
- Compare three bounded rounds of failure-directed training with uniform
  sampling on the same generated pool, initial state, seed, update budget
  and replay. The adaptive learner must choose practice using its current
  errors. Independent checks of the rendered facts, steps and final result
  own the labels. Keep source data and take no examples from evaluation.
  Record extra selection work. Use development only to select the better
  program learner by correct actions minus twice incorrect actions, with
  ties going to the fixed curriculum. Preserve both for analysis.
- Separately train a final language block on checked instruction and replay
  turns. Require improved exact development answers, no lost development
  answers and no losses on familiar turns to include it. Discard failed
  trials and retain the original decoder. Check all 1,792 familiar turns
  for the combined model. Freeze a single candidate before seeing grades.
  No further tuning on these tests.

## Acceptance

Use 240 new questions in 120 answer-changing pairs across six categories.
Measure the first response with greedy decoding, context 2,048 and
384 output tokens. Compare raw Axiom 65M and 156M, Nano 1.0 through 1.5,
and raw Qwen3.5-4B 4-bit. Save first answers before grading. Reuse audited
old controls for 1,686 earlier questions. Report the 400 broad and 70
public sample separately. Those are regression sets, not fresh benchmarks.

Require at least 24 net new answers and ten net new complete pairs over
1.5, net pair gains in two or more categories and a two-sided exact paired
sign test below 0.05. No lost correct answers versus 1.3 or 1.5 on either
historical or new cases and no familiar losses. Also track all 188 earlier
successes across 1.3–1.5 and report losses relative to 1.4, including on
the newer packets. For scale-up require full recovery of those 188, 72/240
new, 120/400 broad and 7/70 public. Report the category targets of 26/40
expressions, 12/40 order and 14/40 reading. A passing trial is still opt-in.

Measure the direct contribution of adaptive training on new questions by
substituting the fixed learner with all other components held constant.
Treat this single-seed comparison as exploratory. Neither an architecture
gain nor a development improvement establishes an RSI gain.
