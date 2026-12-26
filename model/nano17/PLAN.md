# Nano 1.7 experiment

Keep Nano 1.6 fixed as the reference. Measure the combined system, including
constrained decoding. Its pretrained language generator stays frozen. Preserve
the earlier installations, the default and the original benchmark harness.
No external teachers, benchmark data or model-generated answers in training.
Use protected prompts only for overlap rejection.

## Learning

Train an evidence reader on checked, paired scenes. For quantitative events,
compare a uniform and an adaptive curriculum with identical initialization,
rounds, replay, supervised actions and update budget. Each round use current
mistakes to choose which distinctions to practice, generate new contexts and
verify the printed evidence and labels before updating. Record the cost of
selection and a vocabulary-coverage baseline on development. Repeat with
three seeds. Select on development correct minus twice wrong, ties favor
uniform. Package the first seed, regardless of which seed scores best.
Use one frozen comparison on unseen data. Report failed trials. No retuning
on independent results.

## Acceptance

- Freeze 160 independently authored English questions in 80 adjacent
  answer-changing pairs. Have another reader solve them without keys.
  Use four equally sized categories of linked reading, state, inventory
  and semantic reasoning. Save greedy first responses before grading, with
  2,048 context and 384 output tokens. Compare raw Axiom 65M and 156M,
  Nano 1.0 through 1.6 and raw Qwen3.5-4B 4-bit. Reuse audited prior
  controls on the 1,926 earlier questions.
- Require at least 24 more correct answers and ten more complete pairs
  over 1.6, net pair gains in at least two categories and two-sided exact
  paired sign p < 0.05 for complete pairs. Report the three non-inventory
  categories separately. Require zero lost successes versus 1.6 on fresh,
  historical and all 1,792 familiar development turns. Track the union
  including the rejected 1.4 separately.
- Measure the adaptive contribution with only the event weights changed.
  Report wins, losses and exact paired test on complete fresh pairs.
  Count it as significant only at p < 0.05 in favor of adaptive. Report
  the 48 earlier independently written inventory diagnostics separately.
  Development results and gains over 1.6 cannot establish an RSI benefit.
- Report 400 broad and 70 public questions separately as regression tests,
  with per-suite failure analysis. Require full earlier union retention,
  at least 48/160 new, 120/400 broad and 7/70 public before considering
  scale-up. No automatic promotion or larger training campaign.
