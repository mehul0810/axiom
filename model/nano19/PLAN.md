# Nano 1.9 experiment

Improve the unrestricted language model and check the integrated model for
losses. Keep 1.8-guarded and every earlier option installed. No automatic
promotion, no release and no change to the default.

## Freeze before inference

- Continue from the exact Nano 1.8 generator, updating all 65M parameters.
  Use response-only supervision on verified training examples. Require
  checked code behavior, independently derived arithmetic answers and
  replay of earlier skills. No Qwen labels, outputs from evaluations,
  downloaded benchmark training data or generated model answers.
- Screen against all protected prompts including the two new 1.8 packets,
  the 1.8 reading pairs, and an independent 48-item assessment. Keep
  inference and training independent of answer keys. Allow checkpoint
  selection only by internal development measurements. Keep every epoch.
- Use greedy first answers with a 2,048-token context and 384 output tokens.
  Compare **Nano 1.8-guarded, Nano 1.9, raw Qwen3.5-4B 4-bit** with the
  same public prompts and graders on the same three public samples.
  Keep 57 public questions, 16 additional Python functions, and the
  70-question seven-suite sample separate. All three are now regressions.
  Count executable code only when the required tests pass.
- Measure both unrestricted language generators separately. Record new
  correct answers, losses and exact paired comparisons. Give no credit
  for syntax alone. Separate any reader contribution from base generation.
- Freeze a new independently written 48-question test of 24 answer-changing
  pairs covering sequential reasoning, code reading and code writing.
  Report complete pairs as well as individual passes. Treat this as
  a small transfer check. Do not train on the results.
- Reject a candidate for general use if the integrated model loses any
  1.8-guarded success across all 2,246 historical questions, the other
  57 + 16 public cases, the 24 reading questions or the 1,792 familiar
  development turns. Compare changed outputs directly, reuse a frozen
  answer only where the old path is unchanged, and record deferrals.
  Retain failed experiments separately. Require a net gain on both
  new full pairs and individual answers for a transfer improvement.
  No tuning against public answers after evaluation.
