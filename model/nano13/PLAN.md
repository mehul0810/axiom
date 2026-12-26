# Nano 1.3 experiment contract

[1.2](../nano12/RESULTS.md) retained the parent's correct replies but
solved only two complete new pairs. The next trial targets evidence binding
and typed output. Protect earlier behavior by freezing all of 1.2, including
its copy predictions. Train an additional output layer on verified, matched
examples and non-extractive rehearsal. Its only input at inference is the
prompt. No application routing, retrieval, tool calls, answer repair,
Qwen training data or evaluation-derived training labels.

Before the optimizer starts, reserve the new packet, earlier benchmarks
and separate development examples. Screen exact normalized prompt matches
and contiguous 12-word overlap. On each positive training pair require
a different answer when the evidence or query changes. No training or
selection on test answers. Keep the original training budget expansion on
hold. Development can guide design before the final candidate is fixed.

## Acceptance

1. Freeze one candidate before grading. Use first responses on an independently
   written 160-task set with 80 adjacent pairs spanning eight categories.
   Both answers must pass for the pair to pass. A pair is the unit of analysis.
2. Require at least 16 additional cases and eight additional complete pairs
   compared with 1.2, across at least two improved categories. Check an exact
   two-sided paired sign test on changed pair outcomes at 0.05. Report the
   individual losses separately. Results are descriptive for this packet.
3. Require **no lost 1.2 successes** across the earlier 886 cases. Audit
   individual IDs and original parameters. Report results separately for
   the original public sample, earlier unseen sets and the new scenarios.
4. Include raw Axiom pilots, Nano 1.0, 1.1, 1.2 and raw Qwen. Use greedy
   inference, a shared 2,048-token context and a 384-token output cap.
   Fresh prompts go to every model. Reuse only verified historical results
   on prior packets. Preserve the original defaults regardless of outcome.
