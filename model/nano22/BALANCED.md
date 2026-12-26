# Nano 2.2 balanced experiment

## Decisions before training

Start from the verified 2.1 weights. Keep the earlier pilot, CLI and all
installed models intact. Fit two independent research checkpoints. Repeat
the original control and compare it with verified instruction pairs and
Python pairs compatible with the existing code validator. Use exactly
the same earlier-skill rehearsal in both arms. No Qwen or other generated
model labels. Use the previous evaluation packets only for exclusion
and regression checks. Collect new 2.1 and raw Qwen first answers before
any training.

Every optimizer step averages 1,216 labeled predictions across padded
microbatches. Count 576 Python, 256 instruction and 384 rehearsal labels
per step including stop tokens. Take 128 steps at the same learning rates
in both arms. Split masks across step boundaries with the full causal
prefix. Check every target exactly once. Never clip or update per
microbatch. The comparison measures the whole curriculum change and
cannot isolate the effects of individual families or example lengths.

Require every selected Python reference to pass the unchanged 2.1
validator. Reuse only the pinned, execution-verified control. Independently
check new instructions against the prompt. Verify every proposed new
function on ten inputs in the existing isolated interpreter. Keep both
sides of each contrast together in the corpus. Reject overlaps with
protected prompts and changed source, data or parent hashes before fitting.

## Evaluation

Compare the 2.1 and 2.2 raw generators, the repeat control and integrated
2.1 and 2.2. The integrated experiment may use a clause decoder fitted
only on selected training pairs to assemble known operations for the
existing Python header route. Otherwise that route uses the new generator
with the prompt declaration counted against the budget and unchanged
validation. Preserve the remaining 2.1 routes. Report these separately
from unassisted generation. Record how often the specialist is used.

Pin first answers before scoring. Greedy first attempts have 2,048 context
tokens and at most 384 generated tokens. Use the existing public samples
and previous transfers with their archived 2.1 and raw Qwen comparisons.
Add 40 new independent tasks in 20 pairs. Include 120 development requests
per skill and measure individual earlier successes across 1,792 familiar
and 384 earlier development tasks. Keep the raw and integrated losses
separate. Do not choose checkpoints or tune on the evaluation results.

Require over 40% on the 143 public questions, at least 10 of 40 new tasks,
at least 30 of 120 executed development functions and no lost successes.
Require better fresh instructions, implementations and complete pairs
than the parent and repeat control before expansion. A positive result
still needs independent confirmation. Do not install or promote a failed
candidate.
