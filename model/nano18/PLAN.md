# Nano 1.8 public transfer experiment

Freeze this comparison before running the candidate. Keep all existing models
and the default available. The baseline is 1.7-bridge, the best retained
1.7 experiment. Use raw Axiom 65M and 156M and raw Qwen3.5-4B 4-bit as
controls. Never use Qwen or another external teacher to train Axiom.

## Primary and secondary outcomes

- Primary transfer test on previously unused public examples. Freeze their
  source hashes, eligible subsets and IDs without seeing model outcomes.
  Score the original first answer only. Report counts by suite and a
  two-sided exact paired sign test against 1.7-bridge. Require p < 0.05,
  at least ten percentage points of absolute improvement and net gains
  in two suites. Report the additional code sample separately if its
  grading protocol differs. Do not claim full leaderboard results.
- On the original seven-suite 70-question regression packet require at least
  ten additional successes, p < 0.05 and gains in two or more suites.
  Keep all existing prompts, tests, format requirements and decoding limits.
- Require zero lost 1.7-bridge successes over the full 2,246 prior cases
  including the original public sample, and 1,792 familiar development turns.
  Report any losses on new questions too. No automatic promotion, even if
  all gates pass. Keep the larger pretraining campaign on hold.
- Use greedy decoding, 2,048 context and 384 generated tokens. Collect raw
  answers before grading. Reuse hashed first answers only for identical
  frozen controls or demonstrably unchanged fallback paths. Record each route.
  Never select a response using the grader. Inspect skips and interface
  compliance separately from semantic correctness.

## Training and attribution

Train the generator's final transformer blocks with response-only loss
on verified Python functions, schema-grounded calls, evidence reading,
instruction constraints and old-skill replay. Train separate constrained
readers with tested examples. Reject overlap with reserved prompts,
including normalized numeric forms and shared 12-word runs. Use only
development and familiar examples for pre-freeze decisions. Record all
trial weights and training budgets. No tuning after public scores.

Evaluate both the unrestricted adapted generator and the integrated
model, and compare the generator to the frozen original language model.
Preserve the original path outside supported requests. Quantify how many
answers and gains come from the generator and each structured reader.
Never count a constraint-only pass as proof of content quality.
