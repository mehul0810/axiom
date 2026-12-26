# Nano 1.7 recovery experiment

The initial frozen trial at 35a8069 got 16/160 versus 10/160 for
1.6. No gains in reading, state or semantic reasoning. Keep that candidate,
its controls and its failed result intact. The first packet now counts
only as history. No gradients, supervision, rule extraction or example
selection from either packet.

Test a separate inference architecture using the same verified 1.7 weights.
When previous structured readers defer, allow open vocabulary connections
between named entities, semantic decisions grounded in the input and an
extractive fallback using Nano 1.4's frozen neural head. Gate new decisions
before generating text. Preserve earlier structured actions. Exclude
the old 1.4 arithmetic and typed outputs. Run both practice policies.
No new training. The additional weights are from Axiom alone.

Freeze another 160 independently authored questions with the same four
categories and 80 paired contrasts. Require the same thresholds as the
[first plan](../nano17/PLAN.md), both on this new set against 1.6 and for
all 2,086 historical cases including the first packet. Count losses against
the first 1.7 trial separately. Retest 1,792 familiar turns. Use greedy
first responses, context 2,048 and 384 generated tokens. Preserve all ten
controls and compare both initial 1.7 policies. On earlier cases identical
frozen fallback outputs may be reused only after checking their hashes and
the identical input protocol. Report complete pair effects of adaptive
practice separately. No reselection, replacement packet or retuning.
This single recovery trial is exploratory. Keep the existing defaults.
