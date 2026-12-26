# Nano 2.5 experiment

Start from the independent language checkpoint retained through 2.3.
Keep the full 2.4 experiment intact and the installed model unchanged.
Use only original, independently reviewed passage families and checked
Axiom rehearsal. Reserve different authors and genres for development
and evaluation. Use Qwen only for comparison.

Freeze the 2.4 primary preview, raw 2.4, retained generator, separate
2.4 preservation policy and raw Qwen3.5-4B controls on two new sets of
20 pairs each before fitting. Keep reading separate from instructions
and Python. Use first answers and native formats under the previous
2,048 context and 384 output limit. Keep the same 143 public samples.

Compare a low-rank adapter and a full update on identical examples,
order, supervised tokens and optimizer steps. Anchor both to frozen
Nano probabilities on replay. Use development only to choose update
strength and model, preferring zero lost development successes on
earlier examples, then more exact new answers, then lower loss.
Compare both final training runs and the selected base separately.
No tuning on new evaluations. Report lost answers individually even
if net accuracy rises.

Test a separate extractive reader on top of the 2.4 preservation policy.
Distinguish its contribution from unassisted generation. It can propose
only literal text from a source passage. Debit the entire original
generation and any replacement against a shared budget. Recheck earlier
decisions, including the separate 2.4 follow-up. Treat all exposed
examples as regression checks.

For a positive transfer result require more new reading answers and
more complete pairs than both the 2.4 primary trial and its preservation
variant, no decline in broad answers or pairs, no lost previous successes
on the retained integrated path and no public decline. Report differences
from the failed primary experiment separately. Withhold any new base
that loses even one retained raw success or fails to improve new reading
answers and pairs against the retained base. No automatic promotion.
