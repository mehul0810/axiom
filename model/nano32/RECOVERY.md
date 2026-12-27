# Nano 3.2 retention trial

The initial candidate overrode working code with unrelated list
transformations. Its public and historical replay also lost successes.
Keep the first result, including all failed gates. Do not select a
checkpoint, threshold or prompt using the new confirmation answers.

Train a second update from the frozen 3.1 parent, seed 3201. Use the
same eight-pass schedule, supervision and decoder dimensions. Vary
instruction components independently for verified programs. Diversify
reading instructions without changing passages or answers. Preserve
the 3.1 programming semantics in new rehearsal prompts, avoiding the
overlapping wording. Fit an independent conservative support constraint
on training prompt token pairs. A pair must occur on at least 32
training prompts, exclusively in one class. Require evidence at two
positions and no contrary evidence. The neural update still has to
pass its own threshold. No prompt lookup, task dispatch or answer repair.

Apply every [initial gate](PLAN.md) to the second fit. Use 40 additional
unseen paired stories, two new instructions and two independent
descriptions of the 24 reserved functions. The functions remain withheld
from training, but only their phrasing is new in this comparison.
These are separate estimates on different packets. The prior retention
checks have already been observed. Every 3.1 success on them remains
required. Retain both outcomes regardless of score.
