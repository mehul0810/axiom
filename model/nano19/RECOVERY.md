# Pre-evaluation recovery

The first 1.9 weight update improved composition on development prompts
but lost 293 previously matched familiar answer sequences. Preserve
the initial model, diagnostic and all four epochs. Reject this as a
standalone base update. No public or independent 1.9 outcomes were
available at this decision.

Before collecting candidate answers, start from 65% of the selected
trained 1.9 parameters and 35% of the independently trained 1.1
parameters. Run two short full-model passes. Rehearse 6,912 checked
training turns and retain 3,456 turns
from the new mixture per pass. The overlap screen left only 677 eligible
format turns, below the planned 1,152 plus 96 for validation. Keep 552 for
training, 1,452 each for schema and logic, and 1,152 each for math, code
writing and execution. Hold another 96 examples per older
category out of these updates. These are a development check only.
Select by equal-weight mean of old-skill and new-skill development
token losses, independent of public and per-case retention grades.

Keep the original retention criteria. Measure unrestricted familiar
losses separately, even if the integrated model preserves every success.
Do not replace or pool the initial results.
