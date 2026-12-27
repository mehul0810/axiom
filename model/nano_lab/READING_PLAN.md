# Does Nano recognize the answer before generation?

This is a diagnostic and bounded training experiment for the existing standalone
models. Keep defaults and existing evidence unchanged. No new release, teacher,
quantization or larger training run.

## Freeze first

Use two independently authored sets with different passages. Reserve 40 pairs
for development and 60 pairs for blind comparison. Each pair has the same four
possible answers, two different correct answers and either a changed question
or changed facts. Require all four alternatives to appear as single words in
both passages. Screen for overlap with prior data and across sets. Review
wording separately from training. Keep the blind labels out of the decision.

Generate greedily without a list of choices. The shared cap of 32 generated
tokens is ample for a single word. Match exactly after trimming outer whitespace.
As a separate test, score each possible continuation using mean natural-log
probability of the candidate's tokens given exactly the generation prefix.
Exclude prompt and stop tokens. The model sees no choice list. Count tied top
scores as misses. Compare with removing the passage, and with subtracting
the question-only score to reduce word preference. Report both-correct pairs,
unchanged choices, correct-answer first-token ranks and a paired bootstrap
interval resampling whole pairs. A uniform independent draw averages 25% per
item and 6.25% for both answers. Those references alone do not prove reading.

Use standalone 2.8 and the 2.9 follow-up in instruction mode. Also inspect
2.9 plain continuation. Check the blind split against the same pinned raw
Pythia 70M, SmolLM2 135M and non-thinking Qwen reference. Keep the 143 public
questions and 2,176 historical sequences on the prior protocol, separate from
this diagnostic.

## Decision

Use only 2.9 instruction development data to choose the objective. Call selection
strong enough to prioritize decoding if top-one is at least 50%, both correct
on at least 20% of pairs, and accuracy exceeds the question-only control by
at least ten percentage points. These are engineering criteria. Otherwise
test adding contrastive supervision on the verified alternate answer to
ordinary answer copying and end markers. Use the same approved paired modern
passages and matched plain supervision control, one pass, no external labels.
Keep the trunk frozen. Never pass a test item, answer key or peer prediction to
an optimizer. Select on development only. Seal the selection before blind
collection, with no retries for poor scores. Keep all trial weights local.
Require zero lost successes and gains on both blind and public questions
before considering any replacement.
