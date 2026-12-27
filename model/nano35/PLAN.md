# Nano 3.5 study plan

Start from the original frozen 3.4 checkpoint at 2c03629. Keep the
installed model unchanged. Preserve the separate 3.4r results as
context, including its seven specification passes and zero email
passes. Do not combine these two checkpoints.

Train a shared transformer on masked natural text and then on
passage evidence, executable Python and rehearsal. Use the official
Stanford SQuAD 2.0 training file only, verified spans, separate
article partitions and newly written contrasts. Screen against the
protected prompt inventory. Keep raw documents and weights local.
No external model provides labels or runs inside the candidate.

Use seed 3501, one masked pretraining pass and six joint passes.
Use the final update. Track individual rehearsal errors throughout
training. Before comparison check a separate article split, earlier
development stories and whole held-out Python compositions in two
phrasings. Treat development as diagnostics. Measure the effect of
the new encoder on the same new articles before and after training.
Keep first answers, grade only unmodified code in the restricted
checker and repeat the fit to check reproducibility.

Use an independently written 40-story panel with 80 free answers
and an instruction crossover. Compare with 3.4, Pythia 70M,
SmolLM2 135M and raw Qwen3.5 4B. Require the 3.4 criteria on
the new panel, including positive lower 95% bounds on the free
answer gain and the ranking advantage of seeing the passage,
more complete pairs, more reasoning answers, more items correct
in both phrasings and no net loss in either style. Also require
more Python functions solved under both descriptions on the fixed
24-function set with no net style loss. Require a gain on both
wordings together for held-out programming compositions.

Apply individual retention checks to 743 generated items including
143 public items, 2,176 whole sequences, 728 previous reading prompts
including alternate boundaries where applicable, 80 familiar wording
prompts and the existing exercise checks. Require no increase in loss
on 331 prose paragraphs. Any failure keeps 3.5 experimental. These
measurements cannot authorize installation. Do not tune the model or
selection thresholds after seeing comparison results.
