# Nano 2.6 pre-training decisions

Keep the installed CLI unchanged. Test two independent hypotheses from the
[research review](../nano_lab/STRATEGY.md). More diverse reading lessons may
help the standalone 65M generator generalize. A separately trained selector
may improve the integrated preview without changing earlier correct answers.

## Evaluation boundary

Freeze 400 independently authored prompts and their grading keys before
fitting. Reserve 25 reading pairs per cell of a 2 by 2 wording and value
design, plus 50 instruction and 50 Python pairs. Wording and value strata
are author judgments, not guarantees of prior exposure. Reserve independent
development passages. Use prior public and exposed cases for exclusion
and regression only. Split adjacent pairs together. Screen exact, numeric
and twelve-word overlap before training. Any collisions on earlier material
must be adjudicated or removed before sealing. No tuning on test answers.

Use the existing native prompts, greedy first responses, 2,048 context,
384 output tokens and Qwen3.5-4B 4-bit with thinking disabled. Freeze the
2.5 integrated, raw 2.5, retained generator and raw Qwen responses before
grading candidates. Only IDs and prompts enter inference. No Qwen training
data, weights, labels or model selection. Save private answers locally and
publish aggregate counts and digests. Use the existing isolated Python
execution grader. Compare on exactly the previous 143 public samples.

## Raw experiment

Start from the independent generator retained through 2.3. Reuse the
verified 2.5 full fit as the first control when its rehearsal and reading
inputs pass the new exclusions. Reproduce its budget on the new curriculum
and compare both curricula on a second seed. Use 4,032 reading rows, two
epochs, batches of 32, frozen-parent rehearsal and the previous full-update
optimizer and learning-rate schedule. Match supervised targets exactly.
Report padding differences. If preflight exclusions require omissions,
rebuild both arms and report the common budget. Select with development
data only. Report single and paired answers separately from token loss.

If the generator still struggles with new language, test a broader
10M-target pilot per arm, with the same starting model, optimizer and
schedule. Compare the screened earlier mix with a more language-rich
mixture. Aim for 50% prose, 20% checked programs, 15% reading and
instructions, 5% multi-step reasoning and 10% prior skills. Admit only
verified, deduplicated sources, exclude reserved material, document
repeated exposures and do not relax quality to fill a quota. Measure
development at approximately 1M, 5M and 10M. Stop on numerical failure or
an unfillable quality gate. Do not start a larger run without replicated
transfer and better held-out language results.

Use a fixed development ranking. Prefer no lost earlier development
successes, then more complete reading pairs, more exact answers, fewer
earlier losses and lower token loss. Compare the selected independent
weights on 2,176 historical raw checks and on public and new first answers.
A loss on any retained success blocks replacement even if net gains are
positive. A failed raw update remains an isolated research result.

## Integrated experiment

Keep the raw update separate. Fit a literal span reader and assess a
choice between keeping the prior output, a source phrase and declining a
missing fact. Calibrate on development data only. Preserve the total
output budget. Evaluate changed decisions against 2.5 and preserve a
separate record of 2.5's prior losses against the protected path. Check
earlier decisions including the 2.5 first-use and format checks. If any
changed grade cannot be verified, withhold promotion.

Require more correct reading answers and complete pairs, no reduction in
broad answers or pairs, no public category decline and no lost prior
successes. Report losses by ID and raw and integrated results separately.
Use a paired test and uncertainty estimates by family. Any apparent win
requires independent confirmation. No automatic promotion.
