# Nano 2.7 experiment

Keep the installed CLI unchanged. Compare against the guarded 2.6 preview,
standalone 2.6 weights and unassisted local Qwen3.5-4B 4-bit. No Qwen
weights, outputs, labels or judgments enter any Axiom fit or selection.
Measure standalone generation separately from the integrated preview.

## Before fitting

Seal an independently authored 200-question English set in adjacent pairs.
Sixty passages each ask for a supplied number and a calculation using the
same facts. Forty more ask for two different details, including eight
missing facts. Check labels and answers independently. Reserve old cases,
the new set and whole development scenes. Exclude overlap in prompts and
twelve-word windows before fitting. Retain the old raw and integrated and
Qwen first answers ungraded until the candidate is frozen. Use the same
native prompts, greedy decoding, 2,048-token context, 384 output tokens
and thinking disabled for Qwen. No test-informed training or tuning.

Use only original, reviewed English, verified numerical explanations
and pairs, and the previously screened Axiom rehearsal examples. No
encyclopedia backfill, test-derived synthetic lessons or unverified output.
Check the structure, arithmetic, spans, unique prompts, exact division and
repeated exposure. Document authoring, limits and actual target counts.
Do not scale a small controlled test into a long corpus run.

## Two distinct questions

1. Can updating the 65M Nano 2.6 language weights improve first answers?
   Train on matched copy and calculation questions, explanations, short
   passages and prior rehearsal. Use the earlier full-network optimizer with
   a frozen teacher on rehearsal. Select one update using only held-out scene
   families, the previous 640 development checks and a fixed interpolation
   grid of 1/16, 1/8, 1/4, 1/2 and full strength. Prefer no lost earlier
   successes, more complete pairs, more exact answers, fewer losses and then
   lower loss. Score it separately on 2,176 historical raw checks.
2. Can an integrated model learn to distinguish retrieval from computation
   and match questions to evidence? Train lightweight selectors on the
   same approved data. Use a bounded exact integer executor, never evaluate
   generated programs at inference. Keep the guarded 2.6 parent. Protect
   specialist routes, already supported answers, and the total generation
   budget. Use development only to decide when a proposed answer is credible.
   Also freeze a stricter policy that keeps all prior numerical answers.
   Report both policies regardless of outcome. The more permissive path may
   only replace an integer outside the set of plausible values from the
   passage. Never route through a failed generator update.

## Decision

Use the same 143 sampled public tasks and pinned code isolation. Compare
each changed integrated decision against all 6,029 earlier checks and
600 additional 2.6 cases. Reuse unchanged decisions and verified evidence.
Report individual wins, losses and complete pairs, along with uncertainty
by independent passage. More correct answers alone cannot offset any lost
prior success, unverified change or public category decline. Require fresh
gains on answers and complete pairs. A same-sample recovery is exploratory,
and any apparent advance needs a separate confirmation. No automatic
promotion. Never change a test, baseline, cap or score to qualify a model.
