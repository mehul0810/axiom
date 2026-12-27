# Nano 3.3 acceptance plan

Address sensitivity to wording and the failure to respond to changes in
the question. Train one neural update over the frozen Nano 3.2r model.
Use independent passage families, fact exchanges, question changes and
an explicit contrast between the right mention and a plausible distractor.
Keep complete contrast groups together. Include earlier tasks, logic and
other output formats as rehearsal prompts. Exclude evaluation responses,
peer weights and generated answers from training.

Use seed 3301, batches of 32, eight passes, peak learning rate 0.001
and the last update. Check a separate development set with different
families and instruction text. Report development separately. Do not
select weights, thresholds or wording using evaluation scores. Verify
causality, probability mass, cache behavior, reproducibility and parent
integrity. Existing installations and checkpoints stay in place.

Use independently authored passages with two different questions or
swapped facts per pair. Assign one unseen instruction style per pair for
the primary 80 items. Reverse styles for a second 80 on those same
stories. Compare against Nano 3.2r, Pythia 70M, SmolLM2 135M and
unmodified Qwen3.5 4B with the existing 32-token generation ceiling.
Give no choices for exact answers. Report complete pairs, two-style
success, style breakdowns and separate rankings with and without
the passage. Resample entire stories, keeping every variant together.
Require a positive lower 95% bound for the primary exact difference,
more complete pairs and more questions solved under both styles,
with no net reduction in either style. Never count 160 independent
observations.

Preserve individual successes on the 743 generated responses including
all 143 public items, 2,176 full sequences, 408 prior reading items at
the original boundaries, 80 familiar prompts and the previous Python
and arithmetic comparisons. Require no higher loss on 331 paragraphs.
Retain the 3.2 requirement of improved Python success across both
instructions on the fixed 24-function confirmation task. This is an
observed transfer control, not a fresh measure of programming ability.
Track logic recovery separately. Keep the candidate experimental if
any condition fails.
