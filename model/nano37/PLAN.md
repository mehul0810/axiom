# Nano 3.7 study plan

Use one jointly trained prompt encoder and a single proposal decision
on the causal 3.1 language trunk. Remove all five intervening updates
at inference. Keep the original Nano 3.6 as an independent control.
No external weights, labels, program search or benchmark fallback.
Keep all model weights and individual responses local.

Use the screened nonprogram examples from 3.6, new evidence chains
validated from their rendered facts and an expanded set of checked
integer list programs. Exclude all held combinations and use a separate
negative class for unsupported instructions. Require unique normalized
prompts and the earlier quality and overlap checks. Use greedy decoding.
Freeze the last of eight passes at seed 3701, batch size 64. Match
short runs at two seeds and full independent fits, including vocabulary,
order, loss sequence and checkpoint bytes.

Compare first answers against 3.6, Pythia 70M, SmolLM2 135M and raw
Qwen3.5 4B on the same prompts. Use new independent stories and
missing evidence pairs. Keep question order balanced. Compare free
answers separately from four-choice ranking. Require an improvement
on primary free answers with a positive lower bound of the paired
95% bootstrap interval, more complete stories, more reasoning successes,
more correct in both wordings and no lower total in either order.
Require a positive lower bound on the passage benefit in ranking.
Preserve at least as many answers and abstentions and improve on
complete evidence pairs.

Require more fixed Python programs passing in both descriptions and
more successes on both descriptions of the new held combinations.
Preserve each prior success in historical reading including alternate
boundaries and supported or missing pairs, familiar phrasing, the
development sets, the fixed and earlier programming exercises, the
743 generated prompts with all seven public subsets and 2,176 sequences.
Compare prose loss on the same 331 paragraphs, retaining raw Metal
observations. Use a fixed CPU reference for exact numerical confirmation
if the historical reduction differs. Require no increase on matched CPU
inputs in that case.

Keep the experiment separate from installation. Do not tune thresholds,
labels or weights on any results. A gain cannot compensate for the loss
of another prior success. Record failed checks explicitly.
