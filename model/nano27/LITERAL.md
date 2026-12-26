# Follow-up on language answers

The original [first run](../../evals/nano27_results.json) and the
[plan](PLAN.md) are frozen. Both language samples were flat. The guard
kept every draft, including some empty and numerical drafts on requests
to quote a text with no digits. This is a post-trial diagnostic. The
original 300 prompts are exposed, and their replay cannot confirm it.

Keep the same proposals and numerical decisions. On a literal text
request only, permit a finished fallback to yield to an already proposed
source span when the draft is empty or absent as a complete phrase.
Keep legitimate abstentions, source-supported answers and specialist
routes. Apply the original total output limit. Do not fit or tune weights.

Recheck all previous decisions, including both previously unseen samples.
Verify that the same change from guarded 2.6 is replayable on an
independent 120-question reading sample against guarded 2.6, the first
2.7 path, standalone Nano generators and raw Qwen under the original
limits. Require no measured lost success or unresolved change, a gain in
correct answers and an increase in complete pairs on this additional
sample before recommending this optional path. Do not change the default.
