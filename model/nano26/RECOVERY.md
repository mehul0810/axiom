# Post-trial recovery decision

The [original trial](../../evals/nano26_results.json) failed. A review of
the saved changes found 71 historical losses, all after overriding numeric
replies. The integrated reader had removed an existing protection needed
for calculations. The standalone generator also regressed. Leave it alone.

Before any new answers, restore the entire existing
[answer protection](../nano24/preserved.py) used by Nano 2.5. Keep the
frozen 2.6 reader, margin, model, context and budgets. Do not introduce
a new threshold, tune on evaluation answers or fit any further weights.

Replay the **same** first responses to test the fix. All original samples,
including the 80-question confirmation, count as exposed for the repair.
Check every previously changed decision, verify the recovery is identical
to either 2.5 or the sealed 2.6 decision, and preserve first-trial results
separately. Block any replacement on a lost prior success.

Run a separate independent assessment of 40 new reading pairs and 20
computation pairs. Measure the complete-pair rate, individual transitions,
and losses against 2.5. Use the existing comparison arms, output cap,
literal scoring and local raw Qwen reference. This is a narrow test of the
specific failure mode. Never credit the repair to the raw model. The
installed CLI and default model stay unchanged regardless of the outcome.
