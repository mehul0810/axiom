# Nano 2.1 experiment contract

Start two independent fits from the same installed Nano 1.9 generator.
Neither model receives any teacher responses or Qwen weights. Keep previous
versions and defaults. Reserve the 40 new prompts (20 independent pairs)
before fitting and collect first responses for 2.0 and the raw Qwen
comparison before judging 2.1. Exclude the 132 review prompts by exact
normalized digest. Keep evaluation content out of the training pipeline
except for overlap screening.

- Control repeats the original 2.0 prose pass and first supervised pass
  with prose rehearsal. Compare the resulting weights with the original.
  Match 1,352,392 and 636,434 actual predictions in the two stages, MLX
  engine, optimizer resets and relative rate schedules in the revised arm.
  Preserve complete turns. Record different update counts and batch shapes.
- Target 30% screened prose, 25% execution-checked programs, 20% grounded
  instructions, 10% reasoning and tool decisions, 15% earlier-skill replay.
  Keep pairs intact, filling the final few tokens with intact prose. Reserve
  development names and wording. Use independently computed tests for code.
- Measure the final fixed endpoint of each experiment. Report new development
  behavior including tool and reasoning groups, earlier-skill lost answers
  and standalone exact matches. Any lost earlier skill blocks promotion of
  that generator. Keep an ineligible fit isolated for measurement. Check
  the integrated runtime separately against the installed 2.0 baseline.
  No scaling unless both paths improve on new instruction and Python
  execution tasks and complete pairs, retention passes, and an independent
  repetition supports the gain.
- Before grading, freeze the runtime, model and first-answer digests. Use
  the same task text, greedy first answers, 2,048-token context, 384 output
  tokens, unchanged graders and isolated Python execution. Report integrated
  Nano 2.0, integrated Nano 2.1 and raw Qwen3.5-4B 4-bit on the same 57,
  16 and 70 public questions. Report raw Nano separately.
- Require zero earlier integrated losses on the 4,183 earlier prompts
  and the 60 new-to-2.0 tasks. Reuse verified identical fallback decisions,
  compare affected outputs and replay decisions on device. Never select
  weights or adapt the decoder from final public or sealed verdicts.
- Check 384 additional earlier-skill examples for both paths, independently
  of the historical totals. Reject replication on either loss.
- Measure MLX matrix precasting against original precision with alternating
  warm timings and matched token IDs. Validate the isolated loader,
  changed dependencies and cold-start hashing separately. Do not alter
  existing exports or weaken verification.

## Data correction before candidate assessment

A sample of the first revised curriculum contained a broken parenthesis
and passages whose meaning depended on earlier text. Quarantine the
initial revised fit without scoring it. Keep the existing 2.0 replication
as the historical control. Apply [additional prose checks](prose.py)
to the revised arm, clarify count wording in the training prompts and
restart from 1.9. Recheck the complete data, the same held-out prompts,
the same supervised answers and both target budgets. Keep the decoder
and evaluation criteria fixed. Report this as one evaluated revised run,
not an independent replication.
