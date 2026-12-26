# Nano curriculum pilot after 2.1

For the later matched-update experiment, see the
[Nano 2.2 results, retention checks and local preview](BALANCED_RESULTS.md).
This page describes the original pilot.

This experiment tests whether replacing part of Nano's earlier training
material improves unassisted language generation. Both trial checkpoints
are local research outputs. The trained [2.1 decoder](../nano21/README.md),
Apple Silicon optimizations and default CLI remain unchanged.
See [results and decision](RESULTS.md).

## What changed

Each run starts from the exact 65,389,057-parameter 2.1 weights. The
[control](prepare.py) revisits previous lessons. The new arm replaces
the instruction and Python portions. Both reuse exactly the same 6,132
earlier-skill prompts. The 2.1 comparison model gets no extra training.
Qwen is an external comparison only.

| Supervision | Control turns | New turns | Targets per arm |
|---|---:|---:|---:|
| Instructions | 1,040 | 1,162 | 32,768 |
| Python | 1,548 | 688 | 73,728 |
| Earlier skills | 6,132 | 6,132 | 49,152 |
| Total | 8,720 | 7,982 | 155,648 |

The [plan](PLAN.md) initially allowed 196,608 targets. Protecting the
old development set excluded too many older instructions, including
cases sharing long stretches of wording. The smaller matched budget kept
the screen in place. We count stop tokens and mask the entire prompt.
No pair is broken or repeated to fill a quota.

The [two runs](train.py) use the existing MLX selective projection engine,
AdamW, the same random seed and the same relative learning rate schedule
peaking at 0.00002. The maximum padded batch size is 6,144 positions.
[Recorded fits](fits.json) took 365 updates in 56.45 seconds for the
control and 335 in 58.02 seconds for new material, excluding startup and
checkpoint writing. They match the number of predictions. Batch shapes,
update counts, example lengths and prior exposure differ, so this cannot
establish a causal effect of diversity alone.

## Data quality

- [Instruction writing](instructions.py) covers updates, invitations,
  revision, redaction, handoffs, constrained choices, roster extraction,
  scheduling, totals and exceptions. It produces 4,500 training candidates
  and 120 development turns. Checks cover required and excluded facts,
  structure, arithmetic and independently verified examples.
- [Python generation](programs.py) covers twelve families, including
  window calculations, grouped counts, record updates and list processing.
  Each proposed function passed ten distinct input checks in the
  [isolated interpreter](../nano20/verify_code.py), totaling 35,760 checks
  for 3,456 candidate and 120 development functions. The selected new
  mix contains 48 repairs. A review caught function-name components that
  encoded operations. Independent permutations now assign the names.
- There is more variety in kinds of control flow but fewer distinct
  program structures at this budget. Of the new functions, 578 include a
  `for` statement and 64 include a `while` statement. Neither appears
  in the control. Erasing identifiers and literal values yields 166
  distinct syntax trees in the new sample and 769 in the control.
  Instruction prompt shapes after normalizing numbers rose from 474 to 956.
- [Selection](prepare.py) screens normalized text, number patterns and
  12-word overlaps against 5,680 reserved strings. It additionally
  excludes the earlier hashed review prompts. The new program split
  holds out names, parameter lists and normalized program bodies.
  Cases in a contrast pair share a signature but require different
  behavior. Review included 23 pairs across all 22 families before
  identifier and wording corrections. These are template-generated
  lessons with sample review. Shared primitives remain, and none of
  these checks guarantees natural-language quality.
- The new blind set was authored separately. The [controls](../../evals/nano22_controls.json)
  were collected before training. The worker receives only task IDs
  and prompts. [First-answer hashes](../../evals/nano22_first.json)
  cover the responses, grader code and test inputs. User prompts and
  model submissions are never executed by the inference process.

## Recheck

The original Apple Silicon Python 3.11 and MLX 0.33.0 installation,
earlier local Nano models, comparison snapshots, prepared records and
saved answers are required for full reproduction. Use these checks
from the repository root.

```sh
export PYTHONPATH=src
PY=local/qwen-env/bin/python
"$PY" -B -m evals.nano22
"$PY" -B -m evals.nano21 --public
"$PY" -B -m unittest discover -p 'test_nano22*.py' -q
```

The first command rechecks sources, selections, weights and first
answers, and recounts saved grades without executing submissions.
The last command includes sandbox tests with known controls.

The original module order in a separate clean experiment is
`evals.nano22_controls`, `model.nano22.prepare`, `model.nano22.train`,
`evals.nano22_retention`, `evals.nano22_collect`, then
`evals.nano22 --grade` once after freezing first answers.
Keep different runs in independent records. Never overwrite previously
collected answers or grades.
