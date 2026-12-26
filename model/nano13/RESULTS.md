# Nano 1.3 evaluation

**Nano 1.3 improved extraction and retained the prior measured successes.
It missed the generalization target.** On 160 new tasks, correct answers
rose from 12 to 22 (7.5% to 13.75%). Complete pairs rose from 5 to 9
out of 80. The public score stayed at 1/70. Keep the model opt-in and
the larger training campaign on hold.

## New tasks

The [plan and test packet](PLAN.md) were fixed at `5f47edb`. The
[candidate](candidate.json) was frozen at `3895ad8` before grading.
An independent reader solved every question and agreed with the 160 keys.
Each of the 80 adjacent pairs changes the required answer. Both variants
must pass. Every model received only the ordered prompts and identifiers,
with greedy decoding, a 2,048-token context and 384 tokens for the response.
Each model ran separately. Qwen had no training or inference role in Nano.

| Raw model | New /160 | Complete /80 | Earlier /128 | Grounding /160 | Transfer /48 | Earlier /480 | Public /70 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Axiom 65M | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Axiom 156M | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Nano 1.0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| Nano 1.1 | 0 | 0 | 0 | 0 | 1 | 16 | 0 |
| Nano 1.2 | 12 | 5 | 12 | 15 | 1 | 18 | 1 |
| Nano 1.3 | 22 | 9 | 13 | 19 | 1 | 21 | 1 |
| Qwen3.5-4B 4-bit | 119 | 54 | 79 | 134 | 30 | 365 | 38 |

All seven models answered the new prompts. Only Nano 1.3 reran the earlier
886 cases. The other six models' results for earlier tasks came
from [verified prior reports](../../evals/nano13_pins.json). These are
local samples. They do not establish an official benchmark score.

| New task type | 1.2 /20 | 1.3 /20 | Qwen /20 | 1.2 pairs /10 | 1.3 pairs /10 |
|---|---:|---:|---:|---:|---:|
| Copy a value | 6 | 10 | 18 | 3 | 5 |
| Read prose | 4 | 5 | 19 | 2 | 2 |
| Identify a function | 2 | 7 | 17 | 0 | 2 |
| Typed JSON | 0 | 0 | 15 | 0 | 0 |
| Tool arguments | 0 | 0 | 12 | 0 | 0 |
| Arithmetic | 0 | 0 | 8 | 0 | 0 |
| Reasoning | 0 | 0 | 14 | 0 | 0 |
| Predict output | 0 | 0 | 16 | 0 | 0 |

The preset minimum was 16 additional correct answers, eight additional
complete pairs, improvement in two categories and a two-sided paired
sign test below 0.05. We observed ten additional answers and four additional
pairs across two categories. Four pairs improved and none regressed.
The exact two-sided probability was 0.125. The small sample does not
establish a statistically significant improvement. All 12 previously
correct replies on these new tasks were unchanged.

Only 16 of the 160 responses changed. Six were copies, six were function
lookups, two were prose and two were tool requests. Just five of the 40
JSON and tool replies parsed as objects. None matched the required fields
and types. In 25 pairs the trimmed answer was the same for both prompts.
Five new responses reached the output cap. No candidate response was empty
on any of the six packets.

## Earlier skills

The [case-by-case audit](../../evals/nano13.py) found 55 correct answers
on the 886 earlier tasks, up from 47. All 47 earlier successes had exactly
the same answer text. There were no lost IDs. The eight additions were
two copy and two retrieval cases on grounding, a function lookup on the
128-task set and three instructions on the 480-task set. Both versions
still solved just two complete pairs on the 128-task set.

The public packet contains 10 examples each from HumanEval+, MBPP+,
Polyglot, RepoQA, IFEval, BFCL and GSM8K. The single 1.2 and 1.3 success
was the same RepoQA case. Both scored 0/21 on the original pilot and
1/49 on the additions. Qwen scored 12/21 and 26/49 respectively. The
other controls scored zero on both subsets. Across the earlier sets the
candidate reached the output cap four times on 128, eight on grounding,
four on transfer, 18 on the 480 and three on public tasks.

A separate [familiar development check](../../evals/nano13_retention.py)
compared output decisions on 1,024 Nano 1.0 turns and 768 Nano 1.1 turns.
The frozen paths guarantee identical behavior on 1,687 of them. Both
models decoded the other 105 with a cap of 384 tokens. All 105 changed
and neither version gave the exact expected answer with a stop. That is
zero wins and zero losses among changed answers. This diagnostic cannot
measure absolute accuracy or guarantee retention outside these tests.

## Development decisions

The 80 development questions were separate from the 160 new questions.
Scores below cover the two learned output heads together. A deferral to
the language decoder counts as unsolved here. The final comparison above
uses full generation.

| Development trial | Cases /80 | Complete /40 |
|---|---:|---:|
| Initial 92,160 examples, third pass | 26 | 10 |
| Expanded 138,240 examples, first pass | 37 | 14 |
| Same run, second pass | 35 | 13 |
| Same run, third pass | 31 | 11 |
| Separate column names and values, one pass | 32 | 12 |
| Rebuilt expanded curriculum, one pass | 31 | 11 |
| Inline calls and more varied quoted spans, one pass | 38 | 15 |

The full three-pass runs did not improve on the strongest one-pass result.
An exact rebuild of the expanded input rows gave different training loss
and development scores on the same Mac. The source of this variation is
unresolved. The [selected export](candidate.json) fixes the actual weights.
It ran 1,440 updates on Apple Silicon with MLX 0.33.0 and passed all 111
frozen tensor comparisons. The 16 structured development requests were
unsolved in every trial.

A separate reviewer used the installed CLI on macOS 27.0.1 arm64 without
reading the source or benchmark keys. At 48 tokens per reply, 1.3 solved
three of six small checks and 1.2 solved two. Only 1.3 copied `blue`
correctly. Both failed two JSON requests and a subtraction word problem.
These informal checks have no training-overlap audit and contribute
nothing to the benchmark totals.

The next experiment should test whether the model struggles to bind
fields to values when they appear far apart. Try a learned representation
that links each key to its own value, including out-of-order fields.
Keep the unchanged-output comparison, use a fresh independent packet
and require evidence beyond extraction before expanding training.
