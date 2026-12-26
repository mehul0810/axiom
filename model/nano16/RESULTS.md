# Nano 1.6 evaluation

**Keep both variants experimental and hold the larger training run.**
The new system solved 38 more independently written reasoning questions
than 1.5. The adaptive training variant had no advantage on this set.
General-purpose performance stayed at 48/400, with one public sample pass.

## New multi-step questions

The [plan](PLAN.md) and [questions](../../evals/blind16.json) were frozen
at `721f704`. A second reader solved all 240 from the prompts alone,
agreeing with all keys. A scan of earlier local training splits found
no normalized prompt matches or matching 12-word sequences in the
scanned fields. It cannot exclude semantic overlap. The 1.6 package and
[nine control identities](../../evals/nano16_pins.json) were frozen at
`012e3e6` before grading. The comparison uses first answers, greedy
decoding, 2,048 tokens of context and a cap of 384 generated tokens.

| Category | 1.3 | 1.4 | 1.5 | 1.6 fixed | 1.6 RSI | Raw Qwen | 1.6 pairs /20 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Word problems /40 | 0 | 0 | 0 | 0 | 0 | 2 | 0 |
| Expressions /40 | 1 | 1 | 7 | 11 | 11 | 3 | 5 |
| Program output /40 | 0 | 0 | 8 | 34 | 34 | 3 | 17 |
| Transitive order /40 | 5 | 10 | 5 | 11 | 11 | 27 | 4 |
| State tracking /40 | 2 | 1 | 2 | 2 | 2 | 20 | 0 |
| Linked reading /40 | 2 | 8 | 2 | 4 | 4 | 39 | 1 |
| All /240 | 10 | 20 | 24 | 62 | 62 | 94 | 27 |

The [audit](../../evals/nano16.py) checks [report hashes](../../evals/nano16_results.json),
first responses and grades. Both 1.6 policies kept the 24 correct 1.5
answers and all ten 1.3 successes. Complete pairs rose from 6/120 to 27/120, with 21 gains,
zero losses and net gains in four categories. The two-sided exact paired
sign test gives p = 0.000000954. This comparison measures transfer on
this packet, where pairs may share constructions. It does not imply a
general language-model gain. Neither policy reached the target of 72
correct or the expression, order and reading targets.

Structured decoding explains the improvement. The arithmetic and program
component supplied 42 answers, all correct, with 30 additional successes.
The relation component supplied 11 correct answers and eight gains.
Neither story reader acted. The underlying fallback generator is unchanged.
On this packet the rejected 1.4 trial retained nine unique successes
missing from 1.6.

## Earlier skills

| Model | New /240 | New pairs /120 | Earlier /1,686 | Broad /400 | Public /70 |
|---|---:|---:|---:|---:|---:|
| Raw Axiom 65M | 0 | 0 | 0 | 0 | 0 |
| Raw Axiom 156M | 0 | 0 | 0 | 0 | 0 |
| Nano 1.0 | 4 | 0 | 7 | 3 | 0 |
| Nano 1.1 | 8 | 0 | 31 | 5 | 0 |
| Nano 1.2 | 10 | 0 | 113 | 43 | 1 |
| Nano 1.3 | 10 | 0 | 136 | 48 | 1 |
| Nano 1.4 | 20 | 3 | 195 | 62 | 1 |
| Nano 1.5 | 24 | 6 | 159 | 48 | 1 |
| Nano 1.6 fixed | 62 | 27 | 178 | 48 | 1 |
| Nano 1.6 RSI | 62 | 27 | 178 | 48 | 1 |
| Raw Qwen3.5-4B 4-bit | 94 | 33 | 1,097 | 248 | 38 |

Both variants meet the specialist gain and retention criteria in the
[plan](PLAN.md). They preserve all 159 previously correct 1.5 answers
verbatim and all 136 correct 1.3 answers. On the previous 240-question
multi-step set, 1.6 gained nine answers and five complete pairs over 1.5.
Another ten gains came from the older 1.2, 1.1 and transfer packets.
The two policies returned identical text on all 1,926 scored questions.
We found no independent RSI gain.

The comparison with the rejected 1.4 checkpoint is weaker. Against
its 195 historical passes, 1.6 gained 43 and lost 60. Among the 188
successes across 1.3 through 1.5 on the original 1,446 cases, 1.6
retained 137. On the subsequent 240 cases it retained 28 of 37.
Both the planned 188-answer recovery threshold and the runner's
additional full-history check fail. The broad result remains 48/400
and eight complete pairs. The new typed head acted on only two of
the 400 questions and both answers were wrong. No larger run is justified.

The 70 local public examples comprise ten per suite. The sole Nano
success was in RepoQA. HumanEval+, MBPP+, Polyglot, IFEval, BFCL
and GSM8K had zero passes. These samples cannot establish official
leaderboard results. The public and broad sets overlap with the
historical total. On the separate [1,792 familiar development turns](../../evals/nano16_familiar.json),
each variant proposed 409 actions, changed 168 answers, gained 168 and
lost zero. Familiar prompts are excluded from the independent gain.

## What verified RSI changed

Only the story policy used recursive self-improvement. The first
[run with only difficult examples in the adaptive sample](initial.json) deferred on all 160 development prompts
after three rounds. The fixed arm got 40 right. The [revised policy](SELECTION.md)
kept a random half and selected the rest using failures and uncertainty
from the current reader. The final [matched training record](candidate.json)
shows the following comparison. Each round used 1,024 selected pairs,
512 replay prompts and three passes per arm.

| Round | Fixed selected failed pairs | Adaptive selected failed pairs | Fixed right / wrong | Adaptive right / wrong |
|---|---:|---:|---:|---:|
| 1 | 660 | 842 | 40 / 0 | 40 / 18 |
| 2 | 449 | 741 | 80 / 0 | 80 / 0 |
| 3 | 510 | 771 | 80 / 0 | 80 / 0 |

Both policies used 29,184 updates including initial training. The final
development tie selected fixed training. Only 18 distinct encoded inputs
underlie those 160 development prompts. A second CPU training run
reproduced the selected-pair manifests, both trained arrays and reduction
table byte for byte. The full fixed and adaptive variants share one frozen
fallback when both defer. Their recorded timings cannot be used to compare
speed.

A [separate diagnostic](../../evals/nano16_diagnostics.py) tested the
story readers alone on [48 additional inventory questions](../../evals/nano16_inventory.json)
written independently after the freeze. Both deferred on all 48.
A leading instruction can be mistaken for an extra actor. Removing
the instruction left only two correct actions from the fixed reader
and one from the adaptive reader, with the rest deferred. This diagnostic
was exploratory and did not change any score or weight. The next
experiment should test event and actor binding on diverse language,
including paraphrases and follow-up instructions.

## Language and CLI checks

The [last-block trial](language_trial.json) updated 4,547,840 parameters
on 2,048 checked turns, 168,975 tokens and 64,299 answer targets.
Exact development accuracy stayed at 32/64. Teacher-forced language
agreement including stop tokens dropped from 879 to 681 on familiar
turns, with 24 gains and 222 losses. This proxy rejected the trial before
any independent scoring. Those weights remain outside the 1.6 package.

A source-blind reviewer tested the installed CLI on Apple Silicon with a
different 48-token cap and six additional short questions. Both policies
got 2/6 against 1/6 for 1.5, gaining one order question without losses.
A conditional arithmetic story, ownership transfer, inventory question
and linked reading all failed. This is a separate small consumer check.
