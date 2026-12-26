# Nano 2.9 evaluation

**Keep the current default.** The 74.48M standalone follow-up improved
ordinary text prediction and preserved every measured success of standalone 2.8.
It still solved no public task. Its instruction improvement is limited
to stopping some existing responses earlier. The first 69.94M trial
failed retention and is kept for comparison only.

[Run the follow-up](README.md) · [First protocol](PLAN.md) · [Follow-up protocol](FOLLOWUP.md) · [Training and scale probes](PROBES.md)

## Public benchmark subsets

The two Nano columns below use standalone weights. The retained 2.8
comparison is the original selected generator. Its separate integrated
reader achieved [48/143](../nano28/RESULTS.md) and is outside this table.
External models are [Pythia 70M](https://huggingface.co/EleutherAI/pythia-70m)
and [SmolLM2 135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)
base models in FP16, plus the same raw Qwen3.5 4B 4-bit snapshot with
thinking disabled. See [model revisions](../../evals/nano29_peers.json).

| Correct first answers | Nano 2.8 | Nano 2.9 follow-up | Pythia | SmolLM2 | Raw Qwen |
|---|---:|---:|---:|---:|---:|
| Compact RepoQA /25 | 0 | 0 | 0 | 0 | 25 |
| IFEval /26 | 0 | 0 | 0 | 3 | 22 |
| BFCL /20 | 0 | 0 | 0 | 0 | 13 |
| GSM8K /26 | 0 | 0 | 0 | 0 | 3 |
| HumanEval+ /18 | 0 | 0 | 0 | 0 | 13 |
| MBPP+ /18 | 0 | 0 | 0 | 1 | 15 |
| Polyglot /10 | 0 | 0 | 0 | 0 | 0 |
| **Total /143** | **0** | **0** | **0** | **4** | **91** |

All runs use greedy first responses, at most 384 generated tokens and
2,048 total tokens. The base comparators see a plain completion prompt.
Nano and Qwen have their own role formatting. These are small public
subsets and measure task completion under these formats. A zero can mean
an output format failure. It does not establish that a base model has
no knowledge. The two base models received no demonstrations or alignment.

[Initial results](../../evals/nano29_results.json) cover 230 code submissions
and 185 distinct isolated verdicts, including the historical checks against
Nano 2.8 and raw Qwen. The [follow-up](../../evals/nano29_followup.json)
reused only exact matches on grader, full case and answer. None of its
public code submissions changed. Three non-code public answers were
shortened without improving their grades.

## New and repeated questions

The first trial saw two separately authored 80-item packets for the first
time after its freeze. Each packet had 40 comprehension questions, 12
extractions, 12 calculations and 16 code questions graded by literal
answer after trimming outer whitespace. An execution result here is a
short text answer. Only the public code comparison ran proposed solutions.
These packets became regression checks for the follow-up.

| Correct answers | Nano 2.8 | Initial 2.9 | 2.9 follow-up | Pythia | SmolLM2 | Raw Qwen |
|---|---:|---:|---:|---:|---:|---:|
| First /80 | 9 | 10 | 9 | 0 | 0 | 55 |
| Replication /80 | 7 | 10 | 7 | 0 | 0 | 40 |
| Comprehension /80 | 8 | 12 | 8 | 0 | 0 | 34 |
| Extraction /24 | 6 | 6 | 6 | 0 | 0 | 18 |
| Calculation /24 | 1 | 1 | 1 | 0 | 0 | 21 |
| Code /32 | 1 | 1 | 1 | 0 | 0 | 22 |
| **Total /160** | **16** | **20** | **16** | **0** | **0** | **95** |
| Both questions correct /80 pairs | 0 | 0 | 0 | 0 | 0 | 36 |

The first model gained one correct answer on the first sample and three
on the second. Two-sided paired sign tests gave p = 1.00 and 0.25.
Neither result establishes a reliable improvement. The protected follow-up
preserved all 16 successes with no new ones.

## Fresh follow-up sample

After freezing the new stopping rule, we collected separate answers for
40 independently written English passages with two questions each.
The [new sample](../../evals/nano29_transfer_sample.json) passed independent
review and overlap checks. An answer must match the requested word or
phrase after trimming whitespace. Longer paraphrases can fail.

| [Fresh comprehension](../../evals/nano29_comprehension.json) | Nano 2.8 | Nano 2.9 follow-up | Pythia | SmolLM2 | Raw Qwen |
|---|---:|---:|---:|---:|---:|
| Correct /80 | 3 | 3 | 0 | 0 | 71 |
| Both correct /40 | 0 | 0 | 0 | 0 | 32 |

The two Nanos solved the same three questions. Two answers got shorter
without changing their grade. This test shows no comprehension gain.

## Retention and ordinary prose

| Check | Nano 2.8 | Initial 2.9 | 2.9 follow-up |
|---|---:|---:|---:|
| Earlier generated questions /160 | 15 | 17 | 16 |
| Earlier replication /80 | 8 | 9 | 9 |
| Earlier transfer /120 | 9 | 13 | 11 |
| **Earlier generated total /360** | **32** | **39** | **36** |
| Familiar teacher-forced sequences /1,792 | 793 | 792 | 793 |
| Earlier teacher-forced sequences /384 | 270 | 270 | 270 |
| **Teacher-forced total /2,176** | **1,063** | **1,062** | **1,063** |
| Held-out prose loss, nats per token | 6.118 | 6.947 | 5.590 |

Both 2.9 variants preserved every prior generated success on the 663
matched questions. The follow-up shortened 28 answers and recovered four
earlier extractions. Neither variant solved a full pair in the older 360.
In the separate teacher-forced check, every position sees the correct
preceding tokens and the whole sequence must pass. The initial model lost
one previously correct sequence. The follow-up matched the original set
of 1,063 successes exactly.

The prose test covers 36,217 targets including EOS in 331 paragraphs from
two authors excluded from this training split. The follow-up reduced
token-weighted negative log likelihood by 8.6% against 2.8. The same
authors were used to assess the first trial, so this is a repeated
comparison. The result concerns prediction of similar literary English.
It gives no evidence of a comparable gain in arithmetic or code correctness.

## Decision

No replacement or 100M-target expansion. The controlled run improved
prose prediction and some earlier extraction answers, with zero observed
losses in the follow-up. It failed both the public and new-task improvement
requirements. It gave up the initial trial’s four extra successes on the
160 questions. Model weights and individual answers stay local. The
[verified recount](../../evals/nano29_recount.json) reproduced the original
follow-up report after fixing its console summary.

The next experiment should measure whether Nano can select the correct
answer **before** decoding. Compare exact generation with ranking plausible
answers by normalized log likelihood on new development passages. If ranking
is poor, prioritize modern passage comprehension with independently verified
answers and hard alternatives. If ranking works, test supervision for
copying the selected words and stopping. Both branches need new blind
passages, the same public controls and the same prior-success checks.
