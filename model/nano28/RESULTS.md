# Nano 2.8 evaluation

**Keep Nano 2.7 as the reference.** The standalone update predicted
held-out prose slightly better but lost a previously correct sequence.
The integrated reader recovered some malformed numerical replies.
Calculation gains did not replicate and public performance was flat.
Neither candidate qualified for promotion. The installed CLI is unchanged.

## Public comparison

These are the same 143 local public benchmark examples used for 2.7.
The integrated 2.7 column uses the conservative reading preview.
Both standalone 65M models scored zero on every public subset. Qwen
is the pinned raw Qwen3.5-4B 4-bit model, with thinking disabled.
All arms use greedy first answers, up to 384 generated tokens and
2,048 tokens of context. Public responses for the controls were reused
and verified. These results do not measure full leaderboard performance.

| Public subset | Nano 2.7 | Nano 2.8 | Raw Nano 2.7 | Raw Nano 2.8 | Raw Qwen |
|---|---:|---:|---:|---:|---:|
| Compact RepoQA /25 | 22 | 22 | 0 | 0 | 25 |
| IFEval /26 | 0 | 0 | 0 | 0 | 22 |
| BFCL /20 | 12 | 12 | 0 | 0 | 13 |
| GSM8K /26 | 1 | 1 | 0 | 0 | 3 |
| HumanEval+ /18 | 6 | 6 | 0 | 0 | 13 |
| MBPP+ /18 | 7 | 7 | 0 | 0 | 15 |
| Polyglot /10 | 0 | 0 | 0 | 0 | 0 |
| **Total /143** | **48** | **48** | **0** | **0** | **91** |

All three integrated 2.8 policies produced the same public responses
as 2.7. The first proposed no changes. The follow-up and guarded preview
considered one item and kept the prior answer. Changing only this reader
cannot address most of the public gap. The first comparison accounted for
230 code submissions with 139 distinct isolated verdicts. The follow-up
required two additional executions. Neither raw variant solved any public
task.

## Original experiment

[Predeclared protocol](PLAN.md) · [sealed first answers](../../evals/nano28_first.json) ·
[initial scores](../../evals/nano28_results.json)

The two new samples use different, independently authored passages.
Reviewers checked the intended answers before any model comparison.
Each numerical pair asks for a stated value and a different computed
answer from the same passage. Two language questions share each remaining
passage. Answers must match literally after outer whitespace is trimmed.

| First responses | Nano 2.7 | Nano 2.8 initial | Raw Nano 2.7 | Raw Nano 2.8 | Raw Qwen |
|---|---:|---:|---:|---:|---:|
| Extraction /60 | 25 | 26 | 13 | 14 | 51 |
| Calculation /60 | 9 | 10 | 0 | 0 | 33 |
| Language /40 | 4 | 4 | 1 | 1 | 38 |
| **First sample /160** | **38** | **40** | **14** | **15** | **122** |
| Both correct /80 | 5 | 6 | 0 | 0 | 48 |
| Extraction /40 | 16 | 18 | 6 | 8 | 38 |
| Calculation /40 | 3 | 3 | 0 | 0 | 28 |
| **Confirmation /80** | **19** | **21** | **6** | **8** | **66** |
| Both correct /40 | 0 | 0 | 0 | 0 | 27 |

The integrated reader gained two answers on each sample and lost none.
The changes were +1.25 percentage points (95% paired bootstrap interval
0 to 3.125) and +2.5 points (0 to 6.25). The paired two-sided sign test
gave p = 0.50 for each. The sampling unit is the passage. The four
additional successes included only one calculation. Do not infer a
general improvement from these small samples.

## Standalone generator

The [full update](fit.json) lost 12 of 248 prior successes on 864
development checks. The development-selected one-sixteenth update retained
all 248 and gained three. On new development questions it improved from
21 to 23 of 282, including zero correct calculations. Neither update
strength nor the separate numerical rankers used test answers for fitting.

| Standalone metric | Raw 2.7 | Selected 2.8 | Follow-up midpoint |
|---|---:|---:|---:|
| Held-out text loss, nats per token | 5.85459 | 5.83423 | 5.84444 |
| Earlier teacher-forced successes /2,176 | 1,057 | 1,063 | 1,057 |
| Newly correct sequences | – | 7 | 1 |
| Lost sequences | – | 1 | 1 |

The text check uses 1,433 targets in 20 passages from ten reserved
families. A slight loss reduction on a small synthetic sample gives
limited evidence of improved language modeling. The other check requires
all expected answer tokens and the end marker under teacher forcing.
Both candidates lost the same sequence. Gains elsewhere do not compensate
for this regression. The integrated paths keep the prior generator.

## Follow-up and safeguards

[Follow-up protocol](FOLLOWUP.md) · [sealed follow-up](../../evals/nano28_extra_first.json) ·
[audited comparison](../../evals/nano28_followup.json) ·
[guarded replay](../../evals/nano28_preview.json)

The follow-up reused the trained numerical rankers and the earlier drafts. It
allowed additional numerical directions, rejected some conflicting
formats, and tried to recover from fallback code and integers outside the
arithmetic grammar. Separately, it averaged the 2.7 and selected 2.8
generator weights in memory. This follow-up was designed after seeing
the original experiment. Only the third sample was independent of these
decisions.

On that third sample, the integrated follow-up proposed a response on
28 of 120 questions. It finished with the same 45 correct answers as 2.7
and no gains or losses. Only six passages had both questions correct.
The 95% paired interval for the observed difference was [0, 0], as all
paired correctness differences were identical. This does not establish
equivalence on future samples. Both standalone generators tested here,
2.7 and the midpoint, scored 9/120 with zero calculations. Qwen scored
73/120, including 24 calculations and 18 complete pairs.

The follow-up gained 12 and lost one on the historical replay. An answer
that fell outside the supported expressions was actually correct. The
final preview preserves **every completed integer**. It also rejects
conflicting output instructions and distinguishes a fenced number from
a program. The following is a post-trial replay. No unseen evidence
remains for these final safeguards.

| Replay | Nano 2.7 | First follow-up | Final preview | Raw Qwen |
|---|---:|---:|---:|---:|
| First sample /160 | 38 | 44 | 40 | 122 |
| Calculations /60 | 9 | 12 | 10 | 33 |
| Complete pairs /80 | 5 | 9 | 6 | 48 |
| Confirmation /80 | 19 | 28 | 26 | 66 |
| Calculations /40 | 3 | 7 | 6 | 28 |
| Complete pairs /40 | 0 | 3 | 2 | 27 |
| Transfer /120 | 45 | 45 | 45 | 73 |
| Calculations /60 | 11 | 11 | 11 | 24 |
| Complete pairs /60 | 6 | 6 | 6 | 18 |

Across the three reused samples the final preview scored **111/360**
against 102/360 for 2.7 and 261/360 for raw Qwen. On calculations alone
the scores were 27/160, 23/160 and 85/160 respectively. Relative to 2.7
the preview gained nine answers without a loss. Four were calculations and
five were extractions. The 40 language questions stayed at 4/40 for both Nano
versions. Changes on the three sets were +1.25, +8.75 and 0 percentage
points, with paired 95% bootstrap intervals [0, 3.125], [2.5, 16.25]
and [0, 0]. These are descriptive comparisons after development on these
samples. The safeguards gave up four correct answers on the first sample
and two on confirmation relative to the riskier first follow-up.

## Historical checks

The integrated audit covers 6,029 historical decisions, 600 additional
2.6 decisions and 420 from 2.7. This is a regression check with overlap
with the public set. It does not add 7,049 independent test questions.
Unchanged routes reuse the baseline. Every eligible draft was checked
against a matching control. For 58 previously unrecorded replies the audit
verified that the 2.7 reader had abstained, then independently ran the
guarded 2.6 parent and compared its output, route and token charges
with the 2.7 drafts. See the [recheck](../../evals/nano28_recheck.json).

| Integrated replay vs 2.7 | Changes | Gains | Losses | Pending |
|---|---:|---:|---:|---:|
| Initial trial | 8 | 5 | 0 | 0 |
| First follow-up | 59 | 12 | 1 | 0 |
| Final preview | 21 | 9 | 0 | 0 |

Relative to the first follow-up, the final preview restored the lost
historical success and gave up three newly correct answers. Its retention
claim applies to the measured 2.7 baseline. No test can establish that
every prior skill is intact.

## Local consumer check and next experiment

A source-blind CLI tester on macOS 27.0.1 arm64 with Python 3.11.17 got
13 and 37 on two separate bead-count questions. The standalone midpoint
returned 3 for the total. The successful integrated replies used the
retained extraction and computation routes, so these examples verify
integration without establishing a new capability.

The next experiment should target the standalone generator's inability to
choose operations and emit multi-digit answers. First compare a learned
operand and operation prediction objective against ordinary answer-token
supervision on the same reviewed examples and token budget. Hold out
entire wording and operation families, include valid distractors and test
number-only prompts that differ from training. Require fewer operation
errors, correct full answers and zero lost prior successes before spending
more compute on a larger run. Keep new assessment responses sealed through
selection. The latest transfer sample is now a regression check.
