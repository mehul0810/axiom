# Axiom Nano 2.0 results

**Keep 1.9 as the reference.** Nano 2.0 learned to predict prose better
and fit the training curriculum more closely. It preserved the integrated
results but failed the [planned transfer criterion](PLAN.md). Its new
readers never activated on the 60 new questions. The standalone model
lost earlier skills. The 2.0 installation remains an opt-in experiment.

## Public comparison

| Public sample | Nano 1.9 | Nano 2.0 | Raw Qwen3.5-4B (4-bit) |
|---|---:|---:|---:|
| Four suites | 17/57 | 17/57 | 40/57 |
| Additional Python | 2/16 | 2/16 | 13/16 |
| Original seven suites | 29/70 | 29/70 | 38/70 |

These are [matched local samples](../../evals/nano20_results.json) from
previous versions. They measure regression on known public tasks. A
full leaderboard run would require different coverage. Both Axiom
versions include their readers and fallback models. Raw Qwen uses its own
chat template with thinking disabled. The comparison uses identical task
text, greedy first answers, a 2,048-token context limit and up to 384
output tokens. The [1.9 and Qwen results](../nano19/RESULTS.md) come
from verified earlier answers. We committed the [2.0 answer hashes](../../evals/nano20_first.json)
before [sandbox grading](../../evals/nano20_sandbox.json). No answer
retries, benchmark feedback or grader changes entered the comparison.

| Public suite | Nano 1.9 | Nano 2.0 | Raw Qwen3.5-4B (4-bit) |
|---|---:|---:|---:|
| Four suites, Compact RepoQA | 12/15 | 12/15 | 15/15 |
| Four suites, IFEval | 0/16 | 0/16 | 16/16 |
| Four suites, BFCL | 4/10 | 4/10 | 7/10 |
| Four suites, GSM8K | 1/16 | 1/16 | 2/16 |
| Additional HumanEval+ | 1/8 | 1/8 | 7/8 |
| Additional MBPP+ | 1/8 | 1/8 | 6/8 |
| Original HumanEval+ | 5/10 | 5/10 | 6/10 |
| Original MBPP+ | 6/10 | 6/10 | 9/10 |
| Original Polyglot | 0/10 | 0/10 | 0/10 |
| Original Compact RepoQA | 10/10 | 10/10 | 10/10 |
| Original IFEval | 0/10 | 0/10 | 6/10 |
| Original BFCL | 8/10 | 8/10 | 6/10 |
| Original GSM8K | 0/10 | 0/10 | 1/10 |

No public answer changed pass status. The integrated model used the
previous runtime on 128 of 143 prompts, including all 48 successes.
It used the new generator on 15 prompts and solved none. Both standalone
generators scored 0/143. There is no evidence of a public improvement.

## Independent transfer

The [new assessment](../../evals/unseen20.py) contains 30 pairs. Each
pair changes a detail that changes the correct answer. It covers 20
comprehension, 20 instruction and 20 Python tasks. We collected the
[1.9 and Qwen controls](../../evals/nano20_controls.json) before training.

Both integrated models scored **0/60** and completed **0/30** pairs.
Qwen scored 37/60 and completed 12/30 pairs. Every integrated 2.0
response used the 1.9 fallback. Requesting the generator directly moved
the score from zero to one comprehension answer, with no complete pair.
Routing alone cannot explain this gap.

A separate syntax check of the saved first answers found that all 20
integrated Python answers parsed as single functions, but none used the
requested function name. Only 9 of 20 direct 2.0 answers parsed as one
function. Two used the right name and none met the full signature
contract. This check used the [grader's](../../evals/unseen19.py) code
fence and signature rules. We did not rename, repair or rescore submissions.
Correcting a signature alone would not establish functional correctness.

## Retention

The integrated model had **zero gains and zero losses across 4,183
earlier prompts**. This counts changed outcomes, including the public
samples above. It does not imply 4,183 correct answers.

- Both versions passed 10/48 on the [earlier transfer sample](../../evals/unseen19.py)
  and completed 1/24 pairs. Both standalone generators passed 7/48,
  with two gains and two losses.
- Earlier reading stayed at 13/24 and the historical group at 305/2,176.
  That group excludes the original 70 public questions already counted.
- All 1,792 familiar prompts followed the previous path. We measured
  continuity without assigning a score to unchanged familiar outputs.

For these last 3,992 historical, reading and familiar prompts we stored
both responses only for the two changed routes. All other cases deferred
to the verified previous model. The native test rechecked every route
and prompt length on device. It also verified finite, changed weights
for all 80 generator tensors.

## What the 65M generator learned

The [training record](candidate.json) starts at the verified 1.9
checkpoint. The first phase predicted 1,352,392 tokens in 16,601 screened
paragraphs from 10,713 articles. The collector excluded the old education
pool and screened against 4,826 reserved prompts. The language development
set held out 358 other articles, with 42,967 tokens in 537 paragraphs.

The second phase used 24,064 turns per pass. They covered 8,192 structured
instructions, 6,144 Python programs, 6,144 earlier examples, 2,048 word
recovery tasks, 1,024 reasoning tasks and 512 function calls. The 6,144
training and 256 development programs passed 64,000 checks before fitting.
Training covered 658 operation chains. A first preparation attempt exposed
equivalent code across splits. We rebuilt the split and checked for shared
function bodies after normalizing names. Of the 64 development chains, 21
also occurred in the 1.9 pool. The earlier-skill development examples come
from a previous training pool. These scores measure fit within the current
curriculum.

Two passes, including paragraph rehearsal, predicted another 1,274,660
tokens in total. We selected the **first** pass by average loss across
five development groups (2.390 versus 2.423). The selected pass
used 636,434 targets, for 1,988,826 targets including pretraining. No Qwen
output, external teacher or benchmark solution entered either phase.

| Development measurement | 1.9 generator | After prose | Selected 2.0 generator |
|---|---:|---:|---:|
| Prose loss per token, lower is better | 5.634 | 4.796 | 4.991 |
| Python exact matches /256 | 15 | 8 | 245 |
| Instruction exact matches /256 | 6 | 3 | 38 |
| Word recovery exact matches /128 | 0 | 0 | 0 |
| Earlier skills exact matches /384 | 299 | 295 | 281 |

Prose loss decreased 11.4% from 1.9. Some of the initial language gain
disappeared during supervision. Exact matches require the expected token
at every position given the reference prefix, including the final stop.
The high Python development score reflects a narrow program grammar.
Only execution on independent prompts tests functional transfer.

In the separate [familiar diagnostic](../../evals/nano20_language.json),
the generator fell from 881 to 810 strict matches out of 1,792. It gained
70 and lost 141, with the largest net drop in formatting. None of the
[five weight blends](stability.json) recovered 1.9's earlier-skill
development loss. We kept the original selected checkpoint. The
integrated runtime can retain earlier behavior through its 1.9 fallback
even when the underlying generator regresses.

An independent CLI review on Apple Silicon found usable responses to six
familiar development requests, up from four. A new request to politely
ask a colleague for a revised schedule by Friday returned just `145`.
These observations illustrate the limits of open-ended generation and
are excluded from all benchmark scores.

## Decision and next experiment

Leave the default unchanged and preserve the 1.9 installation. Before
scaling training, measure whether the generator can copy unfamiliar
function signatures and follow new wording on disjoint development
families. Track signature correctness, executable behavior and earlier
skills separately. Compare direct generation with the integrated path
on another reserved set. A gain on familiar phrasing alone would repeat
the failure observed here.

Local verification used an Apple M1 Max, Python 3.11.17 and MLX 0.33.0.
All 288 GPU-enabled Nano tests passed. The main verification run had
946 tests with 27 skips. The five Qwen evaluation tests, 50 optional
image tests and five execution fixtures passed. The Nano run overlaps
the main suite. See the [recount instructions](README.md#recount-and-verify).
