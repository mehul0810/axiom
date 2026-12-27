# Nano 3.0 results

**Keep Nano 3.0 experimental.** It learned the small passage set and
generated 13 working Python functions on new combinations of familiar
operations. Reading transfer missed the target and prior skills regressed.
The earlier checkpoints and installed defaults remain unchanged.

[Protocol](PLAN.md) · [Model and commands](README.md) ·
[Decision record](../../evals/nano30_results.json)

## New tasks and matched public controls

| Correct first responses | Nano 2.9 | Nano 3.0 | Pythia 70M | SmolLM2 135M | Raw Qwen3.5 4B |
|---|---:|---:|---:|---:|---:|
| Public subsets /143 | 0 | 1 | 0 | 4 | 91 |
| New reading /80 | 4 | 9 | 0 | 0 | 45 |
| Both reading answers /40 pairs | 0 | 0 | 0 | 0 | 16 |
| Executable Python /24 | 0 | 13 | 0 | 0 | 24 |
| Two-step arithmetic /12 | 0 | 0 | 0 | 0 | 0 |
| Two-step routes /12 | 0 | 2 | 0 | 0 | 1 |

All models used greedy first responses and a 2,048-token context.
The two Nanos used their own standalone weights and role markers.
Pythia and SmolLM2 were unmodified FP16 base models with plain prompts.
The 4-bit raw Qwen snapshot used chat formatting with thinking disabled.
Peer predictions never supplied training labels. The public comparison
reuses earlier verified responses for 2.9 and peers. Each new comparison
collected responses from all five models. The results are specific to
these subsets, formats and limits. The task families have different
origins and cannot be added into a single general intelligence score.

## Reading and word selection

The [new sample](../../evals/nano30_blind.py) contains 40 pairs. Twenty
swap facts and twenty change the question about a fixed passage.
A separate author wrote the set and another reviewer checked the keys.
Five wording issues were corrected before freezing. Each of the four
skills has 20 questions. Correct mention position is balanced within
each skill. The models first generated without a choice list, with a
32-token ceiling. An exact answer can have outer whitespace only.

The selected model gained six successes and lost one against 2.9, a
**6.25 percentage point** improvement. The 95% bootstrap interval spans
0 to 12.5 points across 10,000 resamples of whole pairs. The target was at
least ten points with the lower bound above zero and an improvement on
complete pairs. Neither Nano gave two correct answers on any pair.

[Separate ranking](../../evals/nano30_reading.json) scores each of four
alternative continuations by mean log probability per token, excluding
the prompt and end marker. Ties count as misses. The main Nano comparison
includes a leading space for both models to match the training boundary.
The old convention omits it for both. Free answers are unchanged.

| Diagnostic /80 | Nano 2.9 | Nano 3.0 |
|---|---:|---:|
| Generated one of the four words | 10 | 44 |
| Correct first choice, leading space | 19 | 15 |
| Question only, leading space | 25 | 21 |
| Correct first choice, old boundary | 19 | 19 |
| Question only, old boundary | 18 | 21 |

The decoder learned to copy plausible words more often. It still struggled
to identify the right word. Adding the passage to 3.0 with the new boundary
gained nine correct rankings and lost 15. The change was −7.5 points
(95% interval −17.5 to +2.5). Uniform guessing averages 20 of 80.
The same comparison for Qwen went from 18 to 48 correct.

## Code and reasoning

[New exercises](../../evals/nano30_tasks.json) used a 96-token ceiling.
The model had to write the entire function. Six withheld filter and
transformation combinations each had four outputs, including reversal,
sorting and sum. The function signature and primitive operations were
familiar. The held-out combinations and wording were new. All 24 of
Nano 3.0's answers entered execution. Thirteen passed and 11 failed.
Nano 2.9, Pythia and SmolLM2 each had 24 rejected answers. Qwen passed
all 24. Rejections include non-code and code outside the required
single-function Python subset, which can exclude valid implementations.

The [grader](../../evals/nano30_tasks.py) uses syntax checks, an isolated
Python interpreter, separate test code, a restricted temporary directory,
bounded output, CPU and wall time limits, and a peak resident-memory
check at Python trace events. Memory can grow between trace events.
The Mac rejected the initial data-segment limit during a reference
preflight. Correct and incorrect controls worked after the change. All
24 reference functions passed ten checks each before grading submissions.

A [second check](../../evals/nano30_confirm.json) used a separately written
oracle with 64 additional lists per task. This exploratory check was
separate from model selection and the main recount. No verdict changed. Nano 3.0
passed 3, 3, 3, 0, 3 and 1 of the four variants in the six groups.
It missed every variant of filtering odd inputs and tripling them.
The 24 tasks are related. Per-item statistics in the record overstate
the number of independent operation combinations.

An extra blank line was removed at the end of the grader source after
the first run. Because the record checks the full file hash, we kept
the original run locally and repeated collection and grading. All 240
responses across five models matched, including token counts and stop
indicators. The 120 code verdicts and the additional checks also matched.

Both reasoning successes were routes. This is too little evidence of
general multi-step ability. The score requires the exact integer or stop
name after trimming. Nano 3.0 returned a bare integer on all 12 arithmetic
questions and missed every answer. Qwen gave no bare integer on those
questions and reached the generation limit six times. Its strict scores
do not establish an arithmetic disadvantage.

## Public benchmark subsets

| Public first answers | Nano 2.9 | Nano 3.0 | Pythia | SmolLM2 | Raw Qwen |
|---|---:|---:|---:|---:|---:|
| Compact RepoQA /25 | 0 | 0 | 0 | 0 | 25 |
| IFEval /26 | 0 | 1 | 0 | 3 | 22 |
| BFCL /20 | 0 | 0 | 0 | 0 | 13 |
| GSM8K /26 | 0 | 0 | 0 | 0 | 3 |
| HumanEval+ /18 | 0 | 0 | 0 | 0 | 13 |
| MBPP+ /18 | 0 | 0 | 0 | 1 | 15 |
| Polyglot /10 | 0 | 0 | 0 | 0 | 0 |
| **Total /143** | **0** | **1** | **0** | **4** | **91** |

The [historical replay](../../evals/nano30_regression.json) used the same
384-token ceiling and checked 230 code submissions. It reused 191
isolated verdicts only on exact matches of grader, full case and answer.
One additional IFEval success gives p = 1 on the paired test. Public
coding remained at 0/46. Broad coding transfer is unproven.

## Retention

| Repeated checks | Nano 2.9 | Nano 3.0 | Gained | Lost |
|---|---:|---:|---:|---:|
| Original 2.9 questions /80 | 9 | 15 | 7 | 1 |
| Confirmation /80 | 7 | 10 | 6 | 3 |
| Earlier questions /160 | 16 | 21 | 10 | 5 |
| Earlier confirmation /80 | 9 | 12 | 5 | 2 |
| Earlier transfer /120 | 11 | 14 | 9 | 6 |
| Earlier reading /80 | 3 | 21 | 18 | 0 |
| **Generated including public /743** | **55** | **94** | **56** | **17** |
| Separate reading generation /120 | 4 | 18 | 17 | 3 |
| Same 120 ranked, original boundary | 31 | 30 | 6 | 7 |
| Teacher-forced whole sequences /2,176 | 1,063 | 1,027 | 70 | 106 |

The teacher-forced check gives the model each correct preceding token.
The full decoder must predict every answer token and the end marker.
Loss on the same 331 held-out prose paragraphs increased from 5.590 to
6.521 nats per token across 36,217 targets. These are previous controls.
They are separate from the new reading, reasoning and coding results.

## Matched training and resources

[Training records](fit.json) cover 192 small-set updates followed by 384
mixed updates in each configuration. Both used 62,418 supervised tokens
including repeats and end markers, identical batches and identical
initial effective parameters. The decision used only development results
after the learning check. A separate run of the training command on this
Mac reproduced both saved weight digests and selected the same configuration.

| Measurement | Frozen trunk | Last two blocks trainable |
|---|---:|---:|
| Parameters updated | 4,712,961 | 13,808,641 |
| Preferred correct training answer before /128 | 63 | 63 |
| After 24 small-set passes /128 | 126 | 128 |
| Both preferred /64 | 62 | 64 |
| Both preferred after mixed training /64 | 60 | 60 |
| Complete token agreement after mixed training /128 | 122 | 124 |
| Development ranking /80 | 15 | 24 |
| Development free answers /80 | 10 | 15 |
| Code development agreement /48 | 1 | 1 |
| Arithmetic development agreement /48 | 0 | 1 |
| Rehearsal control agreement /96 | 33 | 30 |
| Training and learning checks, seconds | 32.58 | 38.98 |
| Peak MLX allocation during training, MiB | 1,278.3 | 1,728.8 |

The learning test ranks two known answers per question. Its high scores
measure fit to repeated examples. The code, arithmetic and rehearsal
development controls use complete teacher-forced agreement. The development
code metric includes tracing and uses different tasks from the 24 executable
functions. The selected fit had 13,808,641 trainable parameters.

On the 32 GiB Apple M1 Max with MLX 0.33.0, the selected update adds
52.7 MiB of weights and reuses a 249.4 MiB trunk file, 302.1 MiB total
logical weight dependencies. The [replay worker](../../evals/nano30_replay_worker.py)
generated 3,886 tokens including stops in 67.26 seconds over 743 prompts
after loading. Peak worker MLX allocation including loading was 712.8 MiB.
These are single-run device allocator measurements. They exclude other
processes and do not measure whole-system peak memory.

## Independent CLI check

A reviewer used only the command line on macOS 27.0.1 arm64 with Python
3.11.17. Checkpoint verification and blank-input rejection worked. The
first report request arrived before sealing and failed on the missing
record. After sealing, the reviewer reproduced the table and the decision.
Generation needed a session with Metal access. Three additional prompts
all failed. These observations are separate from the frozen sets.

In the reviewer's passage Tala received a blue envelope and Jori a green
one. Asked who received each color, the model returned `Theblue envelope`
both times. In a separate question about 17 lanterns with five taken
inside, it replied `17` instead of `12`.

## Next experiment

Keep the model local. Test whether explicit passage evidence supervision
can separate the correct word from a plausible distractor. Compare against
the same network with an added constraint on changes to previously learned
outputs during rehearsal. Use untouched paired passages and new coding
families. Measure arithmetic independently and require retention before
any larger training run. No distillation or quantization was performed.
