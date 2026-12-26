# Nano 1.5 evaluation

**Keep 1.5 experimental.** It improved on the independent multi-step set
and passed the planned paired significance test against Nano 1.3. It
missed both minimum gains and lost a correct answer on the new set.
The existing models and default commands remain unchanged. Keep the
larger run on hold.

## Independent multi-step evaluation

The [decision rules](PLAN.md) and [240 tasks](../../evals/blind15.json)
were fixed at `16aee89`. Each adjacent pair changes the answer. A second
reader solved the questions without the keys and agreed on all 240.
One pair was clarified before any inference. We collected [eight raw
control runs](../../evals/nano15_pins.json) without grading them. After
development we froze the [1.5 checkpoint](candidate.json) at `6ea88cc`
before grading the independent and historical evaluations.

| Measure | Nano 1.3 | Nano 1.4 | Nano 1.5 | Requirement vs 1.3 |
|---|---:|---:|---:|---|
| New questions | 11/240 | 21/240 | 27/240 | Gain at least 24 |
| Both questions correct | 0/120 | 2/120 | 8/120 | Gain at least 10 |
| Categories with a net pair gain | Reference | 2 | 3 | At least 2 |
| Correct 1.3 answers lost on new questions | Reference | 1 | 1 | Zero |
| Exact two-sided paired sign test | Reference | 0.5 | 0.0078125 | p < 0.05 |

First-response accuracy went from 4.58% for 1.3 to 11.25% for 1.5.
Of 22 changed responses, 17 became correct, one became incorrect and
four changed without becoming correct. The ten retained answers had
identical text. All eight additional complete pairs were gains. Six
came from expressions, one from stories and one from program output.
Three responses reached the 384-token limit. The trimmed answer stayed
the same on both variants for 50 pairs, versus 51 for 1.3 and 30 for Qwen.

Compared with the rejected 1.4 trial, 1.5 gained 15 answers and lost
nine. It gained seven complete pairs and lost one. The paired test
against 1.4 gives p = 0.0703125. Only the comparison with the designated
1.3 baseline met the significance criterion.

| New task | 1.3 /40 | 1.4 /40 | 1.5 /40 | Qwen /40 | 1.5 pairs /20 |
|---|---:|---:|---:|---:|---:|
| Word problems | 1 | 1 | 3 | 4 | 1 |
| Arithmetic expressions | 3 | 6 | 14 | 9 | 6 |
| Program output | 1 | 1 | 3 | 13 | 1 |
| Transitive order | 0 | 1 | 0 | 15 | 0 |
| State changes | 3 | 4 | 4 | 9 | 0 |
| Linked reading | 3 | 8 | 3 | 34 | 0 |

The new loss was `blind15-049`. The expression `4 * 5 - 6 * 2` requires
two independent products before subtraction. Nano 1.3 answered 8.
Nano 1.5 answered 28, consistent with multiplying the running result
after the subtraction. The new decoder stores only one intermediate
result. This example illustrates why agreement between two readers
with the same representation can still produce an incorrect answer.

## Raw comparisons

Each model received only the same ordered prompts and identifiers.
Greedy decoding used a 2,048-token context and a 384-token response cap.
All nine models answered the new packet. Only 1.5 reran the earlier
1,446 cases. Other results on earlier tasks come from the [verified
1.4 comparison](../../evals/nano14_results.json). There were no retries
to improve answers. Qwen had no role in Nano training or inference.

| Raw model | New /240 | Pairs /120 | Broad /400 | 1.3 /160 | 1.2 /128 | Grounding /160 | Transfer /48 | 1.1 /480 | Public /70 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Axiom 65M | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Axiom 156M | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Nano 1.0 | 3 | 0 | 3 | 0 | 0 | 0 | 0 | 1 | 0 |
| Nano 1.1 | 9 | 0 | 5 | 0 | 0 | 0 | 1 | 16 | 0 |
| Nano 1.2 | 11 | 0 | 43 | 12 | 12 | 15 | 1 | 18 | 1 |
| Nano 1.3 | 11 | 0 | 48 | 22 | 13 | 19 | 1 | 21 | 1 |
| Nano 1.4 | 21 | 2 | 62 | 31 | 18 | 24 | 4 | 34 | 1 |
| Nano 1.5 | 27 | 8 | 48 | 24 | 15 | 19 | 3 | 22 | 1 |
| Qwen3.5-4B 4-bit | 84 | 25 | 248 | 119 | 79 | 134 | 30 | 365 | 38 |

## Earlier skills and safeguards

On the 1,446 earlier questions Nano 1.5 preserved all **125** correct
1.3 answers with identical text. Seven responses changed, all from wrong
to correct, for **132/1,446**. The gains comprised two arithmetic
problems each on the 1.3, 1.2 and transfer packets plus one JavaScript
output on the 1.1 packet. The [familiar check](../../evals/nano15_familiar.json)
found no new action on any of the separate 1,792 development turns.
Those paths reuse the same frozen extraction heads and language model.

The choice of baseline matters. We started from 1.3 because [1.4 lost
skills](../nano14/RESULTS.md). That rejected checkpoint nevertheless
answered **174/1,446** earlier questions correctly. Compared directly
with 1.4, Nano 1.5 lost 56 correct answers and gained 14. Only one of the
57 historical successes that 1.4 added over 1.3 survived in 1.5. On the new
240 questions, 1.5 kept two of the 11 successes unique to 1.4 over 1.3.
Neither checkpoint dominates the other.

On the general 400-case packet, 1.5 returned exactly the same answers
as 1.3, including two blank replies. Both scored 48/400 with eight
complete pairs. The 70-case public sample also stayed unchanged at 1/70.
The sole success was RepoQA. The other six ten-case samples were HumanEval+,
MBPP+, Polyglot, IFEval, BFCL and GSM8K. These are local samples and
cannot establish official full-suite scores. The model missed both broad targets,
120/400 and 7/70.

## Matched development trials

We trained each variant from the same 1.3 base for two passes of 264,000
examples. The second substituted 32,000 new stories and 16,000 new reading
examples. Both retained the same 12,800 training prompts for measuring
agreement with the frozen language model. Exactly 1,729 matched, including
stop tokens. The [selection rule](SELECTION.md) used development only.

| Trial | Source turn tokens | Updates | Added correct /200 | New wrong actions | Familiar losses /1,792 |
|---|---:|---:|---:|---:|---:|
| [First](initial.json) | 12,225,089 | 4,126 | 84 | 0 | 0 |
| [Second](alternative.json) | 12,139,659 | 4,126 | 91 | 0 | 0 |

The first trial used code at `7b3749d`. The alternative used `599d4d6`.
Measured training loops took about 88 and 92 seconds on the local
Apple M1 Max using MLX 0.33.0. Those times exclude the data build,
protection pass, validation, checkpoint writes and benchmarks. All 154
parent tensors matched on export. Every selected reader weight was finite.

On the [200 development prompts](development.py), the selected model
added 40 correct expression answers, 40 program outputs and 11 ordering
answers. The two readers agreed on no new action for the 40 stories,
20 reading prompts or 20 state questions. The earlier model already
handled seven of the state questions through its extraction path.
Development covers only ten underlying patterns. Its gains overstate
transfer to independently authored tasks.

The [decimal diagnostic](../../evals/nano15_diagnostics.py) reproduced
all 977,460 supervised transitions from 3,758 distinct learned states.
With operands and operations supplied, it gave 20,422 correct results,
300 abstentions and no incorrect results within the tested bounds.
It covered inputs 0 through 99, second factors and divisors 1 through
20, and nonnegative results up to 999. It can overlap with training
and measures only arithmetic after the plan is supplied.

## Separate CLI check

A reviewer who had no access to the source, evaluation prompts or
keys prepared ten new pairs before inference. Using a 48-token cap,
1.5 scored 6/20 versus 4/20 for 1.3. It gained four answers and lost
two. Complete pairs rose from one to two. This small exploratory check
used a different budget and stays separate from the 240-question test.
The example in the [usage guide](README.md) returned 69 at the default
token limit.

## Next step

Test a decoder that can represent two independent intermediate results.
Compare it with the current single running value on newly generated,
verified expression trees. Include requests that change which quantities
belong together without changing their values. For language, prioritize
questions requiring evidence about multiple entities. Preserve the original
response when the proposed plan cannot account for the requested structure.
Use new development forms and a separately written test set. Keep these
[results](../../evals/nano15_results.json) fixed as historical evidence.
