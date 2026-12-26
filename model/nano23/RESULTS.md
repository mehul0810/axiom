# Axiom Nano 2.3 results

**Keep 2.3 experimental.** The adapter corrected four previously reviewed
failures. It made no verified improvement on new requests or public
samples. We found no lost successes across 5,669 prior checks. The
[decision](../../evals/nano23_decision.json) fails both improvement
requirements from the [plan](PLAN.md). The installed CLI stays unchanged.

## Matched public comparison

These are local samples, aggregated across the same three packets used
for [Nano 2.2](../nano22/BALANCED_RESULTS.md). They do not estimate
full-suite scores. Both Nano columns use the integrated model. Nano 2.2
is the retained preview with the 2.1 generator. Raw Qwen3.5-4B used
its own chat template, 4-bit weights and thinking disabled. All three
used greedy first answers, a 2,048-token context and a 384-token output
limit. The comparison reverified saved controls. Only unchanged paths
could reuse the corresponding 2.2 answer.

| Public sample | Nano 2.2 | Nano 2.3 | Raw Qwen3.5-4B |
|---|---:|---:|---:|
| Compact RepoQA | 22/25 | 22/25 | 25/25 |
| IFEval | 0/26 | 0/26 | 22/26 |
| BFCL | 12/20 | 12/20 | 13/20 |
| GSM8K | 1/26 | 1/26 | 3/26 |
| HumanEval+ | 6/18 | 6/18 | 13/18 |
| MBPP+ | 7/18 | 7/18 | 15/18 |
| Polyglot | 0/10 | 0/10 | 0/10 |
| **Total** | **48/143 (33.6%)** | **48/143 (33.6%)** | **91/143 (63.6%)** |

The four-suite packet scored 17, 17 and 40 of 57. Additional Python
scored 2, 2 and 13 of 16. The original seven-suite packet scored
29, 29 and 38 of 70. [All 143 decisions](../../evals/nano23_results.json)
deferred to the earlier model.

## Independent tasks

An independent author wrote [20 contrasts](../../evals/unseen23.py)
before training. Each pair changes a requirement. We collected the
[2.2 and Qwen controls](../../evals/nano23_controls.json) before fitting
and [froze candidate answers](../../evals/nano23_first.json) before grading.
The isolated grader assessed [40 new code submissions](../../evals/nano23_sandbox.json)
from the two controls. The candidate inherited every 2.2 response.

| Measure | Nano 2.2 | Nano 2.3 | Raw Qwen3.5-4B |
|---|---:|---:|---:|
| Instructions | 0/20 | 0/20 | 11/20 |
| Python execution | 0/20 | 0/20 | 15/20 |
| Total | 0/40 | 0/40 | 26/40 |
| Both sides correct | 0/20 | 0/20 | 8/20 |

## Why the router did not improve transfer

The router picked the correct class on 810 of 810 development prompts,
and the four specialists reproduced 660 of 660 development answers.
These examples shared template families with training. Neither figure
measures end-to-end generalization.

The specialists proposed **zero complete answers** for the 40 independent
requests, the 143 public samples and the 12 everyday prompts. A lower
classifier threshold alone would change none of them. The only proposals
across the 651 matched requests were 35 programs on an older development
set. None replaced a 2.2 answer. The [recount](../../evals/nano23.py) checks proposal coverage
separately from the final routes.

## Additional blind review

Each assessment used an independent agent to review shuffled, anonymous
first responses. One reviewer scored each packet, with code judged by
inspection. These small assessments are separate from the primary test.

| Assessment | Nano 2.2 | Nano 2.3 | Raw Qwen3.5-4B |
|---|---:|---:|---:|
| [Everyday requests](../../evals/nano23_supplement.json) | 0/12 | 0/12 | 9/12 |
| [Post-fit skills diagnostic](../../evals/nano23_scope.json) | 4/24 | 4/24 | 19/24 |
| Both sides of a diagnostic pair | 2/12 | 2/12 | 9/12 |
| Four known failures | 0/4 | 4/4 | 4/4 |

The post-fit diagnostic focused on the four advertised skills. All 24
answers used 2.2. The four known failures were reserved from training
but already known during design. They cover a reminder and three
short Python pipelines. The three corrected functions also passed ten
additional isolated inputs each. They are regression fixes.

In a separate source-blind CLI check on Apple Silicon, a height comparison
and a polite request worked. A request for a typed parity function
returned unrelated list-slicing code. This illustrates a remaining risk
when no specialist can interpret the request.

## Earlier skills

The 611 previously assessed requests include the 143 public samples,
228 earlier transfer requests and 240 development tasks. Nano 2.3 kept
13/228 earlier transfer successes, 0/120 exact instruction answers and
118/120 executed Python solutions. A [separate replay](../../evals/nano23_retention.json)
covered 3,992 historical decisions, 58 original or rephrased requests,
768 earlier development tasks and 240 pilot development tasks. Eight
decisions changed. All eight were correct before and after. No new gain
or loss appeared across the combined 5,669 checks. This protects measured
cases only.

## Next experiment

Hold the generator and current preview fixed. Before spending more time
on classifier fitting, build an independent development set with whole
wording families, structures and combinations absent from training.
Measure the fraction of requests that yield a complete, correct
interpretation and the fraction of incorrect proposals that escape
validation. Compare this approach with a small language-model update
on the same examples. Keep an untouched final set and the existing
per-answer retention gate. Repeating the current templates would leave
the main coverage problem untested.

[Local use, training evidence and verification](README.md)
