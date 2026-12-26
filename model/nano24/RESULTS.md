# Axiom Nano 2.4 results

**Retain the 2.3 preview.** The updated generator improved on its
development set and solved one more public task on its own. It lost
85 earlier successes and failed to solve any complete new reading pair.
The first integrated trial lost one earlier success. It matched 2.3 on
the public samples and both new tests. The [original decision](../../evals/nano24_decision.json)
failed the [criteria set before training](PLAN.md). No installation or
default changed.

## Matched public samples

| Public sample | Nano 2.3 | Nano 2.4 | Raw Qwen3.5-4B |
|---|---:|---:|---:|
| Compact RepoQA | 22/25 | 22/25 | 25/25 |
| IFEval | 0/26 | 0/26 | 22/26 |
| BFCL | 12/20 | 12/20 | 13/20 |
| GSM8K | 1/26 | 1/26 | 3/26 |
| HumanEval+ | 6/18 | 6/18 | 13/18 |
| MBPP+ | 7/18 | 7/18 | 15/18 |
| Polyglot | 0/10 | 0/10 | 0/10 |
| **Total** | **48/143 (33.6%)** | **48/143 (33.6%)** | **91/143 (63.6%)** |

Both Nano columns include the existing routing and specialist models.
The [comparison](../../evals/nano24_results.json) uses the same three
local samples as [2.3](../nano23/RESULTS.md). These are sample counts
only. Each model used its native format, greedy first answer, a 2,048-token
context and up to 384 output tokens. Raw Qwen used 4-bit weights with
thinking disabled. Qwen supplied no training data or weights.

We reverified the saved public controls. The integrated trial inherited
all 143 earlier responses. In a [standalone evaluation](../../evals/nano24_raw.json)
the 2.3 generator scored 0/143 and the 2.4 generator scored 1/143,
on HumanEval+. The raw comparison includes 46 newly graded code submissions.
One additional success is too little evidence for a general coding gain.

## First test on new requests

The [80 requests](../../evals/unseen24.py) were independently authored
and reserved before training. The [controls](../../evals/nano24_controls.json)
were frozen before fitting. Both versions of each pair must pass for
the pair to count. We froze candidate answers before grading and used
the isolated code runner for 80 new Python submissions.

| Test | Nano 2.3 | Nano 2.4 | Raw Qwen3.5-4B |
|---|---:|---:|---:|
| Instructions | 0/20 | 0/20 | 6/20 |
| Python execution | 0/20 | 0/20 | 17/20 |
| **Broad tasks** | **0/40** | **0/40** | **23/40** |
| Complete broad pairs | 0/20 | 0/20 | 9/20 |
| **Reading** | **9/40** | **9/40** | **39/40** |
| Complete reading pairs | 2/20 | 2/20 | 19/20 |

The integrated reader offered two answers per test. Only one reading
proposal matched its reference. All four proposals deferred to 2.3.
The trained reader therefore changed none of the 80 final responses.
Relaxing the acceptance threshold alone would also admit errors.

| Standalone generation | 2.3 base | 2.4 base | Gained | Lost |
|---|---:|---:|---:|---:|
| Broad tasks | 1/40 | 1/40 | 1 | 1 |
| Reading | 2/40 | 3/40 | 2 | 1 |
| Complete broad pairs | 0/20 | 0/20 | 0 | 0 |
| Complete reading pairs | 0/20 | 0/20 | 0 | 0 |

The only broad success for each generator was an instruction. They
solved different instructions. The raw scores show no reliable evidence
that the generator can track a change to a fact across paired prompts.

## What changed during training

The [training run](README.md) updated the full generator and trained
a reader on 18,824 checked examples. Most new lessons used synthetic
stories and records with mechanically verifiable answers. The starting
weights were the 2.1 language weights retained in 2.3.

The [full update](fit.json) increased the number of exact answers
but also increased answer-token loss. Before generating the first test
answers, we compared four fractions of the generator update. We
[selected the halfway point](selection.json) using only development
examples. The reader weights came from the full fit.

| Generator update | Exact on development | Answer-token loss |
|---|---:|---:|
| Starting weights | 32/666 | 4.6758 |
| 25% | 40/666 | 4.4759 |
| **50%** | **55/666** | **4.4055** |
| 75% | 51/666 | 4.5708 |
| 100% | 49/666 | 4.8781 |

Exact here requires correct predictions for all supervised tokens
including the end marker, given the preceding reference tokens.
These development examples share training families and were used
to choose the weights. Only the separate first tests measure transfer.

## Retention

| Raw teacher-forced checks | 2.3 base | 2.4 base | Gained | Lost |
|---|---:|---:|---:|---:|
| Familiar tasks | 787/1,792 | 789/1,792 | 69 | 67 |
| Earlier development | 271/384 | 272/384 | 19 | 18 |
| **Total** | **1,058/2,176** | **1,061/2,176** | **88** | **85** |

The net gain of three conceals 85 regressions. Separately, the integrated
trial gained one and lost one across 5,749 earlier decisions. These
include the 143 public samples among 651 previously compared responses
plus [5,098 additional checks](../../evals/nano24_retention.json).
The counts measure decisions, which can include related examples.
They are not estimates of independent future requests.

## Separate fallback check

After the first trial we froze [one alternative](RECOVERY.md), with
no further training. It lets 2.3 draft the answer. On a short detail
question it can replace a fallback draft using the learned boundaries
and the updated generator's first-token probabilities. The draft and
replacement share the original output limit. This policy uses both
models and adds work when it evaluates a replacement.

The [replay](../../evals/nano24_preserved.json) covered 5,829 decisions,
including the original 80 new requests, now treated as familiar. The
policy rerouted 89, gained **23**, lost **zero** and left zero unresolved.
Eighteen gains came from earlier retention checks, four from two older
transfer tests and one from the original 40 broad tasks. The public
result stayed 48/143. These gains belong to the combined system.
The standalone generator still lost 85 earlier successes.

We tested this policy once on a [separate reading set](../../evals/nano24_confirmation.py)
screened against training, development and earlier tests. The
[controls](../../evals/nano24_confirm_controls.json) and
[candidate answers](../../evals/nano24_preserved_first.json) were
frozen before grading.

| New reading test | Nano 2.3 | 2.4 fallback | Raw Qwen3.5-4B |
|---|---:|---:|---:|
| Correct answers | 13/40 | 13/40 | 34/40 |
| Complete pairs | 5/20 | 5/20 | 15/20 |

The two replacements changed neither verdict. The policy passed the
earlier retention check and failed both improvement criteria. We did
not select another variant on these answers.

## Limits and next experiment

Literal matching penalizes extra words even with a correct fact. In
source-blind CLI checks on the M1 Max with macOS 27.0.1, Python 3.11.17
and MLX 0.33.0, the first integrated trial returned the right place with
an extra article on one request and the wrong color on another. The
standalone generator missed both. A separate reviewer tested the
post-trial policy with two prompts changing the location of an umbrella
from a bakery to a library. It retained the earlier fallback on both
and returned `155` and `did`. These examples are outside the scored tests.

Independent review found that the separate fallback can consider
formatting instructions outside the detected question or part of a
comma-separated number. A literal match in the prompt does not establish
that the phrase answers the question. The review did not measure how
often either error occurred.

For the next experiment, hold out whole source genres and authors.
Use varied, independently reviewed passages with distractors, changed
facts and unanswerable questions. Separate source text from instructions
and preserve complete numbers. Compare a small adapter against a full
update with a penalty for drifting from the frozen Nano generator on
verified prior training examples. Match the supervised token budgets.
Check individual lost successes on separate development material before
opening a fresh test. Keep these exposed examples for regression only.
