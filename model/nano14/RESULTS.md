# Nano 1.4 evaluation

**The candidate failed the retention and generalization checks.** It answered
62/400 new questions correctly (15.5%), up from 48 (12%). It lost five of
Nano 1.3's 77 earlier successes and three more on the new packet. Keep the
original models and defaults, and hold the larger training run. The 1.4
checkpoint is available locally for research only.

## Decision against the original plan

| Measure | Nano 1.3 | Nano 1.4 | Required for 1.4 |
|---|---:|---:|---:|
| New answers | 48/400 | 62/400 | At least 120 |
| Both answers correct | 8/200 | 12/200 | At least 50 |
| Public sample | 1/70 | 1/70 | At least 7 |
| Earlier correct answers retained | 77/77 | 72/77 | All 77 |
| Correct answers retained on new questions | 48/48 | 45/48 | All 48 |
| Categories improved among math, reasoning and output | Reference | 2/3 | At least 2 |
| Exact two-sided paired sign test | Reference | p = 0.125 | Gain with p < 0.05 |

We froze the [plan](PLAN.md) and [400 questions](../../evals/blind14.json)
at `428394b`, then pinned the [seven control runs](../../evals/nano14_pins.json)
at `c8bfc1c` and the [completed candidate](candidate.json) at `b6dd526`
before grading. A second reader independently answered all 400 questions
and agreed with the keys. Two pairs raised interpretation concerns about
synonyms and ambiguity. The primary result retains all pairs. Excluding
339–340 and 343–344 as a sensitivity check leaves the same four gains,
zero losses and p = 0.125 on 198 pairs.

We count a pair only when both answers are correct. Changing one fact or
instruction in a pair changes the expected answer. Nano 1.4 gave identical
trimmed answers on 93 pairs, compared with 92 for 1.3 and 27 for Qwen.
The four additional complete pairs came from copying values (three)
and arithmetic (one). This sample fails to establish a statistically
significant improvement by the planned test.

## First responses

All eight models answered the new questions independently. Only Nano 1.4
reran the earlier 1,046 tasks. The other arms use the [pinned earlier
reports](../../evals/nano13_results.json). The [inference worker](../../evals/nano14_worker.py)
received identifiers and prompts only. The comparison used greedy decoding
with a 2,048-token context and a 384-token response limit. There were no
retries or answer repairs. Qwen served only as a comparison.

| Raw model | New /400 | Pairs /200 | 1.3 set /160 | 1.2 set /128 | Grounding /160 | Transfer /48 | 1.1 set /480 | Public /70 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Axiom 65M | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Axiom 156M | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Nano 1.0 | 3 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| Nano 1.1 | 5 | 0 | 0 | 0 | 0 | 1 | 16 | 0 |
| Nano 1.2 | 43 | 6 | 12 | 12 | 15 | 1 | 18 | 1 |
| Nano 1.3 | 48 | 8 | 22 | 13 | 19 | 1 | 21 | 1 |
| Nano 1.4 | 62 | 12 | 31 | 18 | 24 | 4 | 34 | 1 |
| Qwen3.5-4B 4-bit | 248 | 110 | 119 | 79 | 134 | 30 | 365 | 38 |

| New task | 1.3 /50 | 1.4 /50 | Qwen /50 | 1.3 pairs /25 | 1.4 pairs /25 |
|---|---:|---:|---:|---:|---:|
| Copy a value | 14 | 19 | 43 | 6 | 9 |
| Read prose | 4 | 9 | 43 | 1 | 1 |
| Identify a function | 26 | 26 | 44 | 1 | 1 |
| Typed JSON | 0 | 0 | 16 | 0 | 0 |
| Tool arguments | 0 | 0 | 47 | 0 | 0 |
| Arithmetic | 2 | 4 | 14 | 0 | 1 |
| Reasoning | 1 | 3 | 16 | 0 | 0 |
| Predict output | 1 | 1 | 25 | 0 | 0 |

Of 94 changed answers, 17 became correct and three became incorrect.
The losses were `blind14-085` (prose), `blind14-256` (arithmetic) and
`blind14-317` (reasoning). All 45 retained successes had identical text.
Copy and prose account for ten of the 14 net gains. Among 100 JSON and
tool replies, 51 parsed as objects, up from 49. None fully matched the
required values and types. Eleven new replies reached the cap. There
were no empty 1.4 replies on any of the seven sets.

The public sample has ten cases each from HumanEval+, MBPP+, Polyglot,
RepoQA, IFEval, BFCL and GSM8K. The only success for Nano 1.2 through 1.4
was the same RepoQA case. These are local samples and cannot establish
a full-suite benchmark score.

## Earlier skills

Across 1,046 earlier cases, the [audit](../../evals/nano14.py) counted
112 correct answers versus 77. There were 40 gains and five losses.
All 72 retained answers had identical text. The five losses came from
the 480-case packet, specifically `blind11-python-56`, `blind11-math-10`,
`blind11-math-27`, `blind11-math-36` and `blind11-reason-33`.
All 154 parent tensors matched after export. A new learned action can
replace a correct response from the frozen language model, so weight
equality alone does not guarantee retention.

The separate [familiar development comparison](../../evals/nano14_retention.py)
covered 1,024 Nano 1.0 turns and 768 Nano 1.1 turns. The two models share
an identical path on 1,140 turns. We decoded both versions on the other
652. A success requires an exact match and a stop within 384 tokens.
The resulting 49 net gains include substantial losses on familiar tasks.

| Familiar split | Cases | Changed | Gained | Lost |
|---|---:|---:|---:|---:|
| Original 1.0 | 1,024 | 306 | 144 | 49 |
| 1.1 math | 128 | 41 | 8 | 21 |
| 1.1 logic | 128 | 60 | 12 | 37 |
| 1.1 schema | 128 | 8 | 0 | 8 |
| 1.1 implementation, execution and format | 384 | 0 | 0 | 0 |
| Total | 1,792 | 415 | 164 | 115 |

## What the model learned

One pass over [515,503 checked examples](curriculum.json) represented
25,000,407 non-padding instruction and response tokens. We trained 764,335
new parameters and kept 65,910,431 fixed. The 4,028 updates took about
220 seconds on an Apple M1 Max with MLX 0.33.0, excluding preparation,
model loading, validation, checkpoint writes and evaluation.

The [development prompts](development.py) measure selected actions before
language fallback. Each set uses a few instruction patterns with different
values. The scores show why development performance on related templates
is a poor estimate of generalization.

| Update | Mean loss | Math /32 | Output /32 | Logic /16 | Reading /16 | Structured /32 | 1.3 dev /80 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1,007 | 3.373 | 16 | 32 | 0 | 7 | 8 | 40 |
| 2,014 | 1.682 | 17 | 32 | 0 | 14 | 3 | 40 |
| 3,021 | 1.226 | 18 | 29 | 0 | 16 | 3 | 39 |
| 4,028 | 1.028 | 16 | 32 | 0 | 14 | 3 | 39 |

The [numeric diagnostic](../../evals/nano14_numeric.py) separates the
decimal decoder from interpreting the question. All 1,269,162 training
transitions matched their labels, covering 3,770 distinct states.
Given the correct operands and operation, the decoder produced 20,514
correct answers, 208 abstentions and zero wrong answers. This check
uses all valid nonnegative results up to 999 for inputs from 0 to 99,
with factors and divisors from 1 to 20 for multiplication, floor division
and remainder. Training overlap is possible. It measures a component only.

In a separate post-training diagnostic, six courier questions each used
four combinations of quantities. The 24 prompts passed exact and 12-word
overlap checks against 1.4 training prompts. Before confidence thresholds,
the first operation was correct 20 times and the full sequence 16 times.
The action path returned 13 answers, nine correct. It abstained on every
multiplication prompt despite ranking multiplication first. It missed the
operation sequence and returned a wrong answer on all four two-step
prompts. No earlier output head acted on these probes. This check excludes
language fallback and has no role in acceptance.

## Next experiment

Start from 1.3. On independent development examples, measure when a new
action helps and when it overrides a correct parent response. Train the
decision to defer with verified examples of both outcomes. Hold out entire
families of wording and program structure during development. For arithmetic,
vary the requested operation while keeping the facts fixed. Include
additional tests of operand order and intermediate steps. Require retention
on familiar math, logic and schema before evaluating a new candidate on a
fresh, independently written packet. Keep these [seven reports](../../evals/nano14_results.json)
as the record of this experiment. Never train on their answers.
