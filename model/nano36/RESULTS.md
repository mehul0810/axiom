# Nano 3.6 results

**Keep the installed model unchanged.** Training reproduced exactly
on the same Mac. Nano 3.6 abstained correctly on four more missing
facts and solved more held-out Python combinations. It lost earlier
successes. New reasoning and the public total were unchanged.

[Study plan](PLAN.md) · [Model and local commands](README.md) ·
[Five-model report](../../evals/nano36_report.json) ·
[Previous study](../nano35/RESULTS.md)

## Seven public benchmark subsets

| Correct | Nano 3.5 | Nano 3.6 | Pythia 70M | SmolLM2 135M | Raw Qwen3.5 4B |
|---|---:|---:|---:|---:|---:|
| Compact RepoQA /25 | 0 | 0 | 0 | 0 | 25 |
| IFEval /26 | 1 | 1 | 0 | 3 | 22 |
| BFCL /20 | 0 | 0 | 0 | 0 | 13 |
| GSM8K /26 | 0 | 0 | 0 | 0 | 3 |
| HumanEval+ /18 | 0 | 0 | 0 | 0 | 13 |
| MBPP+ /18 | 0 | 0 | 0 | 1 | 15 |
| Polyglot /10 | 0 | 0 | 0 | 0 | 0 |
| Total /143 | 1 | 1 | 0 | 4 | 91 |

The [text comparison](../../evals/nano36_diagnosis.json) found no
changes to any of the 143 public answers. The only pass
for each was the same IFEval case. These are local subsets scored on
the first answer. The total applies only to these prompts. The
[replay](../../evals/nano36_history.json) checked the saved 3.5 and
peer results against their original inputs. It reused 230 matching
execution verdicts across the five models.

The [comparison models](../../evals/nano36_controls.json) use their
own formats. Pythia and SmolLM2 receive plain text. Qwen3.5 4B uses
the raw 4-bit chat checkpoint with thinking disabled. Nano uses its
own role markers. The three external models provided no training
labels, weights or inference to Nano.

## Independent reading, reasoning and abstention

| Correct | Nano 3.5 | Nano 3.6 | Pythia 70M | SmolLM2 135M | Raw Qwen3.5 4B |
|---|---:|---:|---:|---:|---:|
| Primary free answers /80 | 15 | 15 | 0 | 0 | 50 |
| Complete stories /40 | 2 | 2 | 0 | 0 | 18 |
| Literal /20 | 10 | 10 | 0 | 0 | 14 |
| Relation /20 | 1 | 1 | 0 | 0 | 12 |
| Time order /20 | 3 | 3 | 0 | 0 | 9 |
| Inference /20 | 1 | 1 | 0 | 0 | 15 |
| Reasoning subtotal /60 | 5 | 5 | 0 | 0 | 36 |
| Alternate wording /80 | 17 | 17 | 0 | 0 | 55 |
| Same item under both wordings /80 | 12 | 12 | 0 | 0 | 45 |
| Complete stories under both /40 | 1 | 1 | 0 | 0 | 15 |
| Question first /80 | 18 | 18 | 0 | 0 | 47 |
| Passage first /80 | 14 | 14 | 0 | 0 | 58 |
| Primary ranking with passage /80 | 25 | 25 | 19 | 20 | 55 |
| Primary ranking without passage /80 | 6 | 6 | 19 | 13 | 28 |
| Answerable /40 | 7 | 10 | 0 | 0 | 26 |
| Missing /40 | 5 | 9 | 0 | 0 | 26 |
| Both conditions /40 | 1 | 1 | 0 | 0 | 17 |

All five models answered the same 240 new prompts. The [independent
panel](../../evals/nano36_panel.py) tests 40 stories with two
questions or variations apiece, then switches the order of the passage
and question for the same 80 items. An additional 40 pairs each
replace a necessary fact with a distractor. Both versions of the
question ask for one word and explicitly allow `unknown` when evidence
is missing. The rows above overlap. Reasoning combines relation,
time order and inference.

The [first responses](../../evals/nano36_reading.json) show that
3.6 got four more missing cases right with no losses. The gain
was 10 percentage points with a paired 95% interval of +2.5 to +20.
On answerable cases it gained four and lost one, a net +7.5 points
with an interval of −2.5 to +17.5. It still answered only **one of
40 pairs** correctly in both conditions. These results provide little
evidence of reliable decisions about when to abstain.

All 80 primary free answers matched the parent text exactly. Two
alternate answers changed, with no change to correctness. The
four-choice ranking test showed 24 gains and five losses for 3.6
when given the passage. The estimated gain was 23.75 points, with
a 95% interval of +11.25 to +36.25 from resampling whole stories.
This compares the model with itself. Free answers never saw choices.

### Why free answers did not improve

A [diagnostic replay](../../evals/nano36_diagnosis.py) reproduced every
primary answer, stop decision and generated token count. On 79 items
a confident first token from 3.5 matched the start of a prompt word.
The decoder preserved those answers. On the last item the new reader
had insufficient confidence in its choice. The decoder accepted zero
new words.

The reader's highest-scoring source word matched 14 of the 80 labels.
It found nine correct words the decoder missed and missed ten that
the decoder got right. Those are diagnostic observations only.
Blindly adopting its top word would have lost one net success and
ten previously correct answers.

## Fixed Python exercises

| Correct | Nano 3.5 | Nano 3.6 | Pythia 70M | SmolLM2 135M | Raw Qwen3.5 4B |
|---|---:|---:|---:|---:|---:|
| Specification /24 | 1 | 1 | 0 | 0 | 18 |
| Email /24 | 1 | 3 | 0 | 0 | 24 |
| Both versions /24 | 0 | 0 | 0 | 0 | 18 |

Nano 3.6 passed four of 48 descriptions, up from two. The restricted
checker rejected four submissions and 40 failed execution tests.
The four passes came from different functions. No function passed
under both descriptions. The new coding path predicts fields for
a bounded Python renderer, so gains in this domain give limited
evidence about open-ended programming.

## What was retained

| Earlier check | Nano 3.5 | Nano 3.6 | Gained | Lost |
|---|---:|---:|---:|---:|
| Generated answers including public /743 | 97 | 102 | 8 | 3 |
| Whole sequences /2,176 | 1,008 | 1,008 | 0 | 0 |
| Reading answers /888 | 238 | 248 | 14 | 4 |
| Reading rankings /888 | 333 | 342 | 11 | 2 |
| Familiar phrasing /80 | 26 | 25 | 1 | 2 |
| Familiar operations /24 | 13 | 5 | 0 | 8 |
| Familiar coding prompts /24 | 16 | 12 | 0 | 4 |

Each row measures changes against the original 3.5 successes.
Do not add rows. Some items overlap and the report also includes
alternate token boundaries and repeat checks. All three losses in
the 743-prompt set were earlier language tasks.

A follow-up syntax inspection of the eight lost operations found
three new modulo tests, three missing multiplications and two missing
conditional expressions. This describes changes in the submitted
programs. The grader kept the original execution results.

The frozen comparison measured the same mean loss, 6.52083944,
on 36,217 targets across 331 paragraphs. A separate [precision
check](../../evals/nano36_prose.json) failed exact repetition.
Remeasuring all three passes on Metal gave a different sum on
one paragraph from the original 3.6 run. The maximum difference
was 0.00006104 in a paragraph sum. When the same probe accumulated
token losses in float64 on the host, its two 3.6 averages were
6.520839483715328 and 6.520839483661610. The per-token digests
also differed. This test held weights fixed and measured inference.

The [CPU reference](../../evals/nano36_reference.json) used the same
331 inputs with model execution on the CPU and float64 accumulation.
All 36,217 token losses matched across 3.5 and the two 3.6 runs.
Mean loss was 6.520818753406287. Compare like devices. The CPU
reference gives a way to repeat this check on this machine. It
cannot establish exact Metal inference or a cross-device match.

## What reproduced

The [3.5 diagnostic](../../evals/nano35_stability.json) found six
different gradients for the same embedding with repeated indices.
The [replacement](embedding.py) makes the backward reduction a dense
matrix product. On the same first masked batch and initial parameters,
the [new diagnostic](../../evals/nano36_gradients.json) matched the
old forward values exactly. The loss and all 41 gradient tensors
had identical hashes over six evaluations.

The [training process](train.py) repeated 32 updates each at seeds
3601 and 3602 before the full run. Two independent processes then
trained the entire schedule at seed 3601. Both used all 58,739
prompts for eight passes. Each ran 7,344 updates over 28,080,040
unpadded positions. Batch size was 64 and peak learning rate 0.0015.

| Measurement | First fit | Independent repeat |
|---|---:|---:|
| Mean first-pass loss | 1.24102847 | 1.24102847 |
| Mean last-pass loss | 0.04005627 | 0.04005627 |
| Full training seconds | 165.14 | 179.83 |
| Peak MLX bytes | 1,411,072,324 | 1,411,080,044 |

The [fit](fit.json) and [reproduction record](reproduction.json)
match on weight bytes, vocabulary, order and every per-step loss.
The local machine was a 32 GB Apple M1 Max with macOS 27.0.1,
Python 3.11.17 and MLX 0.33.0. This establishes same-stack
reproducibility. It does not establish identical results on other
devices or the accuracy of a full fit at another seed.

The [checkpoint](candidate.json) has 80,115,380 total parameters,
including 829,994 trained in 3.6. New weights and vocabulary occupy
3,342,937 bytes alongside 355,817,351 shared bytes. MLX peak
allocations exclude other processes and host memory. Loading the
saved checkpoint twice reproduced greedy answers, stop decisions
and token counts on seven training prompts, with cache and causal
boundary checks. Those prompts are excluded from accuracy claims.

## Development results

| Reading check | Nano 3.5 | Nano 3.6 | Gains | Losses |
|---|---:|---:|---:|---:|
| Held-out article questions /128 | 47 | 50 | 3 | 0 |
| Direct facts /192 | 150 | 151 | 1 | 0 |
| Linked facts /192 | 78 | 84 | 6 | 0 |
| Structured answers /384 | 228 | 235 | 7 | 0 |
| Both answers in a structured pair /192 | 90 | 93 | 3 | 0 |
| Structured answers without passage /384 | 0 | 0 | 0 | 0 |
| Missing facts answered `unknown` /192 | 95 | 177 | 82 | 0 |

The [development comparison](../../evals/nano36_development.json)
reuses the prior questions, answer format and 32-token budget. The
structured stories share patterns with training. Gains on these
items should be interpreted separately from the independent stories.

### Held-out Python combinations

| Test | 3.5 | 3.6 |
|---|---:|---:|
| Exclude multiples of six, specification /24 | 0 | 18 |
| Exclude multiples of six, email /24 | 0 | 15 |
| Same function under both wordings /24 | 0 | 15 |
| New combinations, specification /24 | 0 | 11 |
| New combinations, email /24 | 0 | 21 |
| New combinations under both wordings /24 | 0 | 10 |

The [isolated grader](../../evals/nano36_code_dev.json) tested
unaltered first answers. All 96 candidate answers ran. Of the 48
older predicate prompts, 33 passed. The [syntax inspection](../../evals/nano36_predicate.json)
found the opposite condition in 14 answers, down from 41. Another
answer used a different expression. On 48 descriptions of the new
combinations, 32 passed. Prompt phrasing still changes performance
substantially. The two descriptions of a function share tests.

## Independent CLI check

A reviewer chose four prompts and their expected answers before
running the CLI. On macOS 27.0.1 arm64 with Python 3.11.17 the
reviewer checked the weight identifier and received two correct
answers. The model found the supported fact and returned `unknown`
when the fact was absent. It named a location instead of a key
colour. Asked to add three to each number, it tripled multiples
of three and discarded the rest. The reviewer inspected that code
without executing it. These examples are separate from the benchmark.

The failed example also exposes a limit of the [program
grammar](coding.py). A plain shift of every element requires a scale
of one. The affine operations start at two. The filter operations
always select by a divisor and cannot express an arbitrary shift
of every element.

## Next experiment

Keep the reproducible optimizer and the CPU comparison. Collect
independent development pairs where a plausible answer changes
with one fact. Teach the reader to link the evidence and choose
between its own answer, the parent answer and a missing fact. Track
which earlier successes each change would displace. Keep the
current evaluation panels out of that training and reserve new
stories for the next comparison.

For Python, teach the model to distinguish transforming every
element, filtering first and conditionally transforming elements.
Include the identity scale, test the renderer against operations
it cannot express and let the model defer requests outside its
supported grammar. Require the same function to pass in both
wordings while preserving each earlier success.
