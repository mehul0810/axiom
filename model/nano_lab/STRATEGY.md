# Where Nano should invest after 2.5

**Keep the installed model unchanged. Run a controlled data experiment before
another version or architecture change.** The priority is a generator that
can read unfamiliar instructions, use evidence and produce executable code.
The reader deserves a separate test as a product feature. Giving the reader
credit for the generator's work, or vice versa, has made progress hard to see.

## What the last comparison measures

The [original results](../nano25/RESULTS.md) and [decision](../../evals/nano25_decision.json)
use the same 143 selected public tasks for both integrated previews and
raw Qwen3.5-4B 4-bit. Recounting saved first answers and code verdicts
reproduced the scores. These are local samples with native prompts,
greedy decoding, 2,048 tokens of context, a 384-token output cap and
Qwen thinking disabled. They cannot estimate full benchmark scores.

| Matched sample | Nano 2.4 | Nano 2.5 | Raw Qwen |
|---|---:|---:|---:|
| Compact RepoQA | 22/25 | 22/25 | 25/25 |
| IFEval | 0/26 | 0/26 | 22/26 |
| BFCL | 12/20 | 12/20 | 13/20 |
| GSM8K | 1/26 | 1/26 | 3/26 |
| HumanEval+ | 6/18 | 6/18 | 13/18 |
| MBPP+ | 7/18 | 7/18 | 15/18 |
| Polyglot | 0/10 | 0/10 | 0/10 |
| **Public total** | **48/143** | **48/143** | **91/143** |
| Independently authored reading | 6/40 | 8/40 | 39/40 |
| Both answers in a reading pair | 0/20 | 0/20 | 19/20 |
| Independent instructions and Python | 0/40 | 0/40 | 32/40 |

The last three rows were new at the time of the test. They are now regression
material. At least 72 public passes would clear 50% on this sample, a net gain
of 24. Matching Qwen on IFEval alone adds only 22. Qwen also struggled on
this math sample, so beating it in a category alone would be a weak goal.

### Four reasons to change course

1. **We have been measuring different systems.** The two standalone
   generators each passed **1/143**. The retained generator passed **0/143**.
   The [integrated 2.5 path](../nano25/runtime.py) loads the preservation
   policy and an extractive reader. Only the raw path loads the new generator.
   All 40 broad responses were inherited. Another generator update cannot
   change those answers unless the serving path changes too.
2. **General language training has been thin.** The [1.1 manifest](../nano11/experiment.json)
   records 20,000,358 educational targets out of 100,001,849. Of the planned
   20M, [15M came in the first 25M](../nano11/prepare.py). Educational loss
   rose from 4.342 to 5.053 while aggregate development loss fell from
   3.677 to 0.807. [Schema loss reached 0.001](../nano11/RESULTS.md) alongside
   zero fresh JSON and tool successes. The [2.1 revision](../nano21/README.md)
   added only 597,098 prose targets, and its [prose loss](../nano21/RESULTS.md)
   was worse than its control. These are counts of prediction positions,
   not unique facts, and different forms of supervision have different value.
3. **Row count hides what gets learned.** The [budget audit](budget.py)
   verifies the actual training inputs and reproduces both schedules. Each
   2.5 fit reused 2,876 exact prompt and answer pairs from 2.4. Rehearsal
   accounted for 77.1% of supervised positions. The 4,032 reading rows
   contain only 136 distinct output strings. Across both epochs, 23,930
   reading tokens excluding end markers were supervised, just 2.29% of
   all unpadded positions. This measures exposure. The replay penalty and
   loss weighting also affect gradients.
4. **The reader sometimes knows what the system discards.** The [coverage
   audit](../../evals/nano25_coverage.json) found 20 correct proposals and
   six complete pairs on the original 40 reading questions. The integrated
   preview accepted only two proposals. Guards blocked 17 potential gains and two
   changes that would have lost a correct answer. Removing all guards would
   violate retention. The integrated candidate itself gained nine and lost
   eleven of 5,869 earlier decisions relative to the preservation policy.
   On 2,176 earlier raw checks the full update lost 54 successes and the
   adapter lost 19. Neither is eligible.

| Training budget per fit, two epochs | 2.4 | 2.5 |
|---|---:|---:|
| Rows per epoch | 18,824 | 6,908 |
| Positions before padding | 2,510,776 | 1,046,834 |
| Positions after length bucketing and padding | 3,108,864 | 1,281,024 |
| Supervised targets including end markers | 257,936 | 139,418 |
| Of which rehearsal | 143,180 | 107,424 |
| Of which new reading | 114,756 | 31,994 |
| New reading excluding end markers | 84,788 | 23,930 |

## A training-only test of the shortcut hypothesis

The [diagnostic](../../evals/nano25_shortcuts.py) regenerates the reviewed
2.5 lessons and checks source and fit identities. A word-position lookup
memorizes the most common start and length for each literal question.
It scored 689/960 when only draws changed. With the last two templates
of every genre held out it scored 0/1,008 because **no question matched**.
This establishes an exploitable shortcut. It says nothing by itself about
which features the reader learned.

To test that alternative directly, we refitted only the small CPU reader.
We tested the same 960 prompts in each comparison and kept the original
passage, swapped passage and paired questions together. For the template
condition each prediction came from the fold that omitted its two
templates per genre. No language weights or benchmark answers entered
these fits.

| Training split | Training rows per fit | Answerable exact | Both questions correct | Missing facts declined |
|---|---:|---:|---:|---:|
| New draws, familiar templates | 3,072 | 842/948 | 363/468 | 7/12 |
| Familiar templates, equal row count | 3,024 | 840/948 | 361/468 | 7/12 |
| Entire templates held out, four folds | 3,024 | 728/948 | 272/468 | 6/12 |

With equal row counts, changing template exposure cost **11.8 percentage
points on single answers and 19.0 on complete pairs**. The reader still
transfers within this synthetic domain. The fits have different content
and shared template structure, so these are descriptive differences.
All 84 missing facts fell in one fold, with no missing examples left in
that fold's training set. We cannot infer real-world abstention reliability.
No test above estimates the raw 65M generator's ability on new users' text.

## What the research changes

* [DataComp-LM](https://arxiv.org/abs/2406.11794) compared data choices
  under standardized training conditions at larger scales. [Deduplicating
  Training Data](https://arxiv.org/abs/2107.06499) found benefits from
  removing repeated text. Keep a fixed training recipe and split by source
  and semantic family before expanding variants. Exact string checks alone
  miss the regularities seen here.
* [TinyStories](https://arxiv.org/abs/2305.07759) shows what small models
  can learn in a constrained domain. The [SmolLM2 135M model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)
  reports two trillion training tokens from varied sources. Training scale,
  tokenizer and evaluation differ. The [compute scaling study](https://arxiv.org/abs/2203.15556)
  started at 70M parameters and five billion tokens. None of these results
  predicts that a 65M, two-billion-token Nano will surpass a 4B model.
* [Data-constrained scaling](https://arxiv.org/abs/2305.16264) found
  diminishing benefit from many repetitions. [Continual pretraining
  experiments](https://arxiv.org/abs/2403.08763) support testing replay
  with a controlled learning-rate restart and decay. Their aggregate results
  provide no guarantee against losing individual Nano skills.
* [SQuAD 2.0](https://aclanthology.org/P18-2124/) motivates plausible,
  unsupported questions. [Selective QA under domain shift](https://arxiv.org/abs/2006.09462)
  cautions against using model confidence alone for abstention. Test missing
  facts in every genre and measure how many accepted overrides are harmful.
* [GSM-Symbolic](https://arxiv.org/abs/2410.05229) and [GSM1k](https://arxiv.org/abs/2405.00332)
  motivate controlled changes of values, irrelevant details and independent
  authorship. Apply that idea to instructions, reading and executable code.
  Keep benchmark data and variants of specific benchmark questions out of training.

## Decision sequence for the next experiment

These are proposed budgets and stop criteria. No new model has been selected.

### 1. Freeze a genuinely independent test first

Reserve 100 pairs of one-fact changes, 25 per combination of familiar or
unfamiliar phrasing and familiar or unfamiliar values. Keep documents,
authors, task generators, entities and near-duplicate clusters together.
Separate missing facts, ambiguous requests and unsupported transformations.
Reserve another 50 instruction pairs and 50 Python pairs, with hidden tests
for boundary cases. Use a separate development set with the same design.
Withhold final prompts, grading and task-generation code from the trainer.
Validate graders against accepted alternatives, empty replies and wrong
answers before collecting any model outputs.

Track raw Nano, integrated Nano, previous Nano and raw Qwen on the same
questions with equal output limits. Freeze first answers before grading.
Report complete pairs, gains, losses, coverage and uncertainty by family.
Do not pool development, regression and first-use results. Use a paired
test and resample whole families for intervals. Gather more independent
families if the interval still spans zero. Never tune on that packet again.

### 2. Separate language learning from routing

Run the cheapest discriminating test first. From the same retained generator
compare the 2.5 template curriculum with varied independently authored
documents and questions. Hold the rehearsal rows, optimizer, seed, updates,
supervised token budget, length buckets and end markers fixed. Keep raw
generation isolated. Reproduce the control first. Log padded positions,
wall time and peak memory. The previous full fit's timed loop was 186.6 s
on one M1 Max. That is a reference for this short control only.

Use a development screen before opening the new test. Require improvement
on unfamiliar wording and complete pairs across two seeds. If the gain
exists only on familiar forms, stop expanding the task generator. Compare
a broader language mixture next. Preserve a record of failed arms and stop
any replacement on even one lost prior success.

In a separate experiment freeze both generator and reader. Let a selector
choose the prior answer, an evidenced source span, or abstention. Calibrate
on development requests with missing dates, swapped owners, highly similar
distractors and unsupported actions. For each threshold report proposals,
accepted changes, right-to-wrong changes, unanswered requests and cost of
both generations. Reject always-defer solutions by requiring more correct
pairs. Keep direct extraction opt-in.

### 3. Test a better base before scaling it

If the raw generator remains weak, use the existing 65M architecture and
tokenizer for a 10M-prediction-target pilot per arm. Compare continued
training on the current screened mix with the proposed mix below, fixing
initial weights, learning-rate schedule, active targets, context distribution
and validation cadence. Measure at 1M, 5M and 10M. A later random-initialization
control can isolate whether earlier specialization limits useful adaptation.

| Proposed pilot mix | Targets | Admission check |
|---|---:|---|
| Edited explanations, narratives and technical prose | 5M | Named source, intact paragraphs, meaningful context and reviewed language |
| Small programs with documentation and tests | 2M | Clear reuse rights, successful execution in isolation, negative and edge tests |
| Grounded reading and instructions | 1.5M | Independent authors, answer evidence, paraphrases, conflicting distractors, missing facts |
| Worked arithmetic and compositional transformations | 0.5M | Independently verified steps, counterexamples and varied representations |
| Earlier skills | 1M | Stratified, provenance-tracked examples with no reserved prompts or labels |

[The Common Pile](https://arxiv.org/abs/2506.05209) is a candidate source
catalog for educational and technical text. Review individual source terms,
attribution, provenance and quality before admission. Start with small,
traceable subsets. Stream, filter, deduplicate and sample for human review
before retaining shards. Quarantine any source with unresolved rights,
ambiguous answers, failed code tests, personal data or benchmark overlap.
Count both unique and repeated targets. Use original or independently verified
examples only. Qwen remains a comparison model. Exclude its outputs, weights
and judgments from acquisition, grading, training and selection.

Advance to 100M only after a reproducible reduction in held-out prose and
code loss together with better raw first-answer and pair results across
independent families. Stop or change the mixture when loss improves without
transfer. Require a second fresh confirmation before committing to the
two-billion-token plan. Estimate time from a measured run at each context
length, including preprocessing and evaluation. Keep the current default
until **zero earlier successes are lost**, broad tasks and every public
category hold, and the unfamiliar-task gains replicate. If both controlled
mixtures fail, evaluate a larger independently initialized model against
the 65M control under equal wall time before funding a longer run.

For verified self-improvement, retain only training failures with an
independent checker, a reproducible correction and a new counterexample.
Record ancestry and cap repeats per family. Never feed back public scores,
hidden examples, unchecked model-generated answers or a model's own verdict.
See the [local workflow](STORAGE.md) for shared inputs, checkpoints and recovery.
