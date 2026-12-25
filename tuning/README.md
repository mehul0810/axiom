# Train and evaluate a local LoRA adapter

Axiom can train a separate, small set of weights for reasoning, JavaScript or
Blender on Apple Silicon. These experiments use the pinned 4-bit models and
the same offline MLX installation as chat. Benchmarks can load a selected
adapter. [Optional Reason chat](../README.md#optional-reason-chat) also
accepts a completed roles-v1 run. Training leaves chat defaults, code,
agent and daemon behavior unchanged.

## Operation classification

Axiom 2.9.7 adds `roles-v1` for the pinned Qwen3.5 4B model. The adapter
selects operations while a [local parser](roles.py) binds those operations
to the original labels and numbers. For example, given “B follows A.
B precedes C. D follows C.” the target is `order after before after`.
The solver constructs the three edges AB, BC and CD and returns `ABCD`
only if there is a unique valid order.

This is a bounded benchmark with four types of input. Time shifts start
with a 24-hour time and have one or two minute offsets. Parallel jobs
list setup, two or three durations and cleanup in that order. Ranking uses
four to six single uppercase labels each followed by a distinct score.
Precedence questions supply one pair of labels per clue in a chain of
four to six items. The model must emit one direction per pair in reading
order. An invalid plan counts as a miss. A valid plan can still express
the wrong direction.

Follow the [local setup](#axiom-reason) and choose a fresh run name.
Skip preparation for an existing snapshot. The default dataset is still
`reason-v1`. The pilot used the following commands.

```sh
./axiom train prepare --profile roles-v1
./axiom train validate --dataset roles-v1
./axiom train start --dataset roles-v1 --model axiom-reason --run reason297-pilot --steps 256
./axiom train evaluate --run reason297-pilot
./axiom train compare --run reason297-pilot
```

The [corpus](roles_corpus.py) has 2,048 examples across 32 training
templates and 64 validation examples from eight other templates. The
[200 independent questions](transfer297.py) use new wording in the same
four domains. The paired evaluation uses equal tokenized prompts for the
base and adapter. The separate cross-version checks below use each
adapter's own instructions and solver on the same visible questions.
Run the [2.9.6 pilot](#plan-extraction) first if its adapter is missing,
substituting its run name below. Each benchmark needs a fresh output path.

```sh
./axiom bench --transfer297 --assist --adapters reason296-pilot --profile plans-v1 --output local/previous297.json
./axiom bench --transfer296 --assist --adapters reason297-pilot --profile roles-v1 --output local/regression297.json
./axiom bench --transfer297 --assist --domain-bases --output local/direct297.json
```

A benchmark exits 1 if any answer is wrong. Check for skipped cases and
errors before interpreting totals. Reports include generated text and
belong outside the managed dataset, training run and adapter directories.

### Independent confirmation and recovery

The first trial exposed missing directions in many ordering plans. We
then added [optional recovery](recovery.py) and froze a [second set of
200 questions](confirm297.py) for confirmation. It excludes earlier
prompts and checks for shared templates with the first set after masking
numbers and individual letters. Its answers were checked independently
from the visible questions.

```sh
./axiom train compare --run reason297-pilot --recover
./axiom train evaluate --run reason297-pilot --confirmation
./axiom train compare --run reason297-pilot --confirmation --recover
./axiom train evaluate --run reason297-pilot --audit
./axiom train compare --run reason297-pilot --audit --recover
```

The run stores the three reports in `comparison.json`, `confirmation.json`
and `audit.json`. Recovery is an offline replay with no further model
calls or changes to the reports. The ordinary scores remain at the top
level. The `recovery` section shows both arms after applying the same
rules to rejected plans with a normal stop. Only explicit ordering and
ranking cues qualify. An accepted answer stays unchanged even when wrong.
Truncated replies cannot recover. The parser uses the question alone
and shares the same bounds and unique-order check as the first attempt.
This limited grammar assumes the input conventions above. It is unsuitable
for arbitrary chat instructions.

### 2.9.7 pilot results

Training used 256 updates on 512 examples. Validation loss for the new
operation targets fell from 2.9124 to 0.2155. The 2.9.6 pilot used 128
updates on 256 examples. Both use the pinned 4-bit base and rank 8 LoRA.
The comparison changes the training budget, data, instructions and solver
together. It cannot isolate a change in model ability.

On the first 200 questions the 2.9.7 adapter gained 30 answers and lost
28 relative to 2.9.6 before recovery. The unadapted base produced no
accepted role plans. Standard direct assistance answered 38 of 200
correctly on this set. The first set became development data when it
informed recovery. Its replay score cannot establish generalization.

| First set | 2.9.6 | 2.9.7 | 2.9.7 with recovery |
| --- | ---: | ---: | ---: |
| Clock changes | 49 | 45 | 45 |
| Parallel work | 43 | 44 | 44 |
| Score ranking | 43 | 33 | 48 |
| Precedence | 0 | 15 | 49 |
| **Total** | **135/200** | **137/200** | **186/200** |

On the familiar 2.9.6 regression set, first attempts improved from 129
to 151 of 200 with 29 gains and seven losses. All seven losses were
ranking questions. Precedence improved from zero to 12 of 50. Keep
this result separate from the new packets.

On the second packet the adapter scored 132/200, or 143/200 with the
initial recovery code (SHA-256 prefix `81d10fefdd35`). That missed the
75% goal. The parser interpreted “without spaces or punctuation” as a
logical alternative and missed passive constructions like “is placed
before”. After correcting these rules, replay scored 186/200. This
second packet is also development data. The original adapter responses
are unchanged. Ten truncated responses remained failures.

The [final audit](audit297.py) uses another 200 independently written
questions with the corrected rules frozen before inference. It passed the
75% target on this packet before recovery. The unadapted base yielded
zero accepted role plans and 100/200 after recovery. The rules alone
could handle all the explicit ranking and ordering cues on this packet.

| Final audit | Adapter and solver | With optional recovery |
| --- | ---: | ---: |
| Clock changes | 44/50 | 44/50 |
| Parallel work | 50/50 | 50/50 |
| Score ranking | 44/50 | 45/50 |
| Precedence | 27/50 | 50/50 |
| **Total** | **165/200 (82.5%)** | **189/200 (94.5%)** |

The same adapter scored 137, 132 and 165 on the three packets before
recovery. It did not consistently meet the target. Keep this feature
opt-in. These synthetic tests only measure transfer within the four
supported question types. Reuse the packets for regression checks and
reserve new questions for future generalization claims.

## Plan extraction

Axiom 2.9.6 adds an opt-in training and evaluation profile for Qwen3.5 4B.
Use the [same local setup](#axiom-reason) as direct answer training.
The default dataset remains `reason-v1`. Specify `--dataset plans-v1`
when starting this experiment.

```sh
./axiom train prepare --profile plans-v1
./axiom train validate --dataset plans-v1
./axiom train start --model axiom-reason --dataset plans-v1 --run plan-trial --steps 128
./axiom train status --run plan-trial
./axiom train evaluate --run plan-trial
./axiom train compare --run plan-trial
```

Choose a fresh run name. If the snapshot exists, skip preparation and
validate it. To make another copy, pass `--profile plans-v1 --dataset NAME`
to prepare. Use that name for validate and start. Resume reads the saved
profile and checks the original dataset and prompt digest. The direct
answer benchmark refuses these adapters because it expects a final answer.

A question asking for the time 25 minutes after 23:50 has the training
target `clock 23:50 +25`. The [local solver](plans.py) returns `00:15`.
It also handles setup followed by parallel tasks and cleanup, ranking
distinct scores, and chains of precedence with one possible order.
The solver checks the supported grammar, numbers, labels and bounds.
It can still accept a mistaken interpretation, such as the wrong sign.
No generated code runs. Invalid or truncated plans count as wrong.

The [2,048 training and 64 validation examples](plan_corpus.py) teach the
plan syntax. Only training rows contribute gradients. The [200 evaluation
questions](transfer296.py) have final-answer keys and independently
written wording within the same four task types. They measure transfer
to new phrasing within these domains. Earlier packets and normalized
duplicates are excluded. The two arms receive identical tokenized prompts
and the same solver. Neither receives the family, solution key, calculator
hints or retries. Comparison replays saved plans and checks prompt hashes
and lengths per question. Keep the earlier direct answer scores separate
because both the questions and the inference method changed.

### 2.9.6 pilot results

The 128-update pilot used 256 of the 2,048 training examples with the
same pinned Qwen3.5 4B revision, MLX versions and rank 8 recipe as the
2.9.5 pilot. Validation loss for plan tokens fell from 1.0710 to 0.2842.
The trained system cleared the exploratory 60% target on this packet,
but failed every precedence question. Keep it experimental.

| Questions | Direct base | Base with solver | Adapter with solver |
| --- | ---: | ---: | ---: |
| Clock changes | 16/50 | 7/50 | 50/50 |
| Parallel jobs | 2/50 | 0/50 | 39/50 |
| Score ranking | 3/50 | 0/50 | 40/50 |
| Precedence | 5/50 | 0/50 | 0/50 |
| **Total** | **26/200** | **7/200** | **129/200** |

The paired plan experiment gained 122 answers and lost none. The solver
rejected 193 base replies and 69 adapter replies, including 49 of the
adapter's precedence attempts. The model sometimes copied operands from
the instructions or omitted relations. Most of the gain came from learning
to supply usable inputs to the solver. These results do not establish
a general improvement in the model's unaided reasoning.

As a separate control, the unchanged base answered the same questions
with ordinary Axiom assistance. Relative to this control, the complete
plan system gained 108 answers and lost five, all on precedence. The
control used a separate CLI suite selector added after the paired run.
The case digest, grading logic, model revision and token cap matched.
Reproduce it with the following command. The benchmark exits 1 if any
answer fails. Inspect the summary for errors or skipped questions.

```sh
./axiom bench --transfer296 --assist --domain-bases --output local/direct296.json
```

Use these questions for regression checks from now on. Evaluate further
training on a new independently written packet.

## Axiom Reason

Use the [chat environment](../SETUP.md) and the verified `qwen35-4b` snapshot.
The dataset commands work without model weights. If needed, download the
snapshot separately with `./axiom models download qwen35-4b` and check it
with `./axiom models verify qwen35-4b`. Training and evaluation share the
local GPU slot with other Axiom jobs. Run one at a time.

```sh
./axiom train prepare
./axiom train validate
./axiom train start --model axiom-reason --run example --steps 64 --pause-after 32
./axiom train status --run example
./axiom train resume --run example
./axiom train evaluate --run example
./axiom train compare --run example
```

Preparation creates `local/training/datasets/reason-v1/`. Use a new
`--dataset NAME` on prepare, validate and start to keep a separate copy.
Names use 1 to 80 lowercase letters, digits, underscores or hyphens and
start with a letter or digit. A new name reproduces the same questions.
Validation regenerates the original rows, checks their order and answers,
and compares counts, families and SHA-256 digests. It rejects duplicate
prompts, matches to the existing workflow suites and old reasoning corpus,
and repeated families or normalized templates across splits. These checks
cannot rule out semantic similarity or prior exposure during pretraining.

| Split | Examples | Use |
| --- | ---: | --- |
| [Train](reason_corpus.py) | 2,048 | Eight families covering scheduling, dependencies and ordering |
| Validation | 64 | Weighted totals and circular seating, before and after training |
| [Holdout](reason_holdout.py) | 200 | Five separately authored families with 40 questions each |

The tests independently solve the rendered questions. No chat history,
project files or external datasets are collected. Only train examples
contribute gradients. The fixed recipe below uses two examples per update.
Choose 1 to 1,024 updates. The example above uses 128 training examples.
Omit `--pause-after` for an uninterrupted run. The pause number is absolute.

Each run reserves its name under `local/training/runs/`. Axiom saves the
adapter and Adam state every 16 updates and at each requested stop.
After interruption, use `status` and `resume`. Work since the last saved
update may repeat. Before the first checkpoint, resume starts at zero.
Resume verifies the dataset, base revision, settings and library versions,
then checks the saved tensors and token digest when present. If they
differ, restore the original inputs or choose a fresh run. Only a completed
run produces an adapter under `local/adapters/RUN/reasoning/`.

Evaluation runs both arms with the same questions and assistance rules, thinking off,
a 384-token budget and no retries. Exact answers ignore surrounding
whitespace. A complete evaluation creates `comparison.json` in the run
directory. Use `compare` to regrade it offline and see gains, regressions
and per-family results. Keep these local files private. The report
contains generated responses. Repeating these questions measures regression
once the results have informed training decisions. Reserve fresh questions
for future generalization claims.

### 2.9.5 pilot results

The 64-update pilot scored **18/200 (9%)** against **22/200 (11%)** for
the unchanged base. It fixed 10 answers and lost 14. Neither arm reached
the exploratory target of 120 correct. Keep the base as the default.

| Held-out family | Base / 40 | Adapter / 40 | Gained | Lost |
| --- | ---: | ---: | ---: | ---: |
| Clock deadlines | 1 | 3 | 3 | 1 |
| Filtered sorting | 8 | 6 | 2 | 4 |
| Release times and dependencies | 2 | 0 | 0 | 2 |
| Queue reinsertion | 5 | 6 | 2 | 1 |
| Mandatory breaks | 6 | 3 | 3 | 6 |

The local run used Qwen3.5 4B 4-bit revision
`0e7ffd5c629ef7719d4cbc04069232580bfa9d9c`, MLX 0.33.0 and MLX-LM
0.32.2 with 262,144 trainable parameters. Validation loss rose from
1.3082 to 1.3564. All 400 replies finished without truncation. Just
8 base replies and 3 adapter replies fell outside the expected basic
format (HH:MM, one uppercase letter or unsigned digits). This diagnostic
does not change exact-match scores.

The test measures assisted behavior. Generated calculation hints can
differ between arms. One short run on synthetic questions cannot establish
how a full epoch or other tasks would perform. The earlier 60-case
benchmark covers different tasks and is scored separately.

## Reproduce the original tune pilot

Start with [setup](../SETUP.md) and both verified text snapshots. Training
uses the local GPU and Axiom's shared model slot. Close other model jobs
before starting. Downloads require network access. Training and evaluation
run offline.

```sh
./axiom models download qwen35-4b
./axiom models download qwen3-4b
./axiom models verify qwen35-4b
./axiom models verify qwen3-4b
./axiom tune reasoning --run trial1
./axiom tune javascript --run trial1
./axiom tune blender --run trial1
```

Choose a fresh run name. Each command creates one directory under
`local/adapters/trial1/`. Each domain can be trained separately. For a quick
installation check use `./axiom tune reasoning --run smoke --steps 1`.
Keep smoke checks separate from full runs. If a run stops partway through,
use a new name. Existing directories are never overwritten.

A finished directory contains the LoRA tensors in `adapters.safetensors`,
the MLX-LM recipe in `adapter_config.json` and the run record in
`training.json`. The record identifies the base revision, validation losses,
encoded training and validation data digest, tensor checksum and peak MLX
allocation. Reuse only trusted local runs. The checksum detects changes
against the local record. It cannot establish who created it. Git ignores
the entire local directory.

## What the pilot trains

| Domain | Pinned 4-bit base | Train / validation | Last blocks | Epochs | Updates |
| --- | --- | ---: | ---: | ---: | ---: |
| Reasoning | Qwen3.5 4B | 160 / 16 | 1 | 1 | 80 |
| JavaScript | Qwen3 4B Instruct 2507 | 64 / 8 | 6 | 2 | 64 |
| Blender | Qwen3 4B Instruct 2507 | 64 / 8 | 6 | 2 | 64 |

[Reasoning examples](reason_data.py) teach short final answers. Validation
holds out instances of familiar task types. [Coding examples](code_data.py)
teach fenced functions, with separately written validation exercises.
Format and scaffolding repeat across these tasks. Validation loss measures
prediction of the target tokens, including this shared formatting. Use
the [independent evaluation](../evals/README.md#compare-the-lora-adapters)
to measure task completion.

[Training](train.py) uses the assisted prompt with thinking disabled. The
loss starts at the first answer token and includes the single stop token.
Prompts and padding contribute no loss. Sequences longer than 512 tokens are
rejected. Every update uses two examples. Adam uses a fixed learning rate
of 0.00005 with NumPy and MLX seeds set to 1729. The final step is always
saved. Validation and benchmark scores do not select checkpoints.

The [recipe](adapters.py) freezes all base weights and applies rank 8 LoRA
to the query, value and output attention projections and the MLP down
projection. MLX-LM uses scale 10 and zero dropout. On the hybrid reasoning
model only the last full attention block has trainable parameters. Frozen
recurrent blocks use the inference kernel. Reproduce with the
[pinned dependencies](../model/qwen_eval/requirements-chat.txt). Different
hardware and library versions may affect results.
