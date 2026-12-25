# Train and evaluate a local LoRA adapter

Axiom can train a separate, small set of weights for reasoning, JavaScript or
Blender on Apple Silicon. These experiments use the pinned 4-bit models and
the same offline MLX installation as chat. Only the benchmark loads an
adapter, and only when you select one. Chat, code, agent, daemon and saved
model choices stay unchanged.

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
