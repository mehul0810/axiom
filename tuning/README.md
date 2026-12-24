# Train and evaluate a local LoRA adapter

Axiom can train a separate, small set of weights for reasoning, JavaScript or
Blender on Apple Silicon. These experiments use the pinned 4-bit models and
the same offline MLX installation as chat. Only the benchmark loads an
adapter, and only when you select one. Chat, code, agent, daemon and saved
model choices stay unchanged.

## Reproduce the pilot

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
