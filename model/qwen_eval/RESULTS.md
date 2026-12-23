# Qwen text model comparison

Three pinned public 4-bit MLX models were tested locally on an Apple M1 Max
with 32 GB unified memory and macOS 27.0.1. The models were used as downloaded
without fine-tuning. Each ran in its own process on the GPU using MLX 0.33.0
and MLX-LM 0.32.2. Inference was offline, greedy, with thinking disabled.
The text-only MLX-LM path did not evaluate image input or the Neural Engine.

## Task results

The evaluation contains 24 independently authored, multi-turn prompts. The
packet and scoring rubric were frozen before inference. A pre-run rubric
clarification explicitly allowed using the scores for the requested model
comparison; no questions or scoring criteria changed. Each response was
limited to 384 generated tokens within a 2,048-token total context budget.

Two reviewers independently graded anonymized answers as text against the
same rubric. They agreed on all 72 case outcomes. No generated code was
executed. [Case-level results](results.json) include the reviewer rationale.

| Task | Qwen3.5 4B | Qwen3 4B | Qwen3.5 2B |
| --- | ---: | ---: | ---: |
| Conversation | 6/8 | 3/8 | 3/8 |
| WordPress/PHP | 2/4 | 3/4 | 0/4 |
| JavaScript/TypeScript | 3/3 | 2/3 | 1/3 |
| Swift | 1/3 | 2/3 | 0/3 |
| Python | 3/3 | 3/3 | 0/3 |
| Blender | 1/3 | 2/3 | 1/3 |
| Technical total | 10/16 | 12/16 | 2/16 |
| Total | 16/24 | 15/24 | 5/24 |
| Paired controls | 2/2 | 1/2 | 0/2 |

Technical questions include explanations and workflow decisions, so these
scores are not code execution pass rates. Qwen3.5 4B, Qwen3 4B and Qwen3.5
2B reached the output cap on two, three and one cases respectively. The
rubric counts a capped answer as failed only if its requested result is
incomplete or unusable. Each technical domain contains only three or four cases. The
results do not establish statistical superiority or broad capability.

All models failed to distinguish a missing PHP array key from an explicit
null and failed to provide a usable way to separate shared Blender mesh data.
Both 4B models guessed which folder to archive when the request was ambiguous;
the 2B model asked for clarification. Some responses included invented or
unsafe assumptions, which matter for Axiom's tool-execution design.

## Speed and memory

A separate run used three synthetic prompts, one warmup per prompt, then three
timed repetitions per prompt in a rotating order. All timed responses reached
the same 128-token limit. The table gives the median of nine requests. Time to
first visible text includes chat-template processing. Decode rate excludes the
first token. Tokenizers and prompt token counts differ between model families.

| Measurement | Qwen3.5 4B | Qwen3 4B | Qwen3.5 2B |
| --- | ---: | ---: | ---: |
| First visible text, median | 120 ms | 116 ms | 54 ms |
| Decode rate, median | 99.2 tokens/s | 110.2 tokens/s | 187.3 tokens/s |
| Peak MLX allocation, 24-task run | 2.75 GB | 2.66 GB | 1.32 GB |
| Peak process RSS, 24-task run | 3.03 GB | 2.64 GB | 1.71 GB |
| Model load, 24-task run | 1.51 s | 0.63 s | 1.16 s |

The model files were read for checksum verification before load, so load
times are not cold-disk measurements. MLX allocation and RSS are different,
overlapping measures and must not be added. Values use decimal GB. The
repeated timing runs had slightly different peaks. Before and after the 24-task
runs, system snapshots reported 76–77% memory free and 411.88 MiB of swap in use. No matched Xcode or Blender workload was run.
These measurements do not establish responsiveness or fit on a 16 GB Mac.

## Decision

Qwen3.5 4B is the first backend candidate for Axiom because it achieved the
best overall and conversation scores on this small task set while retaining
a compact footprint. Qwen3 4B is a close alternative for coding-oriented
workloads: it was slightly faster and scored 12/16 on the technical subset,
compared with 10/16 for Qwen3.5 4B. Neither small difference establishes
general superiority. Qwen3.5 2B was fastest and smallest but scored 5/24, so
its lower resource use came with a substantial quality drop on these tasks.

These are pretrained open-weight models, distinct from Axiom's earlier
from-scratch pilots. Model and dependency files remain under ignored local
storage. [results.json](results.json) records pinned revisions, weight checksums,
raw-report checksums, scores and measurements. The local reports contain the
full responses and timing samples. The frozen questions are now exposed and
should be treated as regression tests.

## Reproduce

Use the pinned local Python environment containing MLX-LM 0.32.2 and MLX
0.33.0, and the verified local snapshots. The exact pinned revisions are in
results.json. From the repository root, use a new output path:

```sh
local/qwen-env/bin/python -B model/qwen_eval/run.py \
  --model local/qwen-models/qwen35-4b \
  --revision 0e7ffd5c629ef7719d4cbc04069232580bfa9d9c \
  --output local/qwen-results/new-qwen35-4b.json --max-tokens 384

local/qwen-env/bin/python -B model/qwen_eval/speed.py \
  --model qwen35-4b --output local/new-speed-qwen35-4b.json
```

The runners enforce offline mode. Use corresponding local model folders and
revision hashes for the other models. Results require manual grading against
the frozen rubric.
