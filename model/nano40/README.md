# Axiom 4.0 matched pilot

**Neither candidate qualifies.** Both lost earlier correct answers.
Keep the existing installation and pause scaling.

## Matched continuation

The [plan](PLAN.md) compares feed-forward width with everything else
fixed. Both arms begin with the local [3.9 research model](../nano39/README.md).
The larger arm appends 3,264 features to each SwiGLU half with
zero outgoing weights. Both starting development answer digests matched.
This tests widening at a fixed training budget, not training from scratch.

Each arm used the same 54,989 presentations of 49,688 distinct screened
records from the [3.8 curriculum](../nano38/README.md), in identical order,
with 360,604 answer targets among 5,000,382 total next-token targets.
These are reused examples. No comparison model supplied training data.
The 864,686 encoder parameters were fixed and excluded from language counts.
Context stayed at 2,048 tokens. No context or serving upgrade was tested.

| Measurement | [75M](75.json) | [150M](150.json) |
|---|---:|---:|
| Language parameters | 74,986,116 | 150,188,676 |
| Updates | 2,755 | 2,755 |
| Training seconds | 980.77 | 1,361.05 |
| Peak MLX allocation, bytes | 3,914,251,278 | 5,733,432,530 |
| Development prose loss, starting at 5.443301 | 5.367247 | 5.366305 |

Timing excludes data preparation, model loading, scoring and saving.
These were single runs on the same Apple M1 Max. Allocation measures
MLX only. The experiment cannot establish a reliable scaling trend.

## Existing evaluation panels

| Correct | 3.9 | [75M](../../evals/nano40_75.json) | [150M](../../evals/nano40_150.json) | Pythia 70M | SmolLM2 135M | Raw Qwen3.5 4B |
|---|---:|---:|---:|---:|---:|---:|
| Seven public subsets /143 | 1 | 1 | 1 | 0 | 4 | 91 |
| Reading /80 | 14 | 16 | 16 | 0 | 0 | 50 |
| Reasoning within reading /60 | 7 | 8 | 8 | 0 | 0 | 30 |
| Fixed Python requests /48 | 32 | 35 | 35 | 0 | 0 | 42 |
| Both descriptions /24 | 8 | 11 | 11 | 0 | 0 | 18 |

The [replay](../../evals/nano40.py) regenerated both pilots and rescored
saved 3.9 responses on matching prompts. Peer results use the archived
[controls](../nano38/RESULTS.md). All three Axiom models passed the same
IFEval item. Neither pilot lost a success on these repeated panels.
The coding gains came from email descriptions of integer-list functions.
A local comparison confirmed identical code answers. No new independent
panel was used, so these gains do not establish generalization.

## Retention

The [75M](../../evals/nano40_retention_75.json) and
[150M](../../evals/nano40_retention_150.json) audits check all answer
tokens including EOS with the preceding correct tokens supplied.
Each base lost four article, four language and arithmetic, and eleven
guard answers. With the encoder each lost one article, four language
and arithmetic, and eleven guard answers. The paths overlap.
Neither checkpoint was installed. Next, test improved training-only
rehearsal and new source diversity at 75M before increasing width.

From the project environment run `PYTHONPATH=src python -B -m evals.nano40_report`
for offline aggregate verification. Private checkpoints and responses stay
local. For isolated reproduction with the verified local inputs, run
`model.nano40.train`, `evals.nano40` and `evals.nano40_retention` as Python
modules in that order for each of 75 and 150 in a fresh workspace without
existing pilot outputs. Evaluation executes submissions in the existing
sandbox. Preserve the original artifacts.
