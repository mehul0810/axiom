# Public benchmark pilot

This is a first local comparison of raw decoders. All three models receive
the same 21 user messages in the same order. Each runs in its own process,
with no conversation history, retrieval, tools, Axiom routing, adapters,
repair or retries. The two Axiom models use only their own tokenizer,
architecture and weights. Qwen runs separately as an external reference.

## Run the comparison

From the checkout, use the existing Python 3.11 MLX environment on Apple
Silicon. The launcher calls it `local/qwen-env`. It supplies Python packages,
independently of the model selected by the worker.

```sh
./axiom bench --public --prepare
./axiom bench --public --check
./axiom bench --public --output local/public/comparison.json
```

To check ten cases per suite (70 total) using the same datasets, run
`./axiom bench --public --expanded --check`. Use `--expanded --output`
with a new path to score the larger packet.

Preparation downloads missing data into ignored `local/public/`. It checks
SHA-256 pins before saving. Check and inference read only cached datasets.
Check verifies the packet, not the availability of weights or Metal.
Choose a fresh report filename. The run reports completion only after every
requested arm has a result. A low model score is a measurement, not a runner error.
The report contains untrusted model replies. Keep it private.

The Axiom training artifacts are local and do not ship with a clone.
The worker requires the original training outputs and refuses replacements.

| Role | Runtime under local/pilot-variants | Weights under local | Parameters |
|---|---|---|---:|
| Raw Axiom baseline | 65m | pilot65/foundation/model.safetensors | 65,389,057 |
| Raw Axiom candidate | 156m | pilot156/foundation/model.safetensors | 156,526,849 |
| External reference | MLX-LM | pinned qwen35-4b snapshot | 4B class |

The directory name `foundation` is historical. The pins match the final
supervised pilot evaluations. Both Axiom pilots started from random weights.
For the original training protocol, see
`git show archive/scratch-experiments:model/pilot_evaluation/RESULTS.md`.
The external reference uses the [pinned comparison model](../model/qwen_eval/RESULTS.md).
There is no substitution if a pilot or reference is unavailable.

## Local results for the original 21 cases

| Adapted suite | Raw Axiom 65M | Raw Axiom 156M | Raw Qwen3.5 4B |
|---|---:|---:|---:|
| HumanEval+ | 0/3 | 0/3 | 2/3 |
| MBPP+ | 0/3 | 0/3 | 3/3 |
| Aider Polyglot | 0/3 | 0/3 | 0/3 |
| RepoQA | 0/3 | 0/3 | 3/3 |
| IFEval | 0/3 | 0/3 | 3/3 |
| BFCL | 0/3 | 0/3 | 1/3 |
| GSM8K | 0/3 | 0/3 | 0/3 |
| **First attempt** | **0/21** | **0/21** | **12/21** |

Apple M1 Max, 32 GB, MLX 0.33.0, MLX-LM 0.32.2, GPU, eco.
The two Axiom decoders use FP16 arithmetic and native user/assistant
separators. The external 4-bit snapshot at revision `0e7ffd5c629e` uses
its own chat template with thinking off. Greedy decoding uses a 2,048-token
context and at most 384 generated tokens per question. Tokenizers differ.
The longest input was 702 Axiom tokens and 403 Qwen tokens. No input was
truncated. Cap hits were 2, 0 and 3 respectively. The evaluator grades the
returned text, including capped answers. The ordered prompt and ID digest is
`f11d3646db68a6cd43724853521e7218abcc2772e5c45ea63a5c4299531b74f0`.

Both Axiom pilots often returned unrelated functions or incomplete code.
Their equal totals do not establish equal ability. Before expanding the
test set, check training coverage for following instructions, preserving
function signatures and answering in the requested format. Keep public
evaluation questions out of supervised examples.

## Scope and scoring

These are deliberately small, nonrandom subsets chosen before inference
to fit the shared context. They cannot be submitted or compared directly
as full benchmark scores. Historical training overlap is unknown.

- [EvalPlus](https://github.com/evalplus/evalplus) uses three short Python
  functions each from HumanEval+ and MBPP+. Each must pass every supplied
  base and extra input using exact, independently computed expected values.
- [Aider Polyglot](https://github.com/Aider-AI/polyglot-benchmark) uses
  poker, dominoes and transpose from the Python exercises. The original
  unit tests run on one implementation without edit feedback or repairs.
- [RepoQA](https://github.com/evalplus/repoqa) uses three descriptions
  with three same-repository Python snippets each. The expected reply is
  the exact function name. This measures compact retrieval rather than
  long-context function reproduction.
- [IFEval](https://github.com/google-research/google-research/tree/master/instruction_following_eval)
  checks quotation, bullet count or keyword frequency on three prompts.
  It does not judge factual quality.
- [BFCL](https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard)
  uses three simple Python schemas from v4. A bare keyword call must match
  all expected values. Names such as math.gcd denote benchmark schemas.
  Their keyword conventions differ from Python's positional APIs.
  No function is executed.
- [GSM8K](https://github.com/openai/grade-school-math) uses three short
  test questions. Only the final integer is requested and scored.

The [code adapter](public_code.py), [retrieval adapter](public_repoqa.py)
and [task adapter](public_tasks.py) specify the source pins and selections.
Python grading uses the existing macOS sandbox with network access and
forking denied, bounded time and output, and a temporary directory.
The candidate and tests share the sandbox and interpreter. This is a
functional check, not a tamper-proof grading service.
