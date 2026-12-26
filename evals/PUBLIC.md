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

## Evaluate a Nano 1.0 export

Supply the expected lowercase SHA-256 from the completed training export.
The evaluator stages the verified bytes from `local/nano/1.0/model.safetensors`
and uses the same pinned architecture, tokenizer and FP16 decoding as the
65M pilot. Adding Nano retains all three original comparison arms. A missing
or mismatched file stops the run. `--check --nano` also checks the export digest.

```sh
./axiom bench --public --expanded --check
./axiom bench --public --transfer --check
./axiom bench --public --expanded --nano "$NANO_SHA256" --output local/public/nano-expanded.json
./axiom bench --public --transfer --nano "$NANO_SHA256" --output local/public/nano-transfer.json
```

Keep the reports separate. The expanded public packet includes all 21
original cases and seven additional cases per suite, for 70 total. Use
case IDs to separate familiar tasks from additions. The same grading rules
apply. Polyglot adds connect, forth, hangman, proverb, react, wordy and
zipper. The expanded prompt and ID digest is
`142829705629ce9090f39935ec955ddeef8a3f0cfee2a180b7ac9ed4b8cbcfda`.

The independently authored [transfer packet](nano_transfer.json) has six
tasks each for Python, PHP, JavaScript, math, reasoning, structured JSON,
tool calls and instruction following. The [grader](public_transfer.py)
checks 36 exact answers after trimming outer whitespace and 12 typed JSON
objects with key order ignored. It rejects duplicate keys. No tool calls
or code are executed. The prompt and ID digest is
`0a12340f43f183f742aa5b177c920d713aaa4d5672b24e5dda45b61599682a5d`.
Keep this packet out of training and checkpoint selection. Once inspected
for improvements it becomes regression material. Use fresh independent
tasks for subsequent claims of generalization.

## Compare Nano 1.1 against all four baselines

Set `NANO11_SHA256` to the SHA-256 of the final export selected on development
data. The worker verifies `local/nano/1.1/model.safetensors` against that digest.
`--nano11` includes both original pilots, the external Qwen reference and the
original [Nano 1.0 checkpoint](../model/nano/RESULTS.md). Both Nano workers
use the pinned `model/nano` runtime. Do not pass `--nano` with `--nano11`.

```sh
./axiom bench --public --blind11 --check
./axiom bench --public --expanded --nano11 "$NANO11_SHA256" --output local/public/nano11-expanded.json
./axiom bench --public --transfer --nano11 "$NANO11_SHA256" --output local/public/nano11-transfer.json
./axiom bench --public --blind11 --nano11 "$NANO11_SHA256" --output local/public/nano11-blind.json
```

The 70 public and 48 previous transfer tasks are regression measures.
The [blind packet](blind11.py) has 60 fresh cases per category, 480 in
total. It always runs all five models from scratch. Each model receives
only IDs and prompts. Record the first result separately and keep the blind
packet out of training, prompt engineering and checkpoint selection. Its
ordered prompt and ID digest is
`1d0f71682aab3e05b9aaea349561eba6c668eda9420895bc6d30684f4e7c242e`.

For `--expanded` and `--transfer` only, add `--reuse-nano10` to resume from
the four completed baseline arms. This opt-in mode requires the exact private
`local/public/nano-expanded.json` or `local/public/nano-transfer.json` pinned in
[public.py](public.py). It checks the file digest, ordered prompts, decoding
settings and grading modules, preserves the original answers and grades, and
runs only Nano 1.1. The report's `reused` field records the previous model IDs,
file, digest and original module hashes. Timings in reused rows belong to the
earlier runs. To check the inputs without inference, replace `--output PATH`
with `--check`. If the pinned reports are unavailable, omit `--reuse-nano10`
to rerun all five arms.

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
