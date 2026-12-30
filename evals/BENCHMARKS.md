# Public evaluation in Axiom 5.10

Use the 70-case smoke comparison for regressions. Use the broader datasets
to measure first responses and to collect predictions for independent grading.
These are local protocols. Even a full run uses Axiom prompts, decoding and
budgets, so report the protocol hash and avoid leaderboard comparisons.

## Plan without loading weights

Run from the repository root after setup. Use the existing public packet command
`./axiom bench --public --prepare` to prepare the six checksum-verified sources.

```sh
./axiom bench catalog
./axiom bench development
./axiom bench full
```

Development selects up to 100 cases **per suite** by stable hash of suite and
ID (600 by default). Full selects all available rows of each requested suite
(3,027 by default). Missing or corrupt requested data stops the plan. The
development cases are included in full, so full is not an independent holdout.

| Suite key | Default data | Scoring |
| --- | ---: | --- |
| gsm8k | 1,319 test | Final line with #### and integer |
| ifeval | 541 | External |
| humanevalplus | 164 | External |
| mbppplus | 378 | External |
| bfcl | 400 v4 simple Python only | External |
| polyglot | 225 exercises across six languages | External |
| mmlu_pro | Supply export | Exact letter |
| livecodebench | Supply export | External |
| ruler | Supply one task and length per export | External |

The three optional inputs use [these JSONL fields and filenames](bench_data.py).
Keep the source revision, date range, task and split alongside your export.
Full means every row in that file. The runner cannot authenticate its origin
or completeness. Never include test answers in the prompt fields.

## Run and resume

```sh
./axiom bench development --suite gsm8k --limit 2 --model qwen35-4b --engine native --run-dir local/check/native
./axiom bench development --suite gsm8k --limit 2 --model qwen35-4b --engine axiom --run-dir local/check/axiom
./axiom bench compare local/check/native/results.json local/check/axiom/results.json --out local/check/report
```

Repeat the exact run command to resume. Use a new private directory for each
arm and a fresh report directory. Each completed response has a checksum.
Keep the entire folder private. The final results.json includes raw responses,
case IDs, measurements and manifest. Reports omit responses. Local checksums
detect accidental changes and do not certify authorship.

Repeat --suite to combine datasets. Omit --model for qwen35-35b-a3b. Set
AXIOM_EXPERT_RESIDENCY=adaptive for the adaptive 35B arm. Both MLX engines use
fresh cases, greedy decoding, the existing repetition processors, thinking off,
a 1,024-token generation cap and 8,192-token context by default. Adjust --cap
and --context together before starting. Oversize prompts stop the run. Low
resource mode limits the combined budget to 2,048 tokens. Retry on a less
loaded host with the same settings or plan a separate smaller-budget run.

## External grades

The broader runner never executes generated code or calls. Use an independently
isolated evaluator and map its per-item verdicts to the exact string IDs in
results.json. For a one-case IFEval run the grade file has this shape.

```json
{"suite":"ifeval","grader":"strict-prompt","revision":"replace-with-evaluator-commit","result_hash":"replace-with-result_hash","grades":{"replace-with-case-id":true}}
```

```sh
./axiom bench score local/run/results.json local/grades.json --out local/run/graded.json
```

Supply all IDs for one suite. Chain the newly graded file and its updated
result_hash for the next suite. Compare only like grader names and revisions.
Imported scores are declarations. Missing grades remain unscored. Check
truncations before interpreting errors. Wilson intervals describe individual
proportions. Inspect paired gains and regressions in report.json.

## Existing controls

```sh
./axiom bench smoke local/reference axiom
./axiom bench smoke local/control native
./axiom bench compare local/reference.json local/control.json --out local/comparison
```

The smoke command retains the existing sandboxed checks, swap sampler and
pinned llama.cpp control (`llama --bin-dir PATH --gguf FILE`). Put Axiom first
for smoke. Use [the strict memory checks](RUNTIME59.md) for runtime promotion.
The dashboard is descriptive. Compare timing only under matched load, power,
model and cache conditions. MLX timing covers generation, excludes load and
planning, and differs from llama.cpp process timing. Physical peak includes
loading. No energy or ANE utilization is inferred.
