# Axiom Nano 1.8

An opt-in local experiment for public benchmark transfer. The integrated
model combines the frozen [1.7 recovery model](../nano17/README.md),
a separately adapted 65M language model and three supervised readers.
The [evaluation](RESULTS.md) reports their contributions separately.
Qwen is an external comparison only. The default remains Nano 1.0.

**Use `1.8-guarded` for the experiment.** The original 1.8 trial lost
17 previously correct answers. The [compatibility policy](guard.py)
keeps the old path when the single-function decoder or adapted generator
would be used on text containing multiple Python function definitions.
The check counts declarations by pattern. Quoted examples or comments
may count, and a name starting with a non-ASCII letter can be missed.
The original `1.8` and the generator alone remain available for comparison.

## Run locally

With the local 1.7-bridge and 1.8 weights installed, run

```sh
./axiom nano --version 1.8-guarded --check
./axiom nano --version 1.8 --check
./axiom nano --version 1.8-guarded 'How would I invoke plot.point(x: int, y: int) for y 17 and x 8? Return only the Python call.'
./axiom nano --version 1.8-lm 'How would I invoke plot.point(x: int, y: int) for y 17 and x 8? Return only the Python call.'
./axiom nano --version 1.7-bridge --check
```

All three 1.8 commands check the same [package](candidate.json).
`1.8-lm` bypasses every reader and runs the adapted generator on every
prompt. In `1.8`, the [router](runtime.py) chooses before generating
an answer. It preserves the earlier decoder outside the supported
requests, including high-confidence Python completions. It uses the
adapted generator for some fact-based list and quoting requests and
when an eligible program request has no confident expression. The
command returns text and never invokes a proposed call or runs a program.

- The [call reader](calls.py) scores spans against typed fields and uses
  a bounded search for a non-overlapping assignment. It handles one
  signature, up to eight scalar fields and at most 160 input tokens
  outside the signature under its own tokenizer. Repeated values, complex
  nested arguments and ambiguous names can defeat this representation.
- The [lookup reader](lookup.py) ranks up to 16 Python declarations
  against the question using features of identifiers and bodies. It
  needs evidence in the supplied text. It cannot search a repository.
- The [program reader](programs.py) ranks 159 manually specified Python
  expressions using learned weights. Only safe identifiers are copied
  into an expression. It cannot freely compose novel algorithms. A
  plausible name and arity do not guarantee correct behavior.

## Reproduce and audit

Use the existing Apple Silicon Python 3.11 environment with MLX 0.33.0.
The private, ignored model exports and benchmark caches are required.
Git contains source and hashes, without downloaded task contents, model
answers or trained binaries. A clean clone cannot reproduce the local
scores by itself. The export intentionally rejects a different fit,
including nondeterministic weight changes.

```sh
export PYTHONPATH=src
PY=local/qwen-env/bin/python
"$PY" -B -m evals.nano18
"$PY" -B -m evals.nano18_guard
AXIOM_TEST_NANO_GPU=1 "$PY" -B -m unittest discover -p 'test_nano18*.py' -q
```

The first command recounts original answers and verifies saved code grades
without executing submissions. The second verifies the guarded replay
against both frozen paths. The tests include isolated reference and
negative-control executions when source archives are present.

For a new experiment in an empty run directory, the procedure was

1. Freeze the [plan](PLAN.md), samples, tests and control answers using
   `evals.nano18_controls`. Keep the prompt workers separate from graders.
2. Run `model.nano18.train` and `model.nano18.export`. The export rebuilds
   the checked mixture and reader weights, verifies both epochs and installs
   the lower development loss checkpoint. The reader fits use only
   training examples. The program vocabulary and features were refined
   with development feedback.
3. Run `evals.nano18_retention` against the familiar split, record the
   counts and freeze the candidate and worker. Run `evals.nano18_collect`
   to capture first answers with the same context and output limits.
4. Freeze their hashes, then run `evals.nano18 --grade` once. This executes
   code submissions in the existing macOS sandbox. If the sandbox stage
   completed and only the recount was interrupted, `--resume` uses the
   pinned grade file. Never regenerate responses to replace a failure.

After measuring the first trial, we froze a separate policy and
[12 additional reading pairs](../../evals/guard18_cases.py). The
`evals.nano18_guard_collect` worker captures new first answers for these
pairs, live public replays and all older routing decisions. Collecting the
new controls requires the pinned raw Axiom and Qwen installs. The
[recount](../../evals/nano18_guard.py) requires the exact earlier completion
on each unchanged path, including the stop reason and token count.

The starting weights and 1.7 decoder remain intact. The separate trained
tail adds 9,096,320 parameters in storage, plus the three readers. This
is a larger installation than a single 65M checkpoint.
