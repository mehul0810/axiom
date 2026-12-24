# Axiom

Axiom is an Apple Silicon personal intelligence project. Its local chat,
single-file coding workflow, and repository coding agent use the
`Qwen3.5-4B-4bit` model selected in the
[backend comparison](model/qwen_eval/RESULTS.md). The decoder weights are
pretrained Qwen weights; earlier Axiom research experiments are archived under
[`model/`](model/README.md).

## Quick Start

On an Apple Silicon Mac with Python 3.11+:

```sh
git clone https://github.com/mehul0810/axiom.git
cd axiom
./setup.sh
./axiom chat
```

`./setup.sh` checks your platform and Python version, installs the pinned MLX
dependencies into `local/qwen-env`, and downloads + verifies the ~3.1 GB model
snapshot. Use `./setup.sh --check` to verify an existing install, or see
[`SETUP.md`](SETUP.md) for memory guidance, manual steps, environment variables,
and troubleshooting.

`./axiom brief` and `./axiom check-python` need **no setup or model** (Python
3.10+ stdlib only).

## Chat with Axiom

From the repository directory, run:

```sh
./axiom chat
```

Type messages at the prompt. Use `/clear` to clear the session, `/status`
for resource readings, `/help` for commands and `/quit` to exit. The default GPU backend streams responses.
`./axiom chat --device cpu` selects CPU inference. On this M1 Max, a short
CPU-only smoke test took more than a minute, while GPU chat responded promptly.
MLX startup may still require Metal access in a restricted environment. You can set
`--max-tokens` from 1 to 1,024; the default is 384.

Chat keeps its history in memory for this session. The default context limit is
8,192 tokens (`--profile low` 4K, `normal` 8K, `high` 16K), including the space
reserved for the next response. When needed,
Axiom omits the oldest complete exchanges and reports that. A message that
cannot fit on its own is rejected. Individual messages are limited to 65,536
characters. Chat uses local model files and offline
inference. It handles text; web search, persistent memory and tool execution
are separate capabilities.

Axiom caches one validated prompt prefix in session memory and clears it on
`/clear`. It samples thermal state, low power mode, CPU load and the MLX
process working set before each turn. When a valid reading signals pressure,
it reduces prompt processing chunk size while retaining the requested output
limit. `/status` displays the readings; unavailable values are shown as
unknown. This is best-effort adaptation and does not measure overall system
memory pressure or guarantee the responsiveness of other apps.

The [Core ML experiment](model/coreml_probe/README.md) tests Neural Engine
eligibility for an isolated block of an earlier Axiom model. It does not
establish Neural Engine execution or accelerate Qwen chat.

### Set up chat on this Mac

Run `./setup.sh` from the repository root (see [`SETUP.md`](SETUP.md) for
manual setup, version pins, `--skip-model`, `--check`, and `AXIOM_CHAT_PYTHON`).

## Project briefs

Use a folder of local project notes to draft a brief.

Requires Python 3.10 or newer. From the repository directory:

```sh
./axiom brief /path/to/notes --output /path/to/project-brief.md
```

1. Enter the topics the brief should cover, for example `launch date, budget`.
   Review the draft that appears.
2. Change the requirement mid-session by entering a replacement focus, such as
   `Actually, focus on staging access and data retention instead`. The CLI
   replaces the old focus and builds a fresh draft.
3. Use `/preview` to refresh the draft, `/save` to save and exit, or `/quit`
   to exit without saving. Choose a new filename in an existing directory.

Use specific words from the notes and separate topics with commas. The
workflow recursively reads up to 200 UTF-8 Markdown or text notes, each up to
128 KiB. It quotes up to two matching excerpts per topic and reports missing
evidence. Each citation includes the note path and line numbers. Relative
links point from the saved brief to the source files. Line navigation depends
on your Markdown viewer.

The workflow uses lexical retrieval and extractive excerpts. It can miss
synonyms and return passages that share words with the request. When notes
disagree, review the sources to decide which applies. This command runs
locally on the CPU with Python's standard library. It uses no model weights
or network calls. Runnable earlier Axiom chat experiments and checkpoints live
separately from this source repository.

Notes and saved briefs can live outside the checkout. If you prefer to keep
them in the checkout, place them under the gitignored `local/` directory.

## Check Python syntax

Run `./axiom check-python path/to/script.py` on a regular file up to 1 MiB.
Axiom uses the local Python compiler without running the file or writing
bytecode. Exit status 0 means the file compiled, 1 reports a syntax error
with its filename and line, and 2 signals a usage or file problem. A syntax
check cannot catch missing imports or runtime errors.

## Verify

```sh
python3 -B -m unittest -v
```

## License

Licensed under the [MIT License](LICENSE).

## Archived model and training source

> Earlier experiments under `model/` (other than `model/qwen_eval/`) are
> archived research code that references local checkpoints outside this Git
> repository. They are **not** required to run `./axiom`. See
> [`model/README.md`](model/README.md) for the active vs. archived breakdown.

The `model/v2.4/` directory preserves the latest existing neural model
experiment, including its architecture, tokenizer, configuration, inference,
training and evaluation scripts. Its decoder has 65,389,057 parameters and a
2,048-token context. This is the existing v2.4 experiment; the v2.5 brief
workflow above uses lexical retrieval independently of the neural model.

The scripts were developed in the original local Axiom workspace and refer
to earlier version directories and workspace-specific data paths. The trained
checkpoint, datasets and earlier version dependencies are not included here,
so this directory alone is not a self-contained chat or training installation.
It uses Python 3.11 or newer, MLX, NumPy and Hugging Face Tokenizers. The
archived launcher also refers to the original workspace environment. The original local experiment
and its checkpoint remain available in `../axiom24/` when this checkout is in
the original workspace.

### Reproduce decoder inference

The decoder-only entry point needs a directory containing compatible `meta.json`
and `model.safetensors`. Compatibility does not identify a version by itself. It checks the model and source hashes from the
metadata before loading the weights. The existing v2.4 workspace checkpoint is
`../axiom24/foundation`, with model SHA-256
`c480f70b9f918562a5f6d4acb00a4d016e7ef59b3a1899df23a31a2712dbeae6`. It is a local artifact and is not copied into Git.

For a separate environment on Apple Silicon with Python 3.11:

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r model/v2.4/requirements.txt
.venv/bin/python -B model/v2.4/infer.py \
  --checkpoint ../axiom24/foundation --device cpu \
  "Explain what a Python function does."
```

Use `--device gpu` for Metal inference. The pinned versions reproduce the
installed dependencies used in the baseline; package installation requires
network access. Decoder inference is separate from the original chat router
and its conversational memory.

Run the same short diagnostic on CPU and GPU, using a fresh output path each
time:

```sh
mkdir -p local
.venv/bin/python -B model/v2.4/benchmark.py \
  --checkpoint ../axiom24/foundation --device cpu --output local/cpu.json
.venv/bin/python -B model/v2.4/benchmark.py \
  --checkpoint ../axiom24/foundation --device gpu --output local/gpu.json
```

The benchmark records greedy responses, checkpoint and metadata hashes,
elapsed generation times, load time, and the process high-water RSS reported
by macOS. It is a small diagnostic, not a quality benchmark. RSS is not total
system memory consumption. Review generated code and answers before use.

### Experimental single-file coding workflow

`./axiom code PROJECT FILE TASK` asks the local Qwen model for a complete
replacement for an existing UTF-8 file and prints a diff. For example:

```sh
./axiom code /path/to/project src/example.py 'Fix the input validation'
./axiom code /path/to/project src/example.py 'Fix the input validation' --apply --test 'python3 -m unittest'
```

Preview is the default. `--apply` generates a **new** proposal, prints its diff,
and writes it without an interactive confirmation. Review the printed diff and
version-control changes. `--test` runs the explicitly supplied command only after
writing, without shell expansion. A failing or timed-out test leaves the change in
place. Tests and generated code run with your normal user privileges, can affect
other files, and are not sandboxed. Use a disposable project or a clean Git
checkout and inspect changes. The file writer limits its own edits to the selected
existing file, but does not defend against a concurrent hostile filesystem change.

This first workflow handles one small file and one test command, with a shared
2,048-token prompt/output budget. It cannot browse a repository, execute commands
chosen by the model, repair failed tests automatically, or use the Neural Engine.
It reuses chat's GPU/CPU selection and per-turn resource planner; it does not
monitor system-wide memory pressure or guarantee that other apps remain unaffected.
It does not retain a prompt cache between independent invocations. Use `--device
cpu` to request CPU inference; it may be much slower.

### Experimental repository coding agent

`./axiom agent PROJECT 'Describe a coding task'` lets Axiom search and read
existing project text files, then propose a small exact-text patch across up to
five files. Preview is the default. With `--apply`, Axiom writes a valid patch
and can run one test command you supply explicitly:

```sh
./axiom agent /path/to/project 'Add a slugify helper and export it' --apply --test 'python3 -m unittest'
```

The agent can choose only `search`, `read`, `patch`, or `finish` actions. It
cannot ask the CLI to execute a command. After a failed test, it receives the
bounded test output and may make one repair patch; the same test runs once more.
Tests run with your normal user permissions and are not sandboxed. A failing
second run leaves the changes in place for inspection. Review the printed patch
and project status.

Axiom uses the 8,192-token context ceiling and applies the resource
planner's prefill chunk size to each model step. The workflow skips dependency,
model, build and version-control directories during search, reads files up to
8 KB per request, and stops after nine model actions. It does not use a language
server, persistent agent memory, parallel agents, system-wide memory pressure
monitoring, or the Neural Engine. Each search scans at most 1,200 text files
and 16 MiB. The initial project file list inspects at most 1,200 filesystem
entries, including unsupported files, and marks the list when capped. Both
operations skip common credential filenames. Model/tool turns do not share the
interactive chat's in-session prompt cache.

## Chat flags & slash commands

```sh
./axiom chat --use-daemon --tools --profile auto --thinking auto
```

| Flag | Default | Purpose |
| --- | --- | --- |
| `--model <key>` | `qwen35-4b` | Pick a model from [`models.json`](models.json) |
| `--use-daemon` | off | Share one loaded model across Terminal sessions via `./axiom daemon` |
| `--tools` | off | Enable structured JSON tool calling (`search_files`, `read_file`, `save_script`, `check_python`, `run_blender`, `inspect_image`, `ask_user`) |
| `--auto` | off | Auto-approve `save_script` and `run_blender` tool calls |
| `--profile` | `auto` | Context ceiling profile: `low` (4K), `normal` (8K), `high` (16K), or `auto` |
| `--thinking` | `off` | Adaptive reasoning toggle: `off`, `on`, or `auto` |
| `--idle-timeout` | `120` | Seconds idle before unloading model weights (`0` disables) |
| `--thread <id>` | new | Resume a persistent SQLite task thread (`local/threads.db`) |

In-chat commands: `/continue`, `/save [path]`, `/check [path]`, `/blender [path]`, `/threads`, `/thread <id|new>`, `/models`, `/mode ask|auto`, `/status`, `/unload`, `/clear`, `/help`, `/quit`.

## Shared core & execution evals

- **`src/axiom/`** — shared paths (`config.py`), offline MLX backend (`runtime/backend.py`), path safety (`tools/safety.py`), and Python/Blender/sandbox checks (`tools/checks.py`).
- **`evals/run_eval.py`** — run real execution checks across Python, PHP, Node, and headless Blender:
  ```sh
  python3 -B evals/run_eval.py --run-suite --blender
  ```
- **CI** — [`.github/workflows/ci.yml`](.github/workflows/ci.yml) verifies shell syntax, compilation, unit tests, and eval self-checks across Python 3.10–3.12.
