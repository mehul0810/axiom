# Axiom

Axiom runs chat, single-file edits and a repository coding agent locally on
Apple Silicon. Each task can use a different model from Hugging Face. The
starting model is the pretrained `Qwen3.5-4B-4bit` from the
[backend comparison](model/qwen_eval/RESULTS.md). Optional runtimes let you
generate PNGs and ask questions about images.

## Quick Start

Start on an Apple Silicon Mac with Python 3.11 or newer.

```sh
git clone https://github.com/mehul0810/axiom.git
cd axiom
./setup.sh
./axiom chat
```

`./setup.sh` installs the pinned MLX dependencies into `local/qwen-env`,
then downloads and verifies `qwen35-4b` (~3.1 GB). To choose your own model from
the start, run `./setup.sh --skip-model` instead. See [SETUP.md](SETUP.md)
for manual steps, memory guidance and troubleshooting.

`./axiom brief` and `./axiom check-python` need **no setup or model** (Python
3.10+ stdlib only).

## Choose a model for each task

Try a smaller model for chat while keeping the original coding defaults.
Run these commands from the Axiom directory.

```sh
./axiom models list
./axiom models download qwen35-2b --dry-run
./axiom models download qwen35-2b
./axiom models verify qwen35-2b
./axiom models use chat qwen35-2b
./axiom models defaults
./axiom chat
```

`download` installs weights without changing defaults. `./axiom models use TASK KEY` saves
one choice for this Axiom installation in `local/model-defaults.json`.
`./axiom models reset chat` restores the built-in chat choice and keeps
all downloads. If you skipped the initial model, download it before using
any task that still points to it.

| Task | Built-in model | Where the choice applies |
| --- | --- | --- |
| `chat` | `qwen35-4b` | Interactive chat and the shared `daemon` |
| `code` | `qwen35-4b` | Single-file edits and `evals/model_bench.py` |
| `agent` | `qwen35-4b` | Repository coding agent |
| `image` | `flux2-klein-4b-q4` | Generate a PNG from a prompt |
| `vision` | `qwen35-4b` | Inspect an image with `vision` or chat's `inspect_image` tool |

Use `./axiom models list --installed --for agent` to find compatible local
choices. Pass `--model KEY` to override the task default for one run.

```sh
./axiom chat --model qwen35-4b
./axiom code /path/to/project src/example.py 'Validate empty input' --model qwen35-4b
./axiom agent /path/to/project 'Add a slugify helper' --model qwen35-4b
```

To download a public model outside the [catalog](models.json), give its
Hugging Face ID and choose a local name with `--as`.

```sh
./axiom models download mlx-community/Qwen3-0.6B-4bit --as qwen3-small --kind text
./axiom chat --model qwen3-small
```

See [download and compatibility details](SETUP.md#download-a-hugging-face-model)
for revision pins, supported formats and trust limits. After
[optional runtime setup](SETUP.md#optional-image-and-vision-runtimes), you
can generate an image and inspect it with a different model.

```sh
./axiom image 'A red canoe on a still lake at dawn' --model flux2-klein-4b-q4 --output canoe.png
./axiom vision canoe.png 'What is reflected in the water?' --model qwen35-4b
```

## Chat with Axiom

From the repository directory, run:

```sh
./axiom chat
```

Use `/help` for commands, `/status` for resource readings and `/quit` to exit.
Use `/models` to see the current model, installation status and defaults.
In local chat, `/model KEY` switches to another installed model for the
rest of the session. For example, `/model qwen35-2b` keeps the thread
open and leaves saved defaults unchanged. With `--use-daemon`, Axiom prints
a command to resume separately and leaves the shared model running.

Chat streams responses on the GPU by default. CPU inference
(`--device cpu`) can be much slower. MLX startup may still require Metal.
The reply limit defaults to 1,024 tokens. Set `--max-tokens` from 1 to 4,096,
leaving room for the prompt in the selected profile.

**Chat history is saved locally.** Axiom stores messages, tool feedback, a
summary, a title derived from the first prompt, the project folder, tool
permissions and the last saved script selection in `local/threads.db` under
the Axiom installation. Use `/threads` to find a thread ID and
`./axiom chat --thread ID` to resume it. `/clear` deletes this thread's
messages, summary, derived title and script selection, and clears its prompt
cache. It keeps the project and permission settings and leaves files on disk.

Start a new project session with `./axiom chat --project /path/to/project --tools`.
Read the project and approval mode shown at startup or after `/thread ID`.
The destination thread's saved mode applies. New threads ask for permission
unless started with `--auto`. Use `/mode ask` or `/mode auto` to change the
current thread. Structured tools are optional. With tools enabled, file reads
and searches can run without a prompt.

`/save` writes the last Python block to `local/thread_<id>_script.py` under
the active project. Use `/save path.py` to choose another project file.
`/check` and `/blender` use the saved selection. If the file changed or
the selection is unknown, review it and give an explicit path or save again.

The normal profile allows 8,192 tokens including the response. The low and
high profiles allow 4,096 and 16,384 respectively, capped by the model.
The default `auto` profile selects normal or low based on available resource
readings. Chat summarizes older complete exchanges to fit the current turn.
It rejects messages over 65,536 characters or too large to fit on their own.

Local chat caches one prompt prefix in memory. `/unload` releases the model
and cache. The next message reloads the weights. With `--use-daemon`,
sessions share a single model and `/unload` affects all clients. A busy
server refuses unload. If the selected model, snapshot or device differs
from the running server, use a matching configuration or omit `--use-daemon`.
Cancellation takes effect between generated tokens.

Axiom samples thermal state, low power mode, CPU load and MLX process memory
to adjust prompt processing. These readings are estimates of resource usage
and do not guarantee system responsiveness.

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

After setup, run these checks from the repository root on Apple Silicon.

```sh
./verify.sh
./verify.sh --bench
```

The first command checks shell syntax, the installation and hardware, compiles
Python, runs both test suites and executes handwritten Python, PHP, Node and
headless Blender examples. The second also compares cached and uncached
generation on Metal and tests code produced by the configured `code` model. Missing
runtimes appear as skips. An incomplete live model benchmark exits nonzero.
Verification runs locally. See [SETUP.md](SETUP.md) for requirements.

## License

Licensed under the [MIT License](LICENSE).

## Archived model and training source

The [model guide](model/README.md) explains how to find the earlier v2.4
decoder, training code and Core ML probe in the `archive/scratch-experiments`
tag. The current chat, code and agent commands use installed MLX models.
The brief command uses lexical retrieval.

## Experimental single-file coding workflow

`./axiom code PROJECT FILE TASK` asks the selected coding model for a complete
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

This workflow handles one small file and one test command, with up to
8,192 tokens for input and output combined, capped by the selected model.
It cannot browse a repository, execute commands
chosen by the model, repair failed tests automatically, or use the Neural Engine.
It reuses chat's GPU/CPU selection and per-turn resource planner; it does not
monitor system-wide memory pressure or guarantee that other apps remain unaffected.
It does not retain a prompt cache between independent invocations. Use `--device
cpu` to request CPU inference; it may be much slower.

## Experimental repository coding agent

`./axiom agent PROJECT 'Describe a coding task'` lets Axiom search and read
existing project text files, then propose a small exact-text patch across up to
five files. Preview is the default. With `--apply`, Axiom writes a valid patch
and can run one test command you supply explicitly:

```sh
./axiom agent /path/to/project 'Add a slugify helper and export it' --apply --test 'python3 -m unittest'
```

To keep the original checkout untouched by the agent's patch, pass
`--worktree /path/to/new-directory`. Use the repository root as PROJECT and
a new directory outside it. Axiom creates a detached checkout of HEAD,
excludes uncommitted files and keeps the checkout for review. The test
command still runs with your normal user permissions.

The agent can choose `search`, `read`, `patch`, `ask_user` or `finish`. It
cannot ask the CLI to execute a command. After a failed test, it receives the
bounded test output and may make one repair patch; the same test runs once more.
Tests run with your normal user permissions and are not sandboxed. A failing
second run leaves the changes in place for inspection. Review the printed patch
and project status.

Axiom caps the agent context at 8,192 tokens or the model limit, whichever
is smaller. It applies the resource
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
| `--model <key>` | Saved `chat` choice | Use an installed chat model for this session |
| `--use-daemon` | off | Share one loaded model across Terminal sessions via `./axiom daemon` |
| `--tools` | off | Enable structured JSON tool calling (`search_files`, `read_file`, `save_script`, `check_python`, `run_blender`, `inspect_image`, `ask_user`) |
| `--project DIR` | current directory for new threads | Select project files and instructions. Must match the stored directory on resume. |
| `--auto` | off | On a new thread, auto-approve `save_script` and `run_blender` tool calls |
| `--profile` | `auto` | Context ceiling profile: `low` (4K), `normal` (8K), `high` (16K), or `auto` |
| `--thinking` | `off` | Adaptive reasoning toggle: `off`, `on`, or `auto` |
| `--idle-timeout` | `120` | Seconds idle before unloading model weights (`0` disables) |
| `--thread <id>` | new | Resume a persistent SQLite task thread (`local/threads.db`) |

In-chat commands: `/continue`, `/save [path]`, `/check [path]`, `/blender [path]`, `/threads`, `/thread <id|new>`, `/models`, `/model KEY`, `/mode ask|auto`, `/status`, `/unload`, `/clear`, `/help`, `/quit`.

## Running generated code

Chat's Blender runner and the [execution checks](evals/run_eval.py) require
macOS `/usr/bin/sandbox-exec`. If the sandbox cannot start, execution stops.
The child runs in a temporary directory with restricted reads, writes and
network access. It cannot rely on project files or the caller's environment.
Review scripts before running them. The sandbox has no disk quota.

For Blender previews, set `scene.render.filepath = os.environ["AXIOM_PREVIEW_PATH"]`
after importing `os`, then render with `write_still=True`. Chat reports a new
`render-*` folder beside the script for exported assets. The creative loop
checks each iteration's private preview before replacing the previous file.
The export limit is 128 supported files totalling at most 512 MiB per run.

The `--test` commands you provide to `code` and `agent` run with your normal
user permissions. Only use them with a project and test command you trust.
