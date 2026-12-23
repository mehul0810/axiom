# Axiom v2.5

Axiom is an Apple Silicon personal intelligence project. This repository starts
with its first local workflow: turning a folder of project notes into a cited
Markdown brief that you can revise before saving.

## Try it in Terminal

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

## Verify

```sh
python3 -B -m unittest -v
```

## Model and training source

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
