# Nano supervised training study

The later [standalone reading study](READING.md) uses the same encoding
and scheduling tools to compare answer supervision with an additional
loss for confusing two answers from the same passage.

This experiment measures how much time Nano can save when only the answers
and their end tokens receive direct loss. The [plan](PLAN.md) fixes the
comparison, including the quality thresholds. The [results](RESULTS.md)
separate preparation time, optimizer time and transfer to new tasks.
The original [Nano 1.1](../nano11/RESULTS.md) export stays intact.

## What changes

1. [Generate](grounding.py) 16,384 pairs. Change a field, identifier or
   argument so the answer must change with it. Recover the requested value
   from the displayed inputs, check Python functions by syntax tree and
   parse structured outputs with types intact. No model supplies labels.
2. [Screen and pack](prepare.py) the 32,768 distinct prompts. Reject the
   whole pair on a normalized prompt match or a shared 12-word span with
   any of 758 evaluation prompts. Check prompts and answers. Shuffle the
   examples, then the packed windows. The [manifest](study.json) pins
   the source files, counts and array. These lexical checks cannot rule
   out similar tasks or broader exposure by the comparison models.
3. [Encode in batches](encoding.py) of up to 256 turns. Decode the actual
   token IDs to check each input before mapping them to Nano's vocabulary.
   Preserve order, special tokens and whole turns.
4. [Train](train.py) on the same sequences, starting from the same 65M
   Nano 1.1 export with new optimizer state. The dense control computes
   logits at every position. The [selective implementation](engine.py)
   gathers hidden states before the tied output projection. It retains
   the full vocabulary and full causal context. Round the number of
   projected rows up to a multiple of 128 for graph reuse and mask the
   extra rows. Only use this implementation for binary answer masks.
   The weighted prompts and prose in the earlier 100M run need dense loss.

## Reproduce locally

Use a fresh study directory with the [1.1 environment and verified parent
export](../nano11/README.md) and [cached public suites](../../evals/PUBLIC.md).
The trainer checks the exact parent hash. Another machine's independently
trained 1.1 export may differ. Checkpoints, benchmark answers and source
datasets stay local. Run from the repository root on Apple Silicon.

```sh
PY=local/nano-env/bin/python
export RAYON_NUM_THREADS=4
"$PY" -B -m model.nano_lab.prepare
cmp model/nano_lab/study.json local/nano/grounding/data/manifest.json
AXIOM_TEST_NANO_GPU=1 "$PY" -B -m unittest test_nano_lab
"$PY" -B -m model.nano_lab.train --compare
"$PY" -B -m model.nano_lab.measure
"$PY" -B -m model.nano_lab.measure --cpu
```

Run the same training command after an interruption. Recovery checks
the saved optimizer step and counts against the original data. It saves
state every 500 steps and at completion. If only the dense export was
saved before interruption, omit `--compare` to finish the projected
arm. The commands refuse to replace an existing dataset or export.

## Check quality

The [comparison](../../evals/nano_lab.py) uses the raw workers, including
Qwen only as an external reference. It requires the historical pilot
checkpoints, Nano 1.0 and 1.1, both final study exports and the local
reference runtime. Run all seven models on the new tasks. On the three
regression suites the default reuses all five controls together from
hash-pinned private reports. Use `--fresh` on those suites to rerun all
models when the original reports are unavailable.

```sh
for suite in grounding expanded transfer blind11
do
    PYTHONPATH=src local/qwen-env/bin/python -B -m evals.nano_lab "$suite" || break
done
PYTHONPATH=src local/nano-env/bin/python -B -m evals.nano_lab assess
```

Each suite writes once to `local/public/grounding-<suite>.json`. On
interruption, run just the missing suites. The final check verifies
prompt order, budgets, model identities, per-suite counts and complete
pairs. It recomputes exact and typed grades and uses the saved public
grades without executing answers again. The decision covers further
supervised experiments only. It cannot launch training or change defaults.
