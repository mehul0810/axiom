# Matched random-start pilots

Run from the Axiom repository root with both [variants](../pilots/variant.py)
prepared, [the checked SFT pool](../diverse/README.md) in local/diverse03 and
the archived v1.7 data and native bridge available. Use one process per size.
Preflight checks file hashes and builds a sample plan on CPU. It never starts
training without `--train`.

```sh
PY=../../work/bench/env/bin/python
"$PY" -B -m unittest discover -s model/pilot_training -v
size=65m
pilot_run() {
    "$PY" -B model/pilot_training/pilot.py --size "$size" --runtime "local/pilot-variants/$size" \
      --foundation ../../work/lang17/data --sft local/diverse03 \
      --bridge ../axiom13/native/Bridge.dylib "$@"
}
pilot_run --run "scratch-$size"
```

Use a fresh name for each new run. These commands exercise Metal and write
isolated checkpoints under local/. Repeat with `size=156m` after the first process exits.

```sh
pilot_run --run "split-$size" --smoke --until 5 --train
pilot_run --run "split-$size" --smoke --resume --train
pilot_run --run "direct-$size" --smoke --train
"$PY" -B model/pilot_training/compare.py "local/split-$size" "local/direct-$size"
"$PY" -B model/pilot_training/paired_check.py --size "$size" --runtime "local/pilot-variants/$size" \
  --foundation ../../work/lang17/data --sft local/diverse03 \
  --bridge ../axiom13/native/Bridge.dylib --run gradient
```

The comparator requires exact equality and reports tensor differences on failure.
Smoke runs use eight pretraining and four supervised updates and a shortened
validation set. The separate gradient check exercises an actual paired training
row, absent from those four updates. Use the following only for the longer run.

```sh
pilot_run --run "scratch-$size" --pretrain-steps 16384 --sft-steps 2000 --train
```

* Training initializes the decoder from seed 2701. The reused tokenizer matches
  the historical Axiom byte BPE. No other decoder weights are loaded. Resume
  reads only this run's own verified optimizer and network snapshots.
* Each pretraining step predicts 512 targets from 513 consecutive IDs within
  the model's 2048-token capacity. As in v1.7, loss covers all roles. Windows
  can cross BOS/EOS boundaries without inter-document attention masking.
  Windows touching an SFT dev source hash or normalized final question are
  skipped, including boundary targets. Both default plans skipped three windows
  touching two documents. Their 8,388,608-target SHA-256 is
  `ee5e8014023034148730f978dd568f8e4f72545dcdc5f470377148b9e815980d`.
* Supervision draws a deterministic permutation of all rows. The first 2,000
  provide 194,887 positive targets. The row digest includes alternatives.
  The v2.4 mask covers final answers and EOS, plus previous assistant spans for
  all_turns. Paired preference weight is 0.85. The same AdamW state continues
  from the engine cosine schedule at a fixed 0.00005 supervised learning rate.
* Full diagnostics use 16 equally spaced pretraining dev windows and all SFT dev
  rows at initialization, at the phase boundary and after supervision. They
  measure teacher-forced loss and pair preference. Reused text, shared prompts,
  semantic duplication and historical model selection limit generalization claims.
  Equal tokens and steps do not imply equal compute.
* The native governor, Metal, AC and free disk gates apply. MLX limits are 7 GiB
  of memory and a 512 MiB cache. Peak MLX allocation excludes other system use.
  Allow room for three optimizer checkpoints during rotation, export and a 5 GiB
  reserve. A full run takes considerably longer than smoke. Per-phase seconds
  count update calls only. Validation, checkpoint I/O and gate delays are extra.
* SIGINT, SIGTERM or a file named pause in the run directory requests a pause.
  Remove that task-owned flag before resuming with the same command and
  `--resume`. A wait timeout can also pause. The archived saver retains two
  complete states. A hard failure before the first complete write may require a
  fresh run. Existing completed outputs cannot be overwritten. The final folder
  is local/<run>/foundation. Load with unified.decoder(folder, attach=False).
