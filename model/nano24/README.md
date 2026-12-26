# Axiom Nano 2.4 research experiment

[Results and decision](RESULTS.md) · [Original plan](PLAN.md) · [Post-trial check](RECOVERY.md)

The first trial failed retention and paired transfer. A separate
fallback fixed 23 earlier failures with no observed losses but tied
2.3 on fresh reading. The existing Nano installation and the 2.3
preview remain intact. The new weights are local research artifacts.
Do not use the standalone update as a replacement for the earlier model.

## What was trained

The previous preview used the same language weights as Nano 2.1.
[Training](train.py) starts there and updates **all 80 parameter tensors**
of the 65,389,057-parameter generator. The [joint model](network.py)
adds two 640 by 256 matrices, or 327,680 parameters. They predict the
start and end of a short answer in the supplied text. The model uses the
assistant marker to represent an unanswerable copy request. It can still
train on a non-copy answer through its ordinary next-token loss.

The objective combines mean cross-entropy on answer tokens including
EOS with half the mean boundary loss. The reader learns from the causal
prompt states through the assistant marker. Candidate positions exclude
all later answer tokens. A live Metal test changed the entire answer
suffix and checked that the boundary predictions stayed unchanged.

| Data | Training | Development |
|---|---:|---:|
| Paired stories | 9,984 | 416 |
| Paired records | 5,000 | 250 |
| Earlier verified examples | 3,840 | 0 |
| **Total** | **18,824** | **666** |

The [stories](stories.py) vary who did what, when and where.
[Records](records.py) vary the layout, column order and distractors.
These locally authored generators produce template-based examples.
Development uses different situations and formulations for stories and
three new record layouts. It shares the underlying skill families.
Checks reconstruct each target, require a unique contiguous answer in
new lessons and reject swapped labels. Review sampled the generated
families. It did not establish perfect linguistic quality.

[Preparation](prepare.py) reserved 7,050 previous and new assessment strings,
then added 666 development prompts before screening training. It applied
normalized, numeric-pattern and 12-word overlap checks, verified token
boundaries and round trips, and kept contrast pairs together. Replay used
1,440 earlier writing, list and Python examples from the pinned 2.3 data
and 2,400 prior records from the 2.2 rehearsal pool. There were 2,640
abstention targets. No Qwen weights, responses or benchmark answers were
used in training.

The M1 Max fit used MLX 0.33.0, FP16 computation with FP32 master weights,
AdamW, a peak learning rate of 0.00011, gradient clipping at 1 and batches
of up to 32 length-grouped examples. Two complete passes took 1,178 updates
and 257,936 supervised answer tokens. The [training record](fit.json) counts
1,255,388 tokens per pass including prompts and delimiters. The update loop
took 246.4 seconds, excluding validation and checkpointing.

## Local use

The commands require the original Apple Silicon environment, model
installations and private records. Git contains sources, digests and
aggregate evidence. Checkpoints, training records, first answers and
per-case judgments stay under the ignored local directory.

```sh
export PYTHONPATH=src
PY=local/qwen-env/bin/python
"$PY" -B -m model.nano24 --check
"$PY" -B -m model.nano24 --raw 'Taylor brought a box and Sam brought a folder. Who brought the folder?'
"$PY" -B -m model.nano24 'Taylor brought a box and Sam brought a folder. Who brought the folder?'
"$PY" -B -m model.nano24.preserved 'Taylor brought a box and Sam brought a folder. Who brought the folder? Answer only.'
```

The first generation runs the selected language model alone. The second
runs the original integrated trial. Its reader proposes a literal answer
only for eligible requests. It defers on uncertain boundaries, earlier
direct answers, older structured readers and likely existing copies.
The last command runs the separate post-trial experiment. Its name does
not guarantee retention outside the tested cases. None changes the
default CLI. Treat generated code as untrusted.

The separate fallback uses literal substrings outside the detected
question. Instructions and incomplete numbers can still qualify.
See the [limitations and CLI checks](RESULTS.md#limits-and-next-experiment).

## Evidence and repeatability

```sh
export PYTHONPATH=src
PY=local/qwen-env/bin/python
AXIOM_TEST_NANO24_MLX=1 "$PY" -B -m unittest discover -p 'test_nano24*.py' -q
"$PY" -B -m evals.nano24
"$PY" -B -m evals.nano24_preserved
```

The first recount checks training, development selection, model identity,
controls, earlier answers and saved grades. The last command checks the
separate replay and confirmation evidence. Recounts do not execute new
submissions. A clean clone cannot reproduce private results by itself.

The original order was `evals.nano24_controls`, `model.nano24.prepare`,
`model.nano24.train` and `model.nano24.select`. The candidate pin records
the identity returned by `model.nano24.runtime.identity()` after selection.
The next stages were `evals.nano24_collect`, `evals.nano24_retention collect`,
`evals.nano24_grades --grade`, `evals.nano24_retention grade`, then
`evals.nano24_raw collect`, `evals.nano24_raw grade` and `evals.nano24 --seal`.
For the separate experiment, `evals.nano24_confirm_controls` froze the new
controls and the policy pin recorded `model.nano24.preserved.identity()`.
`evals.nano24_preserved collect` preceded any blind review and
`evals.nano24_preserved grade`. Use new paths for future fits. Preserve
the first evidence and avoid rerunning code grades.
