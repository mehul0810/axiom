# Axiom Nano 2.8

This is an opt-in Apple Silicon research run. Keep the 2.7 reading
preview as the reference. Neither new standalone generator meets the
retention requirement, and calculation gains did not replicate.
See [the comparison](RESULTS.md), [initial plan](PLAN.md) and
[follow-up protocol](FOLLOWUP.md).

## Try the guarded numerical preview

From the repository root on the Mac with the original private model files,
use the existing Python environment. The installed CLI and chat defaults
are unchanged. A fresh clone contains code, fingerprints and aggregate
results. It lacks the private model weights and cached first responses.

```sh
export PYTHONPATH=src
PY=local/qwen-env/bin/python
"$PY" -B -m model.nano28.preview --check
"$PY" -B -m model.nano28.preview "Nila packed 24 blue beads and 13 red beads for a fair. How many beads did Nila pack in total? Reply with digits only."
"$PY" -B -m model.nano27.reading --check
```

The preview retains the 2.7 reading path and its existing generator. For
short English questions requesting one number it can use three learned
decisions to select a quantity or execute a bounded integer program.
It expects two to four different positive digit quantities, one question
and a clear answer directive. It keeps every completed integer from 2.7,
even if it lies outside the supported arithmetic. This can also preserve
an incorrect answer. Do not rely on this preview for consequential math.

The first trial (`model.nano28`) preserves all integer answers. The
second (`model.nano28.bounded`) can retry certain unreachable values and
misdirected program drafts. Both remain available for reproducing
historical decisions. Use `model.nano28.preview` for experiments. It adds
protections for conflicting instructions and fenced numerical answers.
All changes charge the draft and replacement against one output limit.
A failed or over-budget replacement falls back to the original response.

For research on the **standalone** generators only, use
`model.nano28 --raw` for the development-selected update or
`model.nano28.bounded --raw` for its midpoint with raw 2.7. Neither
uses a reader, arithmetic executor or Qwen. The midpoint is built in
memory and does not require a second checkpoint.

## Training and data

The [review](review.json) fingerprints original synthetic stories and the
reviewed source used to render them. Independent AI reviewers checked the
64 numerical situations and their contrasts and both conditions of 64
prose scenarios. Automated checks cover the 4,096 rendered numerical
examples and 512 prose variants. This was not exhaustive human review.
The [split and filters](prepare.py) reserve entire development and test
families and screen exact text, number-normalized shapes and twelve-word
overlap with reserved material. These checks cannot exclude every semantic
near-duplicate. The training, development and holdout questions differ.

* The [data record](data.json) includes 1,044 complete texts with 44,157
  next-token targets. No context crosses a document boundary.
* Supervision includes 2,290 extraction and 2,290 calculation turns on
  matched stories, 564 worked equations, 412 language questions and
  2,048 reversible arithmetic drills. A further 2,876 screened prior
  examples use frozen 2.7 rehearsal. These 10,480 turns supplied 74,966
  target tokens. The [fit](fit.json) records 87 causal and 328 supervised
  updates to all 65,389,057 parameters.
* The [numerical rankers](rankers.json) train separately from the
  generator. They warm-start from 2.7 on 4,594 vetted numerical stories,
  including 2,304 reused stories. They learn intent, quantity selection
  and program ranking. Their operation set uses exact division, no
  repeated operand and bounded nonnegative intermediate results.
  The development search chose zero additional semantic weight and no
  margin threshold. This allows uncertain proposals.
* Training and selection used no Qwen examples, generations, weights or
  judgments. The reference is the same pinned Qwen3.5-4B 4-bit snapshot
  used in the previous comparison. It runs only in evaluation.

## Recheck

```sh
"$PY" -B -m unittest -q test_nano28 test_nano28_followup test_nano28_lessons test_nano28_passages test_unseen28 test_confirm28 test_transfer28 test_nano_cache test_nano_storage
"$PY" -B -m evals.nano28_followup
"$PY" -B -m evals.nano28_preview
```

The follow-up recount checks the original trial as well as the additional
sample, including all restored controls and document loss bounds. The
preview audit checks the extra format protections. Recounts use sealed
outputs and isolated code verdicts without running generated programs.
The original `evals.nano28` recount is retained for its initial record.
Use the stricter follow-up audit for retention claims.

Training and collection are write-once operations. The research sequence
was controls, preparation, training and ranker fit, freeze, first responses,
then isolated grading. The follow-up reused the initial evidence and
collected a separate third set. The [cache notes](../nano_lab/STORAGE.md)
describe the two retained versions and live dependencies. Preserve the
private evidence and earlier runtime files when working on future runs.
