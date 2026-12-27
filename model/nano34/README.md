# Axiom Nano 3.4

This experiment trains a shared question, evidence and programming
encoder over [Nano 3.3](../nano33/README.md). The parent remains frozen.
A separate calibration step asks when the reader should override an
existing answer. The installed model and the default CLI are unchanged.

[Results](RESULTS.md) · [Acceptance criteria](PLAN.md) ·
[Training inputs](data.json) · [Fit](fit.json) · [Checkpoint identity](candidate.json)

The [corrective trial](RECOVERY.md) fits a separate update to 3.3.
Its [training record](refit.json) and [calibrated checkpoint](recovery.json)
are independent of the first fit. Both use the same acceptance criteria.

## Inspect or run

From the repository root with the project's Python dependencies, the
commands below read the tracked comparisons and check source digests.
They work without private weights, Metal or generated answers.

```sh
export PYTHONPATH=src
PY=local/qwen-env/bin/python
"$PY" -B -m evals.nano34_report
"$PY" -B -m evals.nano34_recovery_report
```

The following commands require the training Mac's private checkpoint
and parent files. Generation uses Metal. Treat generated code as
untrusted. The standalone CLI does not execute responses.

```sh
"$PY" -B -m model.nano34 --check
"$PY" -B -m model.nano34 --ask "Robin brought the map. Fran brought the book. Who brought the map? Give one word." --max-tokens 12
"$PY" -B -m model.nano34.recovery --check
"$PY" -B -m model.nano34.recovery --ask "Robin brought the map. Fran brought the book. Who brought the map? Give one word." --max-tokens 12
```

## Curriculum

| Admitted prompts per pass | Count |
|---|---:|
| New two-step links | 4,470 |
| New direct associations | 3,072 |
| Questions with a required fact missing | 1,490 |
| Exact phrase continuation in screened prose | 2,508 |
| Reused paired scenes and passages | 10,720 |
| Execution-verified Python requests | 7,840 |
| Earlier task, logic and format rehearsal | 7,910 |
| **Total** | **38,010** |

The [lesson builder](lessons.py) renders four possible bindings.
Changing the question or swapping two facts changes the required word.
For two-step items it independently recovers the two links from the
written statements. A missing-evidence example removes the necessary
link. It shares an instruction with an answerable example. The
[earlier reading curriculum](../nano33/lessons.py) supplies additional
paired examples. Prompts reuse structures, so counts overstate the
number of independent tasks.

The [screened book split](../nano29/README.md) supplies complete
training sentences. Each question checks the word following a
unique contiguous quotation. This introduces natural prose, though
it only teaches a local extraction task. Rehearsal supplies prompts
without answer targets. No external comparison model provided weights,
responses or training labels.

The [programs](coding.py) transform integer lists. The training set
contains 392 distinct functions with 20 descriptions apiece. A separate
development set holds out eight scale and offset combinations in
four output modes across three new instruction styles.
All 424 functions passed 4,240 isolated
checks against an independent reference. Extra checks prevent reuse
of reserved evaluation programs. This is a narrow program family.

[Admission](prepare.py) verifies sources, tokenizer round trips, unique
answer spans, distinct distractors, length, prompt duplication and
overlap with protected tasks. A bad member drops its whole group.
The run excluded 139 groups. A second check makes sure the word
selector can represent every surviving target and foil, including
words that split into a space and several fragments.

## Model

The [encoder](network.py) shares the parent's embeddings and uses
four 128-wide transformer layers with bidirectional attention over
the prompt and causal attention over generated tokens. Features
include shape, sentence boundaries and mention overlap. The model
learns whether to preserve the parent distribution, copy a word,
generate code or report missing evidence. The last two decisions
use a learned token distribution over the restricted training alphabet.
The first 256 positions are eligible within the 2,048-token context.

For reading, a second attention pass refines the question vector.
The loss rewards the exact starting position and penalizes a higher
score on the paired distractor. A selected source supplies one
alphabetic word and a stop marker, keeping subword fragments together.
This limits the reader to single-word extraction. Its learned confidence
must exceed 0.98 and its strongest position must exceed 0.32.

[Calibration](train.py) uses 512 different direct or linked examples.
Only disagreements where exactly one side is correct contribute to
a regularized logistic comparison. Inputs are the reader's confidence
and entropy, the parent's first-token confidence, agreement on the
initial token and an intercept. The parent must match the full target
including stop. The reader must select the right position. A positive
comparison is required for a correction. The 512 examples are training
data, separate from both development and independent assessment.

Program or missing-evidence generation requires confidence above 0.99.
For programs the model also preserves a common first token if the parent
assigns it more than 0.80 probability. Active predictions mix 98% new
and 2% parent probability. Outside the active range the decoder returns
the original values directly. All decisions use the prompt and the
model's own state. There is no runtime solver or benchmark lookup.

## Corrective trial 3.4r

The initial development results showed excessive abstention on
answerable questions and zero correct functions. Before reviewing
the unseen results, we trained [an alternative](refit.py) on the same
38,010 prompts. Both candidates load the original 3.3 parent.

[The word scorer](evidence.py) learns to select among candidate words
using frequency, case, proximity and direct or indirect links to the
question. A 24-unit hidden layer trains for six passes over 20,770
examples where the candidate list includes the target. A separate
ridge regression selects the task. [Calibration](recovery.py) takes
the fifth percentile of word confidence on training calibration items
where the new proposal alone was right. This measures coverage of
potential gains. It cannot protect every earlier success. The reader
requires a question mark and can return `unknown` at low confidence
only when that word occurs in the prompt.

The programming path uses word pairs, operand order and nearby words
to predict output length and the variable tokens of a learned layout.
It requires at least two numeric mentions. Each position is limited
to tokens observed there at that length. Singleton positions preserve
fixed syntax. Repeated ambiguous variable alphabets in one layout
invalidate the checkpoint. A success here tests composition within
those layouts. It cannot demonstrate unrestricted Python generation.
The update uses the same 256-position limit and probability mixture
as the first trial.

## Verify locally

These checks require the original inputs. Admission invokes the
project's restricted Python execution checker. Reproduction retrains
in temporary storage, then compares the weights, update order, curve
and calibration. The recount checks stored first answers and grading
decisions without running the submissions again.

```sh
"$PY" -B -m model.nano34.prepare
"$PY" -B -m model.nano34.train --smoke
"$PY" -B -m model.nano34.train --reproduce
"$PY" -B -m model.nano34.refit --reproduce
"$PY" -B -m model.nano34.recovery --calibrate
"$PY" -B -m evals.nano34_report --recount
"$PY" -B -m evals.nano34_recovery_report --recount
"$PY" -B -m evals.nano34_diagnostic
"$PY" -B -m evals.nano34_recovery_diagnostic
"$PY" -B -m unittest discover -q -p 'test_nano34*.py'
```

The original run evaluated [language development](../../evals/nano34_development.py)
and [coding development](../../evals/nano34_code_dev.py) before the
[prior exercises](../../evals/nano34_tasks.py), [public and historical replay](../../evals/nano34_replay.py)
and [independent reading comparison](../../evals/nano34_reading.py).
First responses and model files stay under `local/nano/experiment34`.
Only source, manifests and aggregate evidence belong in Git. Keep
both local fits and the previous controls for a full recount. The
second comparison verifies the first comparison's identities before
reusing the sealed 3.3 and external model responses.
