# Axiom Nano 2.5

[Results and recommendation](RESULTS.md) · [Plan before fitting](PLAN.md)

Nano 2.5 has two local research paths. The integrated preview adds a
trained extractive reader to the [2.4 preservation variant](../nano24/RECOVERY.md).
The standalone command runs the selected update to the language model.
Neither changed the installed CLI or the previous model files.

## Try the local checkpoints

Use the existing Apple Silicon environment, original verified models and
private experiment files. Checkpoints and per-request outputs stay in
the ignored local directory. A clean clone only contains the sources,
digests, test definitions and aggregate results.

```sh
export PYTHONPATH=src
PY=local/qwen-env/bin/python
"$PY" -B -m model.nano25 --check
"$PY" -B -m model.nano25 'Pia packed a blue scarf. Mina packed a red scarf. What color was the scarf Mina packed? Answer only.'
"$PY" -B -m model.nano25 --raw 'Pia packed a blue scarf. Mina packed a red scarf. What color was the scarf Mina packed? Answer only.'
```

The default limit is 384 output tokens. The integrated path may use
some of this budget to draft an answer before proposing a replacement.
The retained path may already have scored a candidate with the older
2.4 model. The new reader leaves earlier replacements and direct
answers intact. Treat generated code as untrusted.

## Data and training

Separate agents authored the [training passage families](passages.py),
[development passages](development.py) and [new tasks](../../evals/unseen25.py).
They used different genres for each. The independent [review](review.json)
covered a rendered pair from each template and six additional examples
with reinstated details. Corrections included ambiguous roles, agreement
and unrealistic substitutions. The 4,032 examples are synthetic variations
on 48 reviewed templates, including swapped facts. They represent 2,016
distinct passages. There are 672 examples per genre across work emails,
household notes, library notices, event logistics, classroom announcements
and repair tickets. All 84 missing answers come from withholding a last
detail in six templates. General abstention remains unverified.

Before fitting, the overlap screen flagged a shared answer instruction
in the original version of the new reading set. The independent author
rewrote that instruction. The final prompts passed normalized, numeric
pattern and 12-word checks against the reserved material and prior 2.4
data. [Preparation](prepare.py) held out 60 separate reading questions
and 640 earlier rehearsal examples, screened out 324 rehearsal rows in
pairs and kept 2,876 earlier examples. It also checked distinct paired
answers, prompt uniqueness, literal targets and token round trips.

The [two runs](train.py) start from the 65,389,057-parameter Axiom
generator retained in 2.3. Qwen had no role in training. Every run used
the same 6,908 examples in the same order for two epochs, 432 steps with
batches up to 32 and 139,418 supervised answer tokens including end
markers. Each pass contained 523,417 tokens including the prompts.
On new lessons the objective was next-token cross-entropy. On rehearsal
tokens it used 0.25 times that loss plus four times the KL divergence
from the frozen parent distribution to the updated distribution.
Both methods used AdamW, gradient clipping at 1 and FP16 computation
with FP32 parameter storage on a 32 GiB M1 Max with MLX 0.33.0.

* The rank-16 adapter changed the attention output and feed-forward
  output projections of the final six blocks. The adapter was folded
  into 12 matrices for inference. Peak learning rate was 0.0007.
* The full update changed all 80 tensors. Peak learning rate was 0.000055.

The [reader](reader.py) separately learns 71 weights with regularized
conditional log loss over candidate phrases and a null option. It uses
question overlap, context, word forms and boundary features. Its author
had training and development access only. A reader proposal must be a
literal substring. The [runtime](runtime.py) preserves prior direct
answers, terminated answers already found in the prompt and numeric
drafts, and requires room for both outputs and their end markers.
This can prevent useful corrections. The reader cannot solve open-ended
writing, programming or arbitrary inference.

## Verification

```sh
export PYTHONPATH=src
PY=local/qwen-env/bin/python
AXIOM_TEST_NANO25_MLX=1 "$PY" -B -m unittest discover -p 'test_nano25*.py' -q
"$PY" -B -m evals.nano25_raw recount
"$PY" -B -m evals.nano25_recount
"$PY" -B -m evals.nano25_coverage
"$PY" -B -m evals.nano25_check recount
"$PY" -B -m evals.nano25_format recount
```

The recount commands use the sealed local responses and saved code
verdicts. They require the original environment. Use separate paths for
future runs to preserve all first decisions. The collection sequence
was `evals.nano25_controls`, `model.nano25.prepare`, `model.nano25.train`
and `model.nano25.fit_reader`. The candidate record contains the result
of `model.nano25.runtime.identity()`. The two evaluations each have
separate collection and grading stages. The raw comparison uses
`evals.nano25_raw collect` and `evals.nano25_raw grade`. The integrated
comparison uses `evals.nano25_collect` and `evals.nano25 grade`.
Do not repeat collection or grading on the same data.

The frozen first evaluator wrote the original report, then failed its
final comparison because Python tuples load from JSON as lists. Use
`evals.nano25_recount` above for verification. It checks the individual
lost IDs and compares the entire report with the original, without
changing the pinned evaluator. The two final commands recount the
separate reading check and the repeat with explicit formatting.

## Explicit extraction

For one detail supplied in a short passage, try the same frozen reader
directly using the CPU. An abstention produces exit status 1 and a
message on stderr. It can also return an unrelated phrase when the
requested fact is missing. Validate its answer against the source.

```sh
PYTHONPATH=src local/qwen-env/bin/python -B -m model.nano25.extract 'Lina packed a purple scarf and a green jacket for the trip. What color was the scarf?'
```
