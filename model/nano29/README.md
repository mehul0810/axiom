# Axiom Nano 2.9

This is a local standalone generator experiment. See the [predeclared gates](PLAN.md)
and [results](RESULTS.md). The [training probes](PROBES.md) cover model size,
tokenization and the two supervised runs. The installed CLI, hosted services
and chat defaults are unchanged.

## Run the follow-up locally

Use the existing environment and private weights on the Apple Silicon training Mac.
A clone contains source, aggregate evidence and fingerprints. It does not contain
model weights, books, answer logs or benchmark caches.

```sh
export PYTHONPATH=src
PY=local/qwen-env/bin/python
"$PY" -B -m model.nano29.separate --check
"$PY" -B -m model.nano29.separate --max-tokens 32 --ask "Give the opposite of north in one word."
"$PY" -B -m model.nano29.separate --max-tokens 32 --complete "Near the bridge, the river"
```

Small research models can return incorrect, partial, repetitive or empty responses.
Keep generated code as text. Only the existing isolated grading harness should
execute benchmark submissions.

## Follow-up with separate language and instruction outputs

The [initial candidate](#initial-model) failed retention. Use the
[follow-up](FOLLOWUP.md) to examine the protected path. Both output modes
use the same 65,389,057-parameter trunk and vocabulary. With the two
4,547,840-parameter output blocks, it has 74,484,737 parameters in all.
Only one additional block participates per mode. The 2.8 weights stay in place.

- `--complete` uses a dedicated language block, reconstructed with the same
  seed, optimizer and single pass on approved paragraphs. The original
  training run did not save that intermediate checkpoint. This second run
  adds no new training material. The [development check](separate.json)
  measures prediction of ordinary prose.
- `--ask` uses the initial answer block only to decide when to stop. It can
  shorten a 2.8 answer after at least one token. It cannot substitute
  words or add new ones. A stop requires end probability above 0.95,
  a confidence advantage above 0.55 and fewer than three inherited tokens
  with strictly higher probability than EOS. A prior stop is always kept.
  This constraint can still truncate a correct response on a future task.
  The [comparison worker](../../evals/nano29_stop_worker.py) checks each
  generated token against the inherited model in the same context.

## Initial model

Use `python -m model.nano29` only to reproduce the failed initial trial.
Its answer limit is 1 through 384 tokens. The frozen 2.8 standalone
language weights supply 12 causal layers and a tied
16,384-token embedding. A new residual attention and feed-forward layer consumes
the normalized final states and uses the same vocabulary projection. There is
no external model, rule-based answer, numerical executor, retrieval or integrated
reader in this path. The earlier checkpoint stays in place. Only one selected
extra layer is saved.

For each token, compare the highest softmax probability with and without the
extra layer. Use the updated distribution if both agree on the next token or
if the new peak exceeds the old peak by the selected margin. Confidence is
a selection heuristic, not a correctness guarantee. A margin of -2 always takes
the new distribution. A margin of 1 preserves greedy decisions. The GPU checks
compare cached generation with full decoding across the original Recall stride.

The [shared training loop](../nano_lab/curriculum.py) counts actual loss
targets, including EOS and excluding prompts and padding. Each example has
its own context. Train on complete paragraphs, then comprehension, then code.
Reset AdamW for each of two arithmetic arms with the same starting weights,
order, rehearsal and answer loss. The second adds three training-only classifiers
for the first operation and its source operand indices. An extraction question
supervises just the copied index. No classifier or gold program enters inference.
Selection uses [development data only](train.py), comparing every arm and
margin on the same 282 development answers, 864 earlier development checks
and 260 code examples. Correct sequences must include EOS.

## Data and limits

- [Pinned editions](sources.json) from [Standard Ebooks](https://standardebooks.org/about)
  have source revision and extracted text digests. The importer requires both
  US public-domain and CC0 declarations in the edition metadata. It reads body
  paragraphs only. From 33,693 candidate paragraphs in 19 books, 3,485 were
  admitted for training. Two authors contributed 520 development paragraphs.
  Two others contributed 331 test paragraphs. Authors do not cross those splits.
- Reject incomplete or repetitive prose, high-risk wording, failed token
  round trips, protected matches and shared 12-word spans across documents.
  Reviewers sampled five paragraphs per training title before and after tightening
  the filter. Historical bias can survive. Literary English dominates. This is
  neither a general web corpus nor a full human review of every paragraph.
  Earlier pretraining or external models may have seen the original books.
- [Programming lessons](programs.py) use original functions, independent
  references and failing counterexamples for fixes. Reserve eight of 48
  algorithms, including two repair families. Screen again for overlap.
  Accepted training examples include 1,211 traces, 39 implementations and seven
  repairs. This small set emphasizes execution and cannot establish broad
  code generation ability.
- Reuse verified earlier comprehension, numerical and retention lessons.
  Each answer is screened against protected material. Recompute the arithmetic
  and check intermediate operations. Retain 5,662 language turns, 9,156 extraction
  and calculation turns, 2,048 reversible arithmetic drills and 2,876 rehearsal
  turns. See the [split and target counts](data.json). These are examples
  in this run, not a claim that all tokens are new in the model lineage.

## Comparisons and reproduction

Independent reviewers checked two new 80-question packets before they were
[sealed](../../evals/nano29_samples.json). Historical controls include 143 public
examples, 360 earlier questions and 2,176 teacher-forced answer sequences.
No response from any comparator was used to fit Axiom. Use first responses,
ordinary model-specific formatting, greedy decoding, total context 2,048,
answer cap 384, no retries and no thinking for raw Qwen. The two base checkpoints
[are pinned here](../../evals/nano29_peers.json). Supply their five listed files
at the specified revisions under `local/nano-peers/<model-key>/`.
[Plain base completions](../../evals/nano29_peers.py) can contain a correct
answer plus extra text. Strict exact match will reject that response.
These are local task-completion results under one protocol.

Read-only checks on the original machine after a complete run:

```sh
"$PY" -B -m model.nano29.check --frozen
"$PY" -B -m evals.nano29_followup
"$PY" -B -m evals.nano29_followup --comprehension
"$PY" -B -m unittest -q test_nano29_training test_nano29_programs test_nano29_scores test_nano29_peers test_unseen29 test_nano_scale test_nano_tokenizer_study
```

For a new independent experiment use fresh output locations and fresh assessment
packets. Preserve existing write-once records. Collect the public
[peer records](../../evals/nano29_refs.py) first. That command initializes the
private response directory needed by the baseline collector. Pin the
[books](books.py) and [controls](../../evals/nano29_controls.py),
[prepare](prepare.py) the curriculum, run the [tokenizer study](../nano_lab/tokenizer_study.py)
and [scale probe](../nano_lab/scale.py), [smoke test](check.py), [train](train.py)
and [freeze](freeze.py). Then [collect](../../evals/nano29_collect.py) first
answers and run [grading](../../evals/nano29.py) with `--grade` once.
Subsequent recounts reuse verified sandbox verdicts. The follow-up
rechecks the original scores first. It also requires the archived initial
follow-up scoring source in `local/nano/experiment29/initial-followup.py`
beside the other private evidence. The first scoring pass saved its full
report, then failed when printing a combined public summary. The corrected
recount validates the original report byte digest, graders, response
prefixes, likelihoods, retention records and per-question code verdicts
before printing totals. The installed model is independent of these commands.

## Distillation decision

For future work, [Mistral 7B Instruct v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3)
lists Apache 2.0. [OLMo 2 7B Instruct](https://huggingface.co/allenai/OLMo-2-1124-7B-Instruct)
also flags additional terms on third-party outputs in its training mix.
Review the exact revision, upstream terms, data provenance and intended rights
before a separate teacher experiment. If authorized, compare teacher-generated
paraphrases of original training tasks against human wording at matched
target budgets. Independently verify labels. Keep all comparator outputs
out of this pipeline. This run used no distillation or new quantization.
