# Axiom Nano 1.7

This is an opt-in local experiment in language comprehension. See the
[results](RESULTS.md) for the independent evaluation and public benchmark
diagnosis. The default Nano model, chat, and all earlier checkpoints stay
unchanged. Qwen is an evaluation control only.

## Run

```sh
./axiom nano --version 1.7 --check
./axiom nano --version 1.7 'Kim has 12 coins. She buys 4 coins and sells 3 coins. How many coins remain?'
./axiom nano --version 1.7-fixed --check
./axiom nano --version 1.7-bridge --check
./axiom nano --version 1.6 --check
```

The version 1.7 command uses the development-selected adaptive weights,
also available as 1.7-rsi. The fixed option selects uniform practice.
The experimental 1.7-bridge and 1.7-bridge-fixed options require both
the 1.7 installation and the additional local 1.4 head extract. The
package digest covers both. Use 1.6 explicitly for the prior model.

## What was trained

- The [semantic reader](semantic.py) learns phrase roles and ranks
  evidence paths with an averaged perceptron. It uses a bounded graph
  for transfers, movement, state history and linked facts. The
  [generator](semantics_data.py) makes answer-changing pairs, reads
  the printed clauses back into an inventory and a relation graph, and
  checks that each step has exactly one result. The checker shares a
  hand-authored vocabulary and relation schema with the renderer. It
  verifies consistency under those meanings, and cannot guarantee every
  paraphrase is natural or unambiguous.
- The [event reader](events.py) learns signed lexical and subword
  features. Contrastive updates exclude features shared by both opposing
  events. Actor assignment, group boundaries, abstention and the
  [polar question rules](polar.py) are constrained decoding logic.
  The frozen decimal cells from 1.6 compute bounded stock changes.
  Unrecognized actors, pronoun shifts, temporal clauses and mixed
  quantities remain difficult.
- For [verified recursive self-improvement](train.py), each round scores
  fresh probes with the current event reader. The adaptive arm ranks
  failures and then weak margins, generates different contexts for the
  chosen contrasts and learns only from labels verified by
  [a separate unit ledger](practice.py) and the decimal decoder.
  Probe adverbs are reserved and probe labels never update weights.
  There are no online updates or model-written training labels.
- [The recovery experiment](../nano17_bridge/PLAN.md) also tests
  [open predicate matching](../nano17_bridge/path.py) and a frozen
  neural span selector extracted from 1.4. It only considers short
  nonnumeric WH questions after previous structured decisions defer.
  The first-token scores protect confident or plausible copy responses
  from the original generator. This heuristic offers no general guarantee
  against forgetting. No weights change during recovery.

## Reproduce

Use the verified local checkpoints, data, Apple Silicon environments and
private evaluation cache described in [Nano 1.6](../nano16/README.md).
No checkpoint, generated training text or raw model completion is stored
in Git. Installed packages and completed private reports are write-once.
For a clean reproduction use a separate local output directory or
checkout with the prerequisite inputs. Training is CPU-only. Evaluation
uses MLX on Apple Silicon, plus the existing sandbox for code grading.

```sh
export PYTHONPATH=src
PY=local/qwen-env/bin/python
"$PY" -B -m model.nano17.export
"$PY" -B -m model.nano17_bridge.export
"$PY" -B -m unittest discover -s . -p 'test_nano17*.py' -q
```

[Export](export.py) repeats training and compares metadata and serialized
weights before installing. It rejects altered [candidate](candidate.json)
identities. [The extra head](../nano17_bridge/export.py) is extracted
from a separately verified 1.4 checkpoint.

To audit the original runs on the machine that holds the private reports,
use the following commands.

```sh
"$PY" -B -m evals.nano17 assess
"$PY" -B -m evals.nano17_bridge assess
"$PY" -B -m evals.nano17_inventory
"$PY" -B -m evals.nano17_public --weights --report local/public/nano17-expanded.json --sha256 6c17b5202f32f0d335e67d67e2812bec190fb37b15853038e807e06722eee169
```

The [first runner](../../evals/nano17.py) uses the first 1.6 controls
and the [new controls](../../evals/nano17_controls.py). The
[recovery runner](../../evals/nano17_bridge.py) takes separate
[controls](../../evals/nano17_bridge_controls.py) and checks the
correct 1.7 fallback policy per response. Both replay the earlier
[1,792 familiar turns](../../evals/nano17_retention.py) against 1.6.
The original report digests include timings. A new evaluation requires
its own control and result manifests. Never replace the original runs
or compare latency across arms that share computation.
