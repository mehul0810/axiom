# Axiom Nano 1.0

A local research checkpoint for **short, checkable instructions**. This is a
separate model from the Axiom Reason application. It processes one user turn,
has no retrieval or adapters and cannot execute tools. Tool answers are text.
The chat, code and agent defaults are unchanged.

[Local evaluation](RESULTS.md) found no successful public or independent
cases. Keep this checkpoint for research.

## Use the local export

Run these commands from the repository root on Apple Silicon.

```sh
./axiom nano --check
./axiom nano 'Sam is taller than Ada. Ada is taller than Lee. Who is shortest? Answer only.'
./axiom nano 'Return only a JSON object for name=Ivy, count=8, item=pens. Keep key order. Use a number for count.'
```

The launcher uses `local/nano-env/bin/python`. Set `AXIOM_NANO_PYTHON` to an
absolute Python path to choose a different environment. The decoder verifies
the local export against its metadata, uses greedy decoding and stops at role
tokens. The default output cap is 96 tokens, configurable up to 384. Input
plus requested output must fit 2,048 tokens. Training used much shorter turns.
Expect errors on unfamiliar phrasing, longer context and open-ended questions.

## Reproduce from scratch

The weights and arrays stay in ignored local storage. For a fresh checkout
use Python 3.11, PHP and Node on PATH. No pretrained model download is needed.
The model architecture, byte BPE vocabulary and special tokens match the
archived Axiom 65M pilot. All 65,389,057 parameters start from seed 1001.
The network has 12 transformer blocks, width 640, 10 attention heads, five
key/value heads, tied embeddings and the original compressed recall layer.

```sh
python3.11 -m venv local/nano-env
local/nano-env/bin/python -m pip install -r model/nano/requirements.txt
local/nano-env/bin/python -B -m model.nano.data
local/nano-env/bin/python -B -m model.nano.train --stop 25
local/nano-env/bin/python -B -m model.nano.train
./axiom nano --check
./axiom nano --dev
```

The [generator](data.py) takes no external text, labels or model replies.
It constructs math, word problems, order relations, reading, list formatting,
typed JSON, tool encoding and code writing/tracing tasks. Code is limited to
integer expressions. The generator runs its own fixed snippets in Python,
PHP and Node and checks their output before writing the verification manifest.
It rejects duplicate normalized prompts across all splits and checks exact
tokenizer round trips and whole-turn fit. [Corpus hashes](corpus.json) pin
the arrays, task counts and interpreter checks. A failed build without a
matching manifest cannot train. Move an incomplete `local/nano/data` directory
aside before rebuilding. Never overwrite a completed run to start another.

Training makes one pass over 40,000 basic and 160,000 mixed examples.
There are 9,073,593 non-padding prediction targets including 2,449,132
assistant and end tokens. Prompt targets have weight 0.25, answers 1 and
BOS/padding 0. Turns share a causal 128-position training window with role
boundaries. AdamW uses FP32 master weights, FP16 computation, clipping at
1 and cosine decay after warmup. The batch size is 16 windows. The final
partial batch is included. Repeating templates to hit a token target would
overstate the diversity of this corpus.

Training checks a fixed 64-window development sample at step 0, 25, every
250 updates and at completion. It saves model and optimizer state in
`local/nano/states` and retains the preceding save. Rerun the training
command after interruption to restore the newest intact matching checkpoint.
The final model is exported once under `local/nano/1.0`. Checkpoints bind
the training source, data manifest and MLX version. Preserve the same
checkout for recovery. Bitwise identity across hardware is unverified.

## Evaluation

`--dev` scores exact standalone replies for 1,024 held-out prompts generated
with familiar templates. Some queries vary only in phrasing. Use separate
[public and transfer comparisons](../../evals/PUBLIC.md) to assess generalization.
Those require the original local pilots and the external Qwen reference.
Once the public datasets are prepared, run the exclusion audit and comparisons.

```sh
local/nano-env/bin/python -B -m model.nano.audit
NANO_SHA256=$(./axiom nano --check | awk '{print $NF}')
./axiom bench --public --expanded --nano "$NANO_SHA256" --output local/public/nano-expanded.json
./axiom bench --public --transfer --nano "$NANO_SHA256" --output local/public/nano-transfer.json
```

The audit compares normalized full prompts against hashes of all generated
prompts. It cannot exclude semantic similarity. Public results are adapted
subsets. Preserve the original 21-case slice separately from the 49 additions.
Use fresh independent cases for the next training iteration.
