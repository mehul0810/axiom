# Local dialogue and code experiment

This experiment starts from the pinned v2.4 decoder. It reuses the archived
`train24.objective`, role-aware targets, paired preference weight 0.85 and
AdamW learning rate 0.000008. Each block of 20 updates draws eight human,
five curated dialogue, five Python and two paired examples with replacement.
The original replay mixture used four human, six curated, four code and six
paired draws per 20 in expectation. Sample count and token count differ.

The original workspace supplies the v2.4 checkpoint, lang24 training and
development data, and the matching native governor bridge. None is bundled.
Use a compatible Apple Silicon Python 3.11 environment with the packages in
`model/v2.4/requirements.txt`. The following commands assume the original
workspace layout and start at the repository root. For a different layout,
supply your local paths to the same hash-pinned files.

## Verify first

```sh
py=../../work/bench/env/bin/python
base=../axiom24/foundation
data=../../work/lang24
bridge=../axiom13/native/Bridge.dylib
"$py" -B -m unittest discover -s model/experiment -v
"$py" -B model/experiment/dialogue.py --checkpoint "$base" --data "$data" \
  --bridge "$bridge" --run dialogue01
```

Without `--train` this reads hashes and checks the proposed output location.
The training command also checks sample structure, group disjointness and
the governor. It requires AC power, Metal availability, at least 4 GiB free
and healthy system pressure. The existing 7 GiB MLX allocation limit and
512 MiB cache limit apply. The governor checks between operations with a
60-second pressure wait and a 10-minute cooperative time limit. A limit
cannot interrupt an in-flight kernel. Stop with Ctrl-C. Interrupted training
has no resume state. Candidate export is atomic after final validation.

## Run explicitly and compare

```sh
"$py" -B model/experiment/dialogue.py --checkpoint "$base" --data "$data" \
  --bridge "$bridge" --run dialogue01 --steps 200 --train
"$py" -B model/v2.4/dialogue_eval.py --checkpoint "$base" --device cpu \
  --output local/dialogue01-baseline.json
"$py" -B model/v2.4/dialogue_eval.py --checkpoint local/dialogue01 --device cpu \
  --output local/dialogue01-candidate.json
```

Use a fresh run name and new evaluation files for another experiment.
The training command accepts 20 to 200 steps in multiples of 20. Its only
persistent output is a new decoder directory under the ignored repository
`local/`. The archived model, data and system settings remain untouched.
No chat logs, web services, background jobs or automatic promotion are used.

The `dialogue_code` object in the exported `meta.json` records the source
hashes, actual draw counts, seed, before and after metrics on the same 173
development rows, and resource measurements. The inherited `spec` and
`sft24` describe the parent. Check human, curated and code loss separately,
as well as both-correct groups out of 48. The frozen split was previously
used in development. Small samples and repeated curated examples limit the
strength of conclusions.

The two evaluation files contain greedy decoder-only outputs with identical
history and prompts. Compare each pair for usable detail, correct constraints,
valid code and appropriate uncertainty. These are smoke checks. Reserve a
separate unseen conversational test before adoption. Do not attach the old
grounding head to the candidate. It is bound to a different decoder digest.
