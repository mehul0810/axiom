# Diverse training comparison

A new 1,200-update candidate was trained from the unchanged v2.4 decoder.
The training pool contains 4,546 records across human conversations,
everyday exchanges, other dialogue, assertion-linked Python examples and
earlier authored and paired examples. It is a wider replay of existing local
data. Historical exposure is likely. The context limit stays at 2,048 tokens.
See [dataset preparation](../diverse/README.md) for source and split limits.

The first run used 160 additional syntax-only coding rows. A separate audit
found truncated prompts among these rows. The second run removed all 160,
kept the 283-row development set unchanged and started again from v2.4. The
second candidate was chosen for the fresh comparison on data quality grounds
before its evaluation responses were generated.

## Fixed decoder comparison

The packet and rubric were frozen before the baseline run. The candidate and
v2.4 then used the same 24 questions, supplied histories, GPU, greedy decoding,
seed and token cap. The raw decoder was tested without the earlier chat router,
retrieval or a grounding head. The case-specific manual grades and reasons are
in [comparison.json](comparison.json).

| Score | v2.4 | Clean candidate |
| --- | ---: | ---: |
| Dialogue | 0/12 | 0/12 |
| Coding | 0/12 | 0/12 |
| Both members of paired controls | 0/2 | 0/2 |
| Total | 0/24 | 0/24 |

There were no score changes across the 24 cases. Candidate replies included
an obsolete direction after a correction and a Python function that refers
to an undefined variable and returns a comparison instead of a count. The small, task-focused diagnostic cannot establish broad model
equivalence. No model-generated code was executed.

The prompts were independently authored for this comparison. An exact
normalized user-turn check found no matches in the prepared training split.
Near duplicates and exposure in earlier training were not comprehensively
excluded. These cases are now exposed and should serve only as regression tests.

The baseline and candidate also ran through the evaluation entry point in
Terminal.app on a 32 GB M1 Max running macOS 27.0.1. The baseline Terminal
answers matched the earlier frozen answers. The candidate's 24 response times
totaled 2.87 seconds and v2.4's totaled 4.37 seconds; these are single runs
with different output lengths and do not establish a throughput difference.
Peak process RSS was about 349 MB in each run. It is not total system memory.

## Development losses

Loss is lower-is-better. This replay set was used in previous development
and is not an independent generalization test.

| Category | v2.4 | Clean candidate |
| --- | ---: | ---: |
| Code | 0.7121 | 0.7244 |
| Human | 3.2644 | 3.2805 |
| Everyday | 2.4415 | 2.3996 |
| Dialogue | 2.6945 | 2.7281 |
| Authored | 3.6924 | 3.7171 |
| Paired | 2.1304 | 1.7581 |
| Correct paired preferences | 49/96 | 50/96 |
| Both variants correct | 2/48 | 2/48 |

The clean run recorded 100.5 seconds and approximately 2,032 MiB peak MLX
allocation. Those figures include validation and exclude the rest of the
system. The candidate was not promoted. Its checksum is
`12b785cc4c83e856604696769993f9ae95e5fe9eea33bc44a38bd961e85e03fb`
and it remains under ignored local storage. The matching parent is
`c480f70b9f918562a5f6d4acb00a4d016e7ef59b3a1899df23a31a2712dbeae6`.
No grounding head was trained for the candidate.

## Reproduce

Prepare the checked dataset using the commands in [dataset preparation](../diverse/README.md).
From the repository root, use its manifest SHA-256 with the verified local
checkpoint, data and native governor:

```sh
../../work/bench/env/bin/python -B model/experiment/diverse_train.py \
  --checkpoint ../axiom24/foundation --data local/diverse03 \
  --bridge ../axiom13/native/Bridge.dylib \
  --manifest-sha256 c71eccab50337f1a7769450dcadf26f60e7c1f444281f0988f8e19b4fccb39aa \
  --run a-new-run --steps 1200 --train
```

The command requires AC power, available Metal and healthy memory pressure.
Use distinct output paths for the comparison:

```sh
../../work/bench/env/bin/python -B model/evaluation/run.py \
  --checkpoint ../axiom24/foundation --device gpu --output local/base-new.json
../../work/bench/env/bin/python -B model/evaluation/run.py \
  --checkpoint local/a-new-run --device gpu --output local/candidate-new.json
```

Results require manual grading against the frozen rubric.
