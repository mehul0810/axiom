# Dialogue and coding experiment

On the M1 Max with 32 GB memory and macOS 27.0.1, a 200-update experiment
started from v2.4 decoder SHA-256
`c480f70b9f918562a5f6d4acb00a4d016e7ef59b3a1899df23a31a2712dbeae6`.
The candidate decoder SHA-256 is
`779b5a03affd2273c3fd03767d17e745f1d1ddc178dae3a909a192186d874f81`.
The 2,048-token context was unchanged. Training used the pinned local lang24
data, the replay objective and the draw proportions documented in README.md.
The run recorded approximately 19 seconds and a 2,032 MiB MLX peak allocation.
These figures exclude other processes and are not full system resource usage.

The development set had already been used for earlier model decisions.
Loss is lower-is-better and is not a measure of generated response accuracy.

| Development metric | v2.4 | Candidate |
| --- | ---: | ---: |
| Python code loss | 0.7121 | 0.7199 |
| Curated dialogue loss | 3.7457 | 3.8037 |
| Human dialogue loss | 3.2739 | 3.2782 |
| Paired loss | 2.1304 | 1.9561 |
| Correct paired preferences | 49/96 | 50/96 |
| Both variants correct | 2/48 | 3/48 |

A fixed six-case decoder-only smoke check used the same supplied histories,
prompts, GPU device, greedy decoding and 96-token limit for both checkpoints.
Independent manual grading gave both 0/6. The checks cover a phone photography
constraint, a revised meeting day, a topic change, two Python tasks, and an
unanswerable question. The candidate still repeated an obsolete day, confused
a Python dictionary with bread, filtered even numbers instead of prices over
ten, and invented a tournament date. These six cases are now exposed and
are regression examples, not a fresh benchmark.

The candidate was not promoted. It has no matching grounding head, so the
decoder-only checks do not measure the earlier routed chat system. The small
and previously used development set, short update run, and limited smoke
cases cannot establish broad learning or generalization. Candidate weights
and full local outputs are kept under ignored `local/`.

## Hardware diagnostics

The decoder-only three-prompt diagnostic used the same v2.4 weights and
greedy settings on the M1 Max CPU and GPU. The generated replies were
identical. One sequential run is insufficient for a throughput or system
responsiveness comparison, and the Mac had 32 GB rather than 16 GB.

A separate GPU experiment compared the existing within-reply KV and recall-state caches with
recomputing the full prefix on every token. On one 20-token prompt and
32 generated tokens, six alternating warmed trials produced the same token
IDs and text. Median elapsed time was 0.0885 s cached and 0.1775 s with
recomputation, or 2.01 times as fast for this test. This compares two paths
within Axiom and includes prompt processing. It does not measure another
model, answer quality, cross-request caching, sustained performance or the
Neural Engine.

Reproduce with a new output filename:

```sh
../../work/bench/env/bin/python -B model/v2.4/cache_benchmark.py \
  --checkpoint ../axiom24/foundation --device gpu --output local/cache-test.json
```
