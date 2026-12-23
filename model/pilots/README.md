# Axiom decoder width pilots

From the repo root, use the environment with the [archived dependencies](../v2.4/requirements.txt). Each invocation is a separate process. The first two commands only materialize local source files and config. No existing weights are read.

```sh
python -B model/pilots/variant.py 65m
python -B model/pilots/variant.py 156m
python -B model/pilots/test_variant.py
python -B model/pilots/diagnostic.py 65m
python -B model/pilots/diagnostic.py 156m
```

The runtime copies pinned sources from model/v2.4 into local/pilot-variants under the selected size. Each uses 12 layers, 64-wide attention heads, two queries per KV head, shared input/output embeddings and a 128-wide recall module after layer six. The vocabulary has 16,384 entries. The model source and tokenizer stay byte-identical. A modified directory fails verification and must be set aside before rebuilding. Use one size per interpreter because the archived decoder imports configuration once. Import `variant.activate(size)` before importing any archived modules. Use `variant.hashes(size)` for checkpoint `spec.hashes`. The prepared runtime's infer.py supports compatible model-only exports. The archived train.py and train24.py are dependencies only. Their main paths refer to prior experiments.

## CPU sanity checks

On a 32 GiB Apple M1 Max, each diagnostic started from seed 2601, evaluated a 2,048-token prefill, rejected token 2,049 and compared cached and full FP16 logits across a recall boundary. A future-token perturbation caused zero earlier-logit drift. All gradient tensors had finite maximum magnitudes. Embedding, first attention, recall output, recall query and final feed-forward gradients were nonzero. Each diagnostic ran three AdamW updates on one repeated sequence. The temporary checkpoint was then reloaded using the raw inference loader and removed.

| Width | Parameters | Maximum cached difference | Initial → final training loss | Reloaded logit difference | Peak MLX bytes |
|---|---:|---:|---:|---:|---:|
| 640 | 65,389,057 | 0.00293 | 9.905 → 6.647 | 0 | 1,540,252,752 |
| 1,024 | 156,526,849 | 0.00391 | 9.976 → 4.666 | 0 | 3,760,114,432 |

These runs verify basic optimization and checkpoint compatibility. They do not measure generalization, training throughput or full-run memory. MLX on this Mac required local access to Metal even with CPU selected.
