# Axiom 5.0 local inference comparison

The main gain was in the shared daemon. On this Mac, reusing 1,371 of 1,420
prompt tokens cut median time for a complete two-turn exchange by 44% on
4B and 45% on 9B. Local chat already reused prompts. Its follow-up times
were almost unchanged. Direct cached MLX was slightly quicker on the
follow-up than Axiom. This experiment measures prompt processing and
generation together. It establishes no increase in raw decoding speed.

## Measurements

Apple M1 Max, 32-core GPU, 32 GiB unified memory, macOS 27.0.1, MLX 0.33.0,
MLX-LM 0.32.2, Transformers 5.27.1. The Qwen3.5 4-bit revisions were
`0e7ffd5c629ef7719d4cbc04069232580bfa9d9c` (4B) and
`8b2b98c00a6b4d291155e4890773ca8f769aee53` (9B). Previous Axiom means
[eb57082](https://github.com/mehul0810/axiom/commit/eb5708288477ec7da55e7e7428a223b773ba8281).

Inventory exchange, 1,391 tokens then 1,420 tokens. All times are medians
of three runs in milliseconds. Pair is the median of the two-turn totals.
TTFT is time to first token of the follow-up. Peaks are MLX allocations
in GiB for each turn, excluding other process and macOS memory.

| Model | Runtime | First | Follow-up | Pair | TTFT | First peak | Follow-up peak |
|---|---|---:|---:|---:|---:|---:|---:|
| 4B | Previous daemon | 1,991 | 2,173 | 4,163 | 2,008 | 3.53 | 3.50 |
| 4B | Native MLX | 1,991 | 2,165 | 4,152 | 2,000 | 3.58 | 3.50 |
| 4B | Native MLX with cache | 2,027 | 280 | 2,309 | 126 | 3.56 | 2.52 |
| 4B | Axiom 5.0 daemon | 2,055 | 296 | 2,350 | 142 | 3.19 | 2.51 |
| 4B | Previous local chat | 2,028 | 298 | 2,336 | 144 | 3.56 | 2.51 |
| 4B | Axiom 5.0 local chat | 2,086 | 298 | 2,402 | 144 | 3.19 | 2.51 |
| 9B | Previous daemon | 3,777 | 4,101 | 7,884 | 3,778 | 6.05 | 6.05 |
| 9B | Native MLX | 3,752 | 4,309 | 8,061 | 3,989 | 6.05 | 6.08 |
| 9B | Native MLX with cache | 3,870 | 536 | 4,403 | 220 | 6.06 | 5.02 |
| 9B | Axiom 5.0 daemon | 3,827 | 550 | 4,371 | 243 | 5.52 | 5.01 |
| 9B | Previous local chat | 3,770 | 547 | 4,315 | 241 | 6.06 | 5.01 |
| 9B | Axiom 5.0 local chat | 3,673 | 548 | 4,220 | 242 | 5.52 | 5.01 |

The daemon trades some first-turn latency for lower peak memory. Keeping
a checkpoint after the follow-up costs about 97 MiB of active MLX memory
here. Native cached MLX consumes its saved prefix on the last turn. It
does not save a third-turn checkpoint. In the separate 18/37-token case,
the daemon bypassed caching. Previous and current median follow-ups were
148/148 ms (4B) and 256/251 ms (9B). Small differences may be noise.

## Method and replication

Run from the repository root after installing the two models. The script
verifies the snapshot and uses the cooperative inference slot. It loads
once, warms up, synchronizes, clears free allocator buffers and resets peak
statistics between turns. It runs three engines in rotating order, checks
the reference answers and fails on mismatched prompt hashes, output tokens,
answer text, finish reasons or missing inventory reuse. On the two pinned
revisions it also compares to [previous outputs](runtime_eb57082.json).

```sh
local/qwen-env/bin/python evals/runtime_bench.py qwen35-4b
local/qwen-env/bin/python evals/runtime_bench.py qwen35-9b
AXIOM_TEST_AGENT_GPU=1 AXIOM_TEST_CACHE_GPU=1 ./verify.sh
```

All engines used the same chat template, generated first reply, greedy
decoding, 1.08 repetition penalty with a 20-token context, and 48-token
limit. The starting prefill limit was 2,048. Axiom 5.0 used 512 for long
chat prompts. For the native cached control MLX generate_step built a prefix
with zero generated tokens. All cached paths kept the penalty window in
the suffix. Timing includes template encoding, prefill and generation.
It excludes load, verification, sockets, queuing and thread storage.

The historical daemon control used the original iter_generator from
eb57082 with the same resident model and tokenizer. The two supplemental
local chat runs used each revision's PromptCache.stream with commit after
each completed turn. They ran in separate processes from the three
rotated engines. All six paths matched on both tasks, for both models,
over all three repeats (144 turn observations, four distinct turns per
model). This is a focused regression check. It cannot establish equivalence
on arbitrary prompts or public benchmark performance.

The separate GPU agent test compares direct and cached action tokens for
a synthetic read and finish sequence. It never executes generated actions.
An early attempt to split a short action prompt changed a 4B JSON reply.
Agent checkpointing now preserves full MLX chunk boundaries, leaving short
actions intact. Long follow-ups reused 2,048 tokens on both models.
