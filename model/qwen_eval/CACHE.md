# Qwen3.5 session cache measurements

Run from the repository root with the pinned local model and Metal available. Use a new output name and keep other GPU work idle.

```sh
set -C
local/qwen-env/bin/python -B model/qwen_eval/cache_benchmark.py > local/cache-trial.json
```

The experiment uses one loaded model and a fresh conversation for each trial. Both turns have a 16-token cap. The first asks for Ash after 1,000 copies of `elm `. The follow-up asks for one tree name. With the installed template these produce 1,017 and 1,034 input tokens. The cached follow-up reuses 1,010. The generated token IDs were [50981, 248046] and [82875, 248046] including the stop token.

Each prefill step size gets one uncached and one cached warmup. Then six trials run in the order off, on, on, off, off, on. Time to first token (TTFT) starts before prompt preparation and ends on the first returned generation event. Total time includes device synchronization and cache commit, excluding printing and history assembly. Peak is the maximum MLX allocation within that turn. Active is MLX usage after synchronization with response objects still live. Both include the loaded model. Neither measures process RSS or total system RAM.

The test measures one favorable long-prefix case. Storing a snapshot adds first-turn work and retains memory. Exact token matches on these inputs cannot establish numerical equivalence on all inputs.

## Initial run

The original inline Python command ran before the standalone benchmark and optional-template fallback existed. Its output was captured from Terminal and transcribed below. No timing samples have been dropped or replaced. Warmup timings were not printed. Times are milliseconds, rounded to two decimals before aggregation. Memory columns are bytes.

The checkout was based on `0630c266e5ce6841e6a6b9ffa2d607a99fd1ff2c` with local changes. The run used `prepare_prompt` unchanged from that base and the uncommitted cache helper. SHA-256 values checked after the run, before the fallback edit, were `10f613f3f89a4b62d822dfe705abab226159e16b46e2f47ca341391441cdee64` for axiom_cache.py and `9d5716d756307ebb2e09003079201cc111a6d597d2d5384c12e8436484ac20b2` for speed.py. The original run did not capture a complete source manifest. Model verification used the existing qwen35-4b pin at revision `0e7ffd5c629ef7719d4cbc04069232580bfa9d9c` with snapshot digest `8712dfed9726b61d1f270fe6da284ccadc76dc8bdfce02ea2ba40a13a4133831`. The local environment checked after this run was Python 3.11.17, MLX 0.33.0, MLX-LM 0.32.2, Transformers 5.27.1 and tokenizers 0.23.3 on Darwin arm64.

```csv
step,cache,first_ttft,first_total,first_peak,first_active,next_ttft,next_total,next_peak,next_active
2048,off,1424.53,1448.66,3603223142,2368544266,1441.29,1466.41,3631571566,2368544266
2048,on,1454.80,1476.03,3609494112,2453937674,99.57,116.40,2610996213,2462064138
2048,on,1452.31,1473.90,3609526880,2453642762,99.80,116.59,2611046421,2461867530
2048,off,1396.25,1421.17,3603223142,2368544266,1442.55,1467.34,3631571566,2368577034
2048,off,1408.72,1435.87,3603206758,2368544266,1442.83,1467.33,3631571566,2368560650
2048,on,1424.67,1446.29,3609526880,2454003210,101.00,117.95,2611061749,2462031370
128,off,1511.45,1535.05,2873618674,2368544266,1532.89,1553.91,2876949738,2368560650
128,on,1529.78,1551.14,2873633010,2453626378,100.07,116.84,2610865237,2461851146
128,on,1534.78,1556.73,2873616626,2453626378,100.29,117.14,2610865237,2461867530
128,off,1524.55,1552.32,2873618674,2368544266,1559.11,1581.22,2876931306,2368560650
128,off,1850.47,1886.23,2873618674,2368544266,1653.12,1675.34,2876933354,2368544266
128,on,1609.99,1632.95,2873633010,2453626378,103.06,120.00,2610865237,2461818378
```

## Standalone rerun

The [standalone script](cache_benchmark.py) repeats that procedure with checks for model integrity, prefix reuse, stop status and identical sampled IDs across cache modes. The [rerun trace](cache-rerun.json) includes warmups, all trials, versions, source hashes and hardware. Its SHA-256 is `bc1e111d0ec37c8a60797e7c63d6933cd101d4b3d64558af22c549160b325a90`. All sampled IDs and prompt lengths matched the initial run. The machine was an Apple M1 Max, macOS 27.0.1, using MLX on Metal.

Each cell below shows uncached → cached. Times are medians of three trials per mode in milliseconds. Memory is maximum follow-up MLX peak in decimal GB.

| Run | Step | First TTFT | Follow-up TTFT | Follow-up total | Follow-up peak GB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial | 2048 | 1408.72 → 1452.31 | 1442.55 → 99.80 | 1467.33 → 116.59 | 3.632 → 2.611 |
| Rerun | 2048 | 3750.59 → 4018.67 | 3902.85 → 357.83 | 3961.88 → 412.45 | 3.632 → 2.611 |
| Initial | 128 | 1524.55 → 1534.78 | 1559.11 → 100.29 | 1581.22 → 117.14 | 2.877 → 2.611 |
| Rerun | 128 | 1507.27 → 1522.49 | 1528.32 → 98.84 | 1549.87 → 115.64 | 2.877 → 2.611 |

The rerun’s 2,048-step trials were substantially slower in both modes. The test did not isolate the cause or control thermal state and other system load. Avoid inferring a guaranteed latency or ranking chunk sizes from these runs. Within every group, the cached follow-up arrived sooner, the first prompt was slower and peak follow-up allocation was lower. Maximum active MLX memory after the follow-up was roughly 93 MB higher with the snapshot retained.
