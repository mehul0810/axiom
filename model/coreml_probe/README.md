# Axiom feed-forward block on Core ML

**Keep the existing chat backend.** On this 32 GiB Apple M1 Max running macOS
27.0.1, allowing Neural Engine execution changed the 256-position median by
about 0.011 ms. The smaller inputs showed no consistent improvement. These
measurements cover one isolated layer from the [65M scratch pilot](../pilot_training/README.md).
They do not estimate complete decoder throughput or Qwen chat latency.

| Positions | CPU median / p95 ms | CPU + NE eligible median / p95 ms | CPU vs FP32 | Eligible vs FP32 | Eligible vs CPU |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.1981 / 0.2236 | 0.1970 / 0.2093 | 0.664% | 0.664% | 0% |
| 32 | 0.2251 / 0.2871 | 0.2277 / 0.2950 | 0.560% | 0.560% | 0% |
| 256 | 0.8877 / 1.4840 | 0.8764 / 1.3503 | 0.550% | 0.420% | 0.691% |

The public Core ML compute plan preferred CPU for all reported operations at
1 and 32 positions. At 256 positions, the eligible plan preferred Neural Engine
for three convolutions, SiLU and multiplication, and CPU for two casts.
A plan expresses preferences. This probe does not trace runtime dispatch,
measure energy or show that the Neural Engine executed those operations.

## Method

The probe verifies the local pilot checkpoint digest and reads the first
layer's trained gate and down projections. It converts SwiGLU to an FP16
ML Program using 1×1 convolutions. Both policies use the same compiled graph
for a given shape. Four seeded, RMS-normalized synthetic FP32 feature arrays
per shape stand in for decoder activations. The only weights used are from
the local Axiom pilot. The probe reads no chats and downloads nothing.

The first four untimed predictions per policy provide warmup and parity
samples. The last three columns report the largest per-input relative L2
error. Every comparison must be finite and at most 1%. This test does not
verify output-token choices. The 32 timed predictions per policy alternate
which policy goes first after each four-input cycle. Timings include Python
prediction and output copy. They exclude compilation, loading and input
preparation. The short run is sensitive to host load. The [raw report](results.json)
includes latency samples, plan preferences, input hashes and errors.

## Reproduce

Use the local macOS Core ML environment (coremltools 9.0 and NumPy 2.4.6)
and Xcode developer tools. Run at the repository root with a fresh output path.
The generated model packages and compiled graphs use temporary directories.

```sh
PY=../../work/lang10/convert/bin/python
"$PY" -B -m unittest discover -s model/coreml_probe -v
VECLIB_MAXIMUM_THREADS=2 "$PY" -B model/coreml_probe/probe.py --output local/coreml-repeat.json
```

The probe exits unsuccessfully on a parity failure and saves the diagnostics.
It does not install a backend or change chat, power or scheduling settings.
