# Repository agent smoke tasks

Environment: local `mlx-community/Qwen3.5-4B-4bit` backend on the user's
Apple Silicon Mac, GPU selected. The CLI retained its 2,048-token context and
printed the existing thermal, low-power, system-load and MLX working-set
readings before each model step. During both successful runs, thermal state was
nominal, low-power mode was off, and MLX active memory was reported at 8.8% of
the recommended working set; prefill stayed at 2,048 tokens. These readings do
not measure total system memory. The hand-authored tasks are functional smoke
checks, not a coding benchmark.

| Fresh task | Files changed by Axiom | Test result |
| --- | --- | --- |
| Add and export `geometry.lerp(start, end, amount)`; preserve `clamp` | `geometry/core.py`, then `geometry/__init__.py` | `python3 -m unittest`: 2 passed after one repair. The first patch omitted the export; test output identified it. |
| Add and export `stats.median(values)` with odd/even behavior and empty-input error; preserve `mean` | `stats/core.py`, then `stats/__init__.py` | `python3 -m unittest`: 3 passed after one repair. The first patch omitted the export; test output identified it. |

The agent used the caller-supplied test command and made one repair attempt per
case. Both passed after that attempt. This does not establish broad coding
accuracy, system-wide memory isolation, Neural Engine use or behavior on other
projects. Tests execute with the user's normal permissions and are not sandboxed.
