# `model/` Directory Guide

`main` keeps the standalone Nano model and backend verification package under `model/`:

| Directory | Purpose |
| --- | --- |
| [`nano/`](nano/README.md) | Standalone Axiom Nano 1.0 model, verified data generator, trainer and inference command. |
| [`nano11/`](nano11/README.md) | Nano 1.1 curriculum, data checks, training and scale criteria. |
| [`nano12/`](nano12/README.md) | Nano 1.2 span prediction, verified rehearsal, retention and independent evaluation. |
| [`nano13/`](nano13/README.md) | Nano 1.3 span and typed output training, paired transfer and case-level retention. |
| [`nano14/`](nano14/README.md) | Nano 1.4 reasoning experiment, verified curriculum, decimal decoder and retention audit. |
| [`nano15/`](nano15/README.md) | Nano 1.5 multi-step reasoning, matched curriculum trials and first-response comparisons. |
| [`nano_lab/`](nano_lab/README.md) | Matched Nano training speeds and independent grounding evaluations. |
| [`qwen_eval/`](qwen_eval/) | Pinned dependencies (`requirements-chat.txt`), model integrity verification (`speed.py`), 24-case Qwen backend comparison ([`RESULTS.md`](qwen_eval/RESULTS.md)), prefix-cache benchmark ([`CACHE.md`](qwen_eval/CACHE.md)), and repository agent smoke checks ([`agent_smoke.md`](qwen_eval/agent_smoke.md)). |

## Archived experiments

Earlier from-scratch neural model experiments (`v2.4/`, `diverse/`, `experiment/`,
`evaluation/`, `pilots/`, `pilot_training/`, `pilot_evaluation/`, and
`coreml_probe/`) were removed from `main` to keep the production repository clean.
They remain permanently preserved in Git at tag **`archive/scratch-experiments`**:

```sh
git show archive/scratch-experiments:model/evaluation/RESULTS.md
git checkout archive/scratch-experiments -- model/v2.4
```
