# `model/` Directory Guide

This directory holds **one active backend package** used by the `./axiom` CLI,
plus **archived research experiments** kept for transparency and reproducibility.

## Active (used by `./axiom chat`, `code`, and `agent`)

| Directory | Purpose | Required for fresh clone? |
| --- | --- | --- |
| [`qwen_eval/`](qwen_eval/) | Model verification, pinned dependencies (`requirements-chat.txt`), 24-case Qwen backend comparison ([`RESULTS.md`](qwen_eval/RESULTS.md)), prefix-cache benchmark ([`CACHE.md`](qwen_eval/CACHE.md)), and repository agent smoke checks ([`agent_smoke.md`](qwen_eval/agent_smoke.md)). | **Yes** (imported by `axiom_chat.py`, `axiom_code.py`, `axiom_agent.py`) |

## Archived / Research (not required to run `./axiom`)

These directories preserve earlier Axiom neural model experiments and hardware probes.
Many of them reference **external local files** from the original development workspace
(such as `../axiom24/foundation`, `../axiom13/native/Bridge.dylib`, and
`../../work/lang17/data`) that are intentionally **not** committed to Git.

| Directory | Purpose | Status |
| --- | --- | --- |
| [`v2.4/`](v2.4/) | Preserved 65.4M-param dense causal Transformer (with custom layer-6 `Recall` module), tokenizer, inference, and training source. | Archived — workspace-dependent |
| [`diverse/`](diverse/) | Dataset preparation and audit scripts for expanded replay SFT training. | Archived — workspace-dependent |
| [`experiment/`](experiment/) | Diverse replay fine-tuning experiment on top of v2.4. | Archived — workspace-dependent |
| [`evaluation/`](evaluation/) | Frozen 24-case comparison of v2.4 vs. the diverse replay candidate ([`RESULTS.md`](evaluation/RESULTS.md)). Both scored **0/24**. | Archived — results preserved |
| [`pilots/`](pilots/) | Width pilot variants (`65m` / `156m`) and CPU sanity checks ([`README.md`](pilots/README.md)). | Archived — workspace-dependent |
| [`pilot_training/`](pilot_training/) | Matched random-start training harness for `65m` vs `156m` ([`README.md`](pilot_training/README.md)). | Archived — workspace-dependent |
| [`pilot_evaluation/`](pilot_evaluation/) | Blind evaluation of the `65m` and `156m` scratch pilots. Both scored **0/24**. | Archived — results preserved |
| [`coreml_probe/`](coreml_probe/) | Isolated Core ML / Neural Engine eligibility probe for an earlier Axiom block ([`README.md`](coreml_probe/README.md)). Does not accelerate Qwen chat. | Archived — standalone probe |

## Why the project pivoted to Qwen3.5 4B 4-bit

- Earlier from-scratch `65M` and `156M` pilots trained on ~8.4M pretraining tokens and
  ~195K SFT tokens scored **0/24** on the frozen dialogue + coding evaluation.
- Switching to pretrained **`mlx-community/Qwen3.5-4B-4bit`** immediately jumped
  to **16/24** in ~2.75 GB peak MLX memory (~3.03 GB RSS) at ~99 tokens/s, with
  ~14× faster follow-up TTFT via prompt-prefix caching.

See [`qwen_eval/RESULTS.md`](qwen_eval/RESULTS.md) for the full comparison.
