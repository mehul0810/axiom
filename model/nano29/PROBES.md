# Nano 2.9 training probes

These experiments help choose the next training run. Neither experiment
establishes the quality of a fully trained replacement.

## Model size

[Raw measurements](scale.json) · [runner](../nano_lab/scale.py)

All three models started from random weights, seed 1001, on the same Mac.
Each received the same ordered 32,024 training targets and 4,175 development
targets with identical EOS handling, batch size four, 256 positions, 71
AdamW steps and the same rate schedule. Time covers the training loop.
Memory is peak MLX allocation since model creation. Both are single-run
measurements. Loss is in nats per target, lower is better.

| Parameters | Width | Layers | Before | After | Train seconds | Peak GiB |
|---:|---:|---:|---:|---:|---:|---:|
| 65,389,057 | 640 | 12 | 9.828 | 6.577 | 11.82 | 2.23 |
| 156,526,849 | 1,024 | 12 | 9.839 | 6.547 | 20.88 | 3.85 |
| 295,749,889 | 1,024 | 24 | 9.811 | 6.652 | 37.89 | 6.01 |

The 156M arm reduced loss by 0.030 nats relative to 65M after 71 steps.
The 296M run took 3.21 times as long to train as 65M. Model size alone
does not explain the current gap. The runs were token matched. Compute,
convergence and sensitivity to learning rate can differ. No scratch
checkpoint was carried into the candidate.

## Tokenization

[Raw measurements](tokenizers.json) · [runner](../nano_lab/tokenizer_study.py)

The two new byte-level BPE tokenizers were trained on the same admitted
training text, code and language rows. They split each digit. Every field
round-tripped, including 9,999 integers and all development material.
Counts exclude role IDs. Each code question and answer was encoded separately.

| Vocabulary including four roles | 520 text paragraphs | 260 code turns | Integers 1 to 9,999 |
|---|---:|---:|---:|
| Original 16,384 | 54,502 | 30,199 | 22,760 |
| New 16,384 | 51,262 | 19,794 | 38,889 |
| New 27,953 | 49,924 | 19,757 | 38,889 |

The new 16K vocabulary saved 5.94% on text and 34.45% on code but used
70.87% more tokens on integers. The 32K target exhausted available merges
at 27,949 content IDs. The extra vocabulary saved just 37 code tokens
over the smaller candidate. Training mix and digit segmentation both
differ from the existing vocabulary. A new controlled comparison should
train a same-data 16K vocabulary **without** digit splitting, then train
matched fresh models before changing token IDs. The current residual uses
the original mapping throughout.

## Standalone update

[Selected fit and all trials](fit.json) · [architecture](../nano_lab/extension.py)

Each arm saw 506,895 labeled next tokens, including the shared prefix
of 395,421 paragraph targets, 22,110 comprehension targets and 12,683
code targets. The two endings each used 76,681 answer and rehearsal
targets. Counts include EOS, exclude prompt and padding positions, and
do not count auxiliary classifications. The matched endings reuse the
same training rows. Neither contributes extra distinct data. One pass
per phase was sufficient for this pilot.

| Development policy | Correct /1,406 | Gains | Lost | Complete /141 |
|---|---:|---:|---:|---:|
| Frozen 2.8 | 282 | 0 | 0 | 0 |
| Answer supervision, all changes | 321 | 75 | 36 | 0 |
| Structured supervision, all changes | 306 | 69 | 45 | 1 |
| Answer supervision, margin 0.55 | 293 | 11 | 0 | 0 |
| Structured supervision, margin 0.55 | 293 | 11 | 0 | 0 |

The 141 adjacent development pairs are from the 282 comprehension and
arithmetic examples. The remaining examples are 864 prior development
checks and 260 code examples. Both guarded arms tied on the first four
selection criteria. The answer-only arm had lower summed group loss,
7.051 versus 7.083. Retain the 4,547,840-parameter layer from that arm.
A development gain with no complete pairs is weak evidence for reasoning.

On macOS 27.0.1 arm64 with Python 3.11.17, a reviewer tested the frozen
command independently, without source access. The weight check and six
invalid-input cases behaved as expected. Asked which day follows Wednesday,
the model replied “north”. The reviewer repeated the check on the
follow-up. It returned the same wrong answer and continued a partial
weekday list with repetitive unrelated text until the 12-token limit.
Both follow-up modes rejected blank input. These examples are outside
the benchmark samples.
