# Nano curriculum pilot after 2.1

Test whether new instruction and Python supervision helps the standalone
generator before spending more on training or changing the installed
decoders. This is a research experiment on main. There is no 2.2 release.

## Decisions fixed before fitting

1. Reserve 40 independently authored prompts in 20 contrast pairs before
   training. Use their text for contamination screening only. Collect
   raw Qwen3.5-4B (4-bit), installed 2.1 and standalone 2.1 first answers
   before fitting. Do not train on answers from any model.
2. Continue the same 2.1 FP32 weights twice with the existing MLX engine,
   fixed seed, AdamW and peak learning rate 0.00002. Each experiment has
   196,608 prediction targets including stop tokens. Allocate 73,728 each
   to programs and instructions and 49,152 to identical earlier-skill
   practice. Keep whole pairs intact. If exact subject budgets are
   unreachable, lower both arms equally before fitting and record why.
3. The control revisits verified 2.1 examples. The other arm gets new,
   independently checked program and instruction families. This tests
   replacement of previous material. It cannot separate novelty, task
   diversity and individual example quality. Record actual update counts.
4. Hold out new development prompts, code interfaces and program structures.
   Compare execution on ten probes per development function and exact
   instruction answers. Measure function-name accuracy separately.
   Report exact retention on all 1,792 familiar prompts and all 384
   earlier development turns. Save both final endpoints with no selection.
5. Compare greedy first answers from both standalone fits against the
   original standalone 2.1 checkpoint on 143 public, 148 previously
   reserved and 40 independent prompts. Use the pinned 2,048 context,
   384 output cap and original graders. Freeze answers before grading.
   Keep the installed public comparison separate, with integrated 2.0,
   integrated 2.1 and raw Qwen. Never adjust the model using outcomes.
6. Block expansion unless the new arm beats both alternatives on fresh
   instructions, execution and complete pairs, with zero prior losses
   versus installed raw 2.1. A positive pilot would still require a second
   independent run and evaluation before promotion. No automatic model
   selection, changes to default behavior or increase to the 2.1 budget.

## Pre-fit adjustment

The extended screen also protects the full 2.1 development split.
It admits only 625 previous instruction pairs with 39,396 prediction
targets, primarily because shared wording collides with held-out passages.
Reduce instruction targets to 32,768 for both arms. Keep 73,728 for
Python and 49,152 for identical practice, totaling 155,648 per arm.
Do not repeat pairs or relax overlap checks to fill a quota.
