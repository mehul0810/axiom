# Controlled grounding study

The Nano 1.1 scale gate failed. This separate experiment asks whether a small
supervised correction can transfer to unfamiliar names, documents, Python
functions, typed records and tool schemas. It does not authorize the 250M run.

Both arms start at the pinned Nano 1.1 export with fresh optimizer state.
Each makes one pass over the [same ordered arrays](study.json) of contrast
pairs with different answers. Use eight 256-position windows per update,
a peak learning rate of 0.00012, the parent AdamW settings and all 65M
parameters. Score every answer token and EOS. Prompts condition the answer
and receive zero direct loss. Both arms see full context. The dense control
computes logits everywhere and the candidate projects only labeled positions
plus masked padding. No architecture, precision, vocabulary or loss changes
between arms. Compare synchronized optimizer time including host batch and
mask preparation, alternating order every 100 updates. Exclude checkpoint
I/O, evaluation and startup. Report both totals and matched block results.

Use the final exports only. Before training require round-trip integrity and
a real-batch check of scalar loss (three decimal places) and relative gradient
error below 1%. Afterward require higher throughput and no drop of more than
two of 160 fresh cases or two of 80 complete pairs versus the dense arm before
recommending the optimization for further supervised experiments. Recheck
70 public, 48 regression and 480 earlier blind tasks. These are regressions
today. Compare both experimental arms with the raw pilots, Nano 1.0, Nano 1.1
and raw Qwen. Check fresh wins and losses by complete scenario pair. Report
any regression, even where an aggregate improves. Do not change defaults
or promote a model based on this narrow study.
