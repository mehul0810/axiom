# Nano 3.4 study plan

Test one shared prefix encoder for single-word passage answers, missing
evidence and Python generation. Train over the frozen 3.3 checkpoint.
Use structured contrasts, verified excerpts, supervised missing answers,
rehearsal prompts and execution-checked programs. Fit a separate decision
on disjoint training stories to compare a reader proposal with the
parent. Do not feed responses, evaluation labels or external model
weights into the training curriculum.

Use seed 3401, batches of 32, eight passes, peak learning rate 0.001
and the final update. Verify learned weights, labels, cached inference,
causal answer boundaries and reproducibility. Score development first.
Measure free answers with and without evidence, both members of a
story, abstention and held-out program compositions. Freeze before
examining independent outcomes. Do not tune on them.

Compare 3.4, 3.3, Pythia 70M, SmolLM2 135M and raw Qwen3.5 4B on
the same public subsets, Python controls and independent stories.
Report both instructions on the same 40 new stories. Use the primary
80 free answers for inference and bootstrap whole stories. Keep
ranking separate. Require more complete pairs, improvement under both
instructions together and no net loss in either style. Require a
strictly positive lower 95% bound on both the primary free-answer gain
over 3.3 and the primary ranking advantage over removing the passage.
Require improvement on reasoning questions (relational, temporal and
inferential combined), on the 24 Python functions under both instructions,
and no net loss on either programming style.

Protect individual earlier successes on all 743 generated answers,
including the 143 public items, 2,176 full sequences, 568 prior reading
prompts with both scoring boundaries where applicable, 80 familiar
instructions, and all prior programming and arithmetic checks. Require
no higher loss on 331 paragraphs. Keep the installation unchanged.
Any failure keeps 3.4 experimental. Report any gains on earlier
benchmarks as retention evidence separately from unseen results.
