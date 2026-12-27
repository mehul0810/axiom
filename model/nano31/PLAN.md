# Nano 3.1 experiment

Keep the verified 3.0 decoder frozen. Add a causal residual block that
learns to predict text and point to supporting tokens. Learn the strength
of the update from the prompt representation. Use a conservative activation
threshold and penalize distribution change on all 2,048 previously admitted
training turns. Never consult a test case, solver, other model or task label
during generation. Measure the effect of the constraint by comparing with
the same learned update at full strength on development controls only.

Use seed 3101, batches of 16, six passes and a peak rate of 0.0006.
Train on original checked associations with a unique source span for
each answer, single and two-step integer questions with independent
checks and Python functions tested in isolation. Retain the same 16K
tokenizer and 2,048-token context. Fix the weights after the last pass.
No selection on evaluation responses, retries or answer repair.

Compare standalone 3.0 and 3.1, Pythia 70M, SmolLM2 135M and raw Qwen3.5
4B under the 3.0 formats and limits. Use 40 independently written pairs
for open reading and a separate 24 pairs for controlled association
transfer. Evaluate trimmed first answers and four-choice likelihoods
with the same space boundary for both Nanos. Resample whole pairs.
Use 24 fresh executable tasks and 24 new arithmetic questions, split
evenly between one and two steps. Require an exact integer. Preserve
separate historical results for the 743 generated answers including
143 public items, 2,176 sequences, 331 prose samples, 200 prior reading
questions and the 48 prior Python and reasoning exercises.

Require more correct free answers on independent passages, more complete
pairs, a positive lower 95% paired bootstrap bound on exact gains, more
executing functions, more correct arithmetic including two-step gains,
and no lost 3.0 successes on the historical checks. Check previous reading
both by generation and by ranking under its original scoring conventions.
Prose loss may not increase. Keep the installed models unchanged.
Report any missed criteria and separate controlled task learning from
broader transfer. Do not expand training in response to these test results.
