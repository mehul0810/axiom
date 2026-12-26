# Follow-up after the original Nano 2.9 evaluation

The first model failed historical retention and held-out prose prediction.
Do not change its [weights or protocol](PLAN.md), reuse the public answers
to choose thresholds or fit more examples from any assessment. The repeated
comparisons below are regression tests. A distinct author supplies a new
80-item paired comprehension sample for this follow-up.

An end-marker-only development diagnostic reproduced all six new development
and four earlier guard gains. With an added end probability threshold of 0.95
it retained four gains in each set. The original answer layer's confidence
should not determine ordinary prose or change the content of an instruction
answer. Use the following single policy, locked before scoring it.

1. Reproduce only the approved paragraph phase from the same seed to save
   the pre-supervision language layer. No extra epochs, external teacher
   or new training sources. Score full causal text with this layer, using
   the same original embedding and context. Check development first.
2. After the assistant role, keep the inherited distribution. The supervised
   layer may only end a nonempty answer. Require an EOS probability over
   0.95, the original 0.55 confidence advantage and an EOS among the
   inherited model's top three tokens. Preserve an original stop. This
   limits premature truncation when the inherited generator is confident
   that more content follows. No task detection, expected-answer matching,
   numeric executor, or input from another model.
3. Recheck all development groups and all 2,176 historical sequences. Rerun
   every public and old prompt from the sealed comparison. Check that every
   reply is identical to the original or a prefix of the same token stream.
   Keep the original grading policy. Report added and lost successes for
   every regression group. Report the new comprehension sample separately.
   No promotion without the original requirements. Stop after this test.
