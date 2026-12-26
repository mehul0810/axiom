# Nano 2.0 evaluation plan

Continue the independent 65,389,057-parameter Nano 1.9 generator on new,
screened educational prose, then executable Python lessons and grounded
instruction pairs with earlier-skill rehearsal. No external teacher,
benchmark solution, model completion or Qwen data in the fit. The original
generator, composite runtime and default remain available.

- Use the pinned local Simple English Wikipedia snapshot. Exclude all URLs
  collected by the 1.1 education run. Separate training and validation by
  article. Keep attribution locally. Reject proximity to reserved prompts
  and duplicate or low-quality text. Measure per-token loss on complete
  development passages before training, after prose and after supervision.
- Select the supervised epoch using only held-out development losses.
  Measure the generator separately on language, strict familiar answer
  matches and first answers. Preserve all stages, including failed ones.
- Freeze 60 independent prompts, in 30 answer-changing pairs, before
  training. Use their prompts only for exclusion and evaluation. Compare
  both individual answers and complete pairs. Require positive changes on
  both to claim an integrated transfer gain. Keep the earlier 48 independent
  prompts as regressions.
- Freeze the candidate before collecting its first answers. Compare
  integrated Nano 1.9, integrated Nano 2.0 and raw Qwen3.5-4B 4-bit on the
  same 57, 16 and 70 public samples used for 1.9. Report the two generators
  separately. Use greedy first answers, 2,048 context tokens, at most 384
  generated tokens, and unchanged graders. Count code only on passing its
  execution checks. No retry or tuning from benchmark outcomes.
- Require zero lost integrated successes across the 143 public, 48 previous
  transfer and 3,992 other historical and familiar prompts. Verify previously
  frozen answers on unchanged paths and directly compare changes. Check
  all decisions on device. A failed retention gate blocks recommending
  that candidate. No automatic promotion or default change.
