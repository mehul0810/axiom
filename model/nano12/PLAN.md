# Nano 1.2 decision criteria

The [last supervised update](../nano_lab/RESULTS.md) learned its generator
but lost every previously correct answer on the 480-task set. Preserve the
verified 1.1 language model exactly and extend the decoder with a learned
choice between vocabulary generation and copying a contiguous input span.
This is a targeted experiment in extracting values and function identifiers.
It does not expand the 100M parent to 250M or change the default model.

## Training

- Use no model-generated answers, outside weights, tools at inference or
  evaluation examples in the curriculum. Reserve new, independently authored
  questions, different Python sources, and an independent development split
  before running the optimizer. Allow only exclusion checks on the prompts.
- Mix equally many paired examples of field lookup, reading prose and
  function lookup. Verify both versions from the displayed inputs. Rehearse
  separately checked math, logic, formatting, schema, implementation and
  execution examples throughout. Train the new head on the choice to leave
  those tasks to the unchanged language decoder. Include challenging negatives
  with similar surface forms. Never replace the parent's previous export.
- Use development data only for model design. Measure wording and identifier
  changes separately and check for false copy decisions on earlier development
  examples. Freeze one final candidate before any test scores. Retain the first
  evaluation, including failures. No checkpoint selection on benchmark answers.

## Decision

Evaluate the raw candidate with identical prompts, greedy decoding and the
same 2048/384 budgets. Compare with Nano 1.1, Nano 1.0, the 65M and 156M
pilots and external Qwen. Freeze 128 new tasks across eight categories
in 64 pairs. Repeat all 758 earlier tests, using verified historical
controls. Count public results separately from fresh performance.

Require a net gain of at least eight fresh cases, at least four additional
complete fresh pairs, and **zero losses of previously correct 1.1 answers**
on the 70 public, 48 original transfer, 480 previous blind and 160 grounding
cases. Report fresh losses too. Confirm that every tensor from 1.1 survived
unchanged. A pass supports an opt-in research model only. A failure leaves
the results experimental. Neither decision authorizes further scaling.

## Development revision before scoring

The first five-pass development run over 36,864 examples lost accuracy
after the first pass. The final trial uses the same total 2,880 updates,
three passes of 61,440 examples, more varied wording, higher word masking,
and a joint distribution over span starts and lengths. Use only the final
update for the test comparison. Keep the first run for development history.
The raw control outputs remain ungraded until the candidate is frozen.
