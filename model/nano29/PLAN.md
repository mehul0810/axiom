# Axiom Nano 2.9 protocol

Train Axiom weights only. No external teacher, no model labels from Qwen or
the two small peers. Never provide grades, expected responses, question IDs
or evaluation examples to an optimizer. Keep all model files and individual
responses private. Do not install a candidate automatically.

## Controls

Use the original 143 public questions, two separately authored packets of
80 questions each, 2,176 earlier teacher-forced decisions and the three
2.8 packets as regressions. Freeze the new assessments after independent
checking, screen all training sources and reserve whole authors, algorithms
and scene families. Report pass counts, complete pairs, paired gains and
losses. Keep the primary and replication samples separate. Count exact
answers only, ignoring surrounding whitespace on the new questions.

Compare the **standalone** 2.8 development winner with standalone 2.9,
Pythia 70M, SmolLM2 135M base and the same Qwen3.5 4B 4-bit snapshot.
Keep the integrated 2.8 preview separate. Use the existing model-specific
formats (plain completion for unaligned peers), greedy decoding, at most
384 generated tokens and 2,048 total tokens. Disable thinking for Qwen.
Reuse verified first answers only on identical earlier tasks. Seal all
replies before grading. Never use public, test or retention answers to
select checkpoints or choose hyperparameters.

## Sequence

1. Audit original, digit-separated and larger byte vocabularies on held-out
   text and code. Do not remap the existing checkpoint's embeddings.
2. Run a short same-data architecture probe using random 65M, 156M and
   about 296M siblings. Report target counts, training time, loss and
   memory. Do not infer scaling quality from a short systems probe.
3. Continue from the 2.8 standalone generator. Separate full-document
   language, comprehension, execution-verified code and arithmetic. Test
   structured operand and operation supervision against the same verified
   examples with answer supervision. Include prior rehearsal. Select only
   on development, preferring zero losses, followed by complete pairs,
   correct answers, fewer losses and lower loss. Freeze the runtime before
   collecting candidate answers. Keep both negative and positive evidence.
4. Gate any expansion to 100M targets on adequate reviewed unique sources,
   development gains and no earlier regressions. Do not fill the quota
   through repetition. Require zero lost prior successes, a public
   improvement and a replicated independent gain before recommending a
   replacement. Targets of 10% raw public and 40% fresh remain aspirational.
   Defer quantization and external distillation.
