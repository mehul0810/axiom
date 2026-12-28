# Axiom 4.6 controlled training study

Keep [4.4](../nano44/README.md) as the reference. This is a research
comparison. Neither candidate is installed.

## What changed

Both arms start from the same bare 4.1 decoder, the general language
weights behind 4.2. The trained parameters are 614,400 rank-16 attention
adapter coefficients. Neither arm uses an external model, answer parser
or calculator. A separate routed comparison uses the existing explicit
4.5 output rule and 4.4 elsewhere. On the public packet the rule selects
24 GSM8K prompts and no other tasks.

Each fit used 4,096 pairs of synthetic questions in four families.
The targets were checked against the numeric fields after rendering.
Each question is scored with its own answer and its partner's answer.
Pairs can vary in wording as well as content. Plain loss supervises the
correct completion. Contrastive loss adds half the softplus of the
correct sequence's negative log likelihood minus the incorrect one's.
Sequence length, including the separate minus token, can affect this term.

Both arms had 171 updates, 17,213 correct answer targets and 520,104
active positions across both candidate sequences. They share batch order,
initialization and learning rate. Optimization took 56.0 and 53.6 seconds
respectively. Each peaked near 4.47 GiB of MLX allocation. This matches
training inputs and operations, not measured hardware FLOPs. One seed
cannot establish superiority. Compared with 4.5 the data, budget and
loss differ, including the absence of rehearsal. Only the comparison
between these two new arms isolates the objective.

## Tokenization and copying

With the answer's leading space, integers 0 through 20 each use one
token. Negative integers -20 through -1 each use two. Of the 21 English
number words, 16 use one token and five require two. Only 31 of 900
positive three-digit integers use one. These counts do not establish
the benefit of replacing the tokenizer.

On the earlier 32 numerical questions, the correct first answer token
occurred in five prompts. The starting decoder assigned it 2.10% mean
probability there, of which the copy path supplied 2.09 percentage
points. On the remaining 27 it averaged 0.013%. This [diagnostic](diagnose.json)
decomposes first-token probability, not complete answer accuracy or
a causal ablation. Prompt difficulty differs between groups.

## Verification

With the original local packets and project environment, set PYTHONPATH=src
and run `python -B -m evals.nano46_report` for lineage, budgets and
transition checks. Use `python -B -m unittest test_nano46` for CPU tests.
The study used model.nano46.diagnose, model.nano46.seal, model.nano46.fit
with plain and contrast, evals.nano46, evals.nano46_retention and
evals.nano46_probe. The evaluation uses existing isolated programming
graders. Private prompts, model weights and generated replies stay local.

## Results and decision

| First answers | 4.4 | 4.5 direct | Plain direct | Contrastive direct | Plain routed | Contrastive routed |
|---|---:|---:|---:|---:|---:|---:|
| Seven public subsets /143 | 8 | 1 | 1 | 2 | 9 | 10 |
| Reading /80 | 16 | 18 | 0 | 0 | 16 | 16 |
| Integer-list Python /48 | 35 | 20 | 0 | 0 | 35 | 35 |
| Fresh numerical /32 | 2 | 9 | 4 | 3 | 4 | 3 |
| Both in pair /16 | 0 | 2 | 0 | 0 | 0 | 0 |
| Development /1,274 | 395 | 222 | 61 | 36 | 386 | 386 |

4.5 public, reading, development and Python results are archived.
The independent author supplied a digest before fitting. The fresh panel
was run on all models shown. Archived public references on the same
subsets scored 0 for Pythia 70M, 4 for SmolLM2 135M and 91 for raw
Qwen3.5 4B. Neither 4.6 adapter solved any of the 32 earlier numerical
questions. Both routed variants lost four task and five guard successes.
The underlying decoder remains frozen. See [first answers by category](results.json)
and [retention](retention.json).

The two correct contrastive GSM8K responses both said 20, already present
in each question. The [post-fit probe](probe.json) kept that quantity
fixed while varying either a wage increment or an earlier feed amount.
Both adapters scored 0/10. The contrastive adapter repeated 20 ten times
and plain repeated it five times. The probe is diagnostic, not a new
blind benchmark. Do not interpret the public gains as arithmetic transfer.

On the earlier 27 questions where copying the first target token was
impossible, contrastive training increased mean probability assigned to
that token to 7.21%, versus 0.88% for plain and 2.31% for 4.5. The lack
of correct completed answers makes this a poor selection metric.
Before more training, build a diagnostic in which number position,
operand role and the correct result vary independently. Include cases
where the same question wording requires a different operation. Require
paired accuracy and retention before increasing compute.
