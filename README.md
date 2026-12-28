# Axiom

Axiom runs chat, single-file edits and a repository coding agent locally on
Apple Silicon. Each task can use a different model downloaded from Hugging
Face or imported from disk. The starting model is the pretrained
`Qwen3.5-4B-4bit` from the
[backend comparison](model/qwen_eval/RESULTS.md). Optional runtimes let you
generate PNGs and ask questions about images.

[Axiom Nano 1.0](model/nano/README.md) is a separate 65M-parameter
research model trained from random weights on verified short instructions.
Use `./axiom nano` for local single-turn inference. It has no Qwen dependency
and does not change the model used by `./axiom chat`.

[Axiom Nano 1.1](model/nano11/README.md) uses the same architecture with
a 100M-target training curriculum. Select the local research checkpoint
explicitly with `./axiom nano --version 1.1`. See its
[evaluation and limitations](model/nano11/RESULTS.md).

The [Nano supervised training study](model/nano_lab/README.md) compares
two ways of training on verified answers and measures transfer to new tasks.

[Axiom Nano 1.2](model/nano12/README.md) adds a learned copy mechanism
to the frozen 1.1 decoder. The [research results](model/nano12/RESULTS.md)
cover 128 new tasks and 758 earlier cases. Run the local experiment
explicitly with `./axiom nano --version 1.2` and a prompt.

[Axiom Nano 1.3](model/nano13/README.md) keeps all 1.2 weights frozen and
adds a learned output layer for selecting text and formatting typed fields.
Run `./axiom nano --version 1.3 --check` to verify the local checkpoint.
The [comparison](model/nano13/RESULTS.md) covers 160 new cases and 886
earlier cases. The model remains experimental.

[Axiom Nano 1.4](model/nano14/README.md) adds a small transformer adapter
and supervised arithmetic, reading and structured output tasks. On 400
new questions it scored 62 versus 48 for 1.3. It lost five earlier
successes and three on the new set. It missed the [acceptance criteria](model/nano14/RESULTS.md)
and stays opt-in. Verify the local export with `./axiom nano --version 1.4 --check`.

[Axiom Nano 1.5](model/nano15/README.md) trains two readers to agree
on multi-step decisions above the frozen 1.3 model. On 240 new questions
it scored 27 versus 11 for 1.3, with one lost answer. It remains opt-in.
See the [retention and transfer results](model/nano15/RESULTS.md).
Check the installed model with `./axiom nano --version 1.5 --check`.

[Axiom Nano 1.6](model/nano16/README.md) adds branching numerical plans,
relational reasoning and typed output. The fixed and verified adaptive
training variants each solved 62/240 new questions versus 24 for 1.5.
Neither improved the broad 400-question set or public sample. Both are
opt-in experiments. See the [comparison and limitations](model/nano16/RESULTS.md)
and check the installed package with `./axiom nano --version 1.6 --check`.

[Axiom Nano 1.7](model/nano17/README.md) trains evidence and inventory
readers with verified adaptive practice. The initial trial scored 16/160
versus 10 for 1.6. A separate recovery model scored 23/160 versus 19
on a second independent set. Both preserved the tested 1.6 successes
and missed the [transfer targets](model/nano17/RESULTS.md). The
[public audit](model/nano17/PUBLIC.md) explains the unchanged 1/70.
Check the opt-in models with `./axiom nano --version 1.7 --check` or
`./axiom nano --version 1.7-bridge --check`.

[Axiom Nano 1.8](model/nano18/README.md) adds trained readers for code
lookup, typed calls and short Python functions. Use the opt-in
`./axiom nano --version 1.8-guarded --check` to verify the corrected
policy. It scored 17/57 on a new public sample and 27/70 on the original
one, versus 1 on each for 1.7-bridge. The [comparison](model/nano18/RESULTS.md)
separates the reader gains, the failed first trial and the weak language
model results. The default stays at 1.0.

[Axiom Nano 1.9](model/nano19/README.md) updates all 65M language-model
parameters and adds readers for ordered operations and Python code.
The integrated model gained two Python solutions on the original public
sample and retained every checked earlier success. The standalone
generator still regressed on some tasks. See the [matched comparison
with 1.8-guarded and raw Qwen](model/nano19/RESULTS.md).
Verify the opt-in installation with `./axiom nano --version 1.9 --check`.

[Axiom Nano 2.0](model/nano20/README.md) continues training on screened
prose and execution-tested Python lessons. Prose prediction improved,
but the integrated model matched 1.9 on all three public samples and
solved none of 60 new tasks. The standalone generator lost earlier
skills. Keep 1.9 as the reference. See the [public comparison with
1.9 and raw Qwen](model/nano20/RESULTS.md). Verify the opt-in installation
with `./axiom nano --version 2.0 --check`.

[Axiom Nano 2.1](model/nano21/README.md) is an opt-in Apple Silicon
experiment. Its integrated path solved two additional earlier Python
tasks with no lost successes across 4,243 prior checks. It matched 2.0
on all public samples and solved 1 of 40 new tasks. The standalone
generator lost earlier skills. See the [public comparison with 2.0
and raw Qwen, retention and M1 Max timings](model/nano21/RESULTS.md).
Verify locally with `./axiom nano --version 2.1 --check`.

The [post-2.1 curriculum pilot](model/nano22/RESULTS.md) compared
two small training runs at the same target count. New lessons improved
next-token prediction but neither run solved any of 40 new tasks.
Both lost earlier successes. The checkpoints remain isolated.

The [Nano 2.2 experiment](model/nano22/BALANCED_RESULTS.md) matched
optimizer steps and checked every Python reference against the existing
validator. A trained Python decoder improved a controlled development
set from 21 to 118 of 120. Public and independent scores stayed flat.
The local experiment can preview that decoder with the unchanged 2.1
generator. The new generator lost earlier successes and remains uninstalled.

The [Nano 2.3 preview](model/nano23/README.md) trains a small router and
four specialists with the retained generator frozen. It fixed four known
failures and lost no measured prior successes. It matched 2.2 on the 143
public samples and solved none of the 40 independent tasks. See the
[comparison with 2.2 and raw Qwen](model/nano23/RESULTS.md).

The [Nano 2.4 experiment](model/nano24/README.md) trained the full
generator and a reader on 18,824 checked examples. The updated generator
lost 85 earlier successes. A separate fallback fixed 23 prior failures
with no measured losses but tied 2.3 on fresh reading questions. Keep
the 2.3 preview. See the [comparison with 2.3 and raw Qwen](model/nano24/RESULTS.md).

The [Nano 2.5 experiment](model/nano25/README.md) compares a rank-16
adapter with a full update on identical training budgets. The integrated
reader improved from 6 to 8 of 40 new reading answers but lost 11
earlier successes. Both language updates remain isolated. See the
[comparison with 2.4 and raw Qwen](model/nano25/RESULTS.md) and the
[opt-in extraction tool](model/nano25/README.md#explicit-extraction).

The [post-2.5 research review](model/nano_lab/STRATEGY.md) separates
standalone language performance from routing and measures transfer to
unfamiliar wording. The [shared Nano workflow](model/nano_lab/STORAGE.md)
documents training budgets, two-version caching and checkpoint reuse.

[Nano 2.6](model/nano26/README.md) tests an independent 65M generator
and a separate reading selector. The [comparison](model/nano26/RESULTS.md)
uses the same 143 public tasks as 2.5, plus 400 first-use tasks and two
retention checks. Both paths are opt-in. The installed CLI is unchanged.

[Nano 2.7](model/nano27/README.md) tests a language-model update and a
separate reader that can extract a source number or execute a bounded
calculation. See the [public, independent and retention comparisons](model/nano27/RESULTS.md)
against guarded Nano 2.6, standalone Nano 2.6 and raw Qwen.

[Nano 2.8](model/nano28/README.md) evaluates full-text continuation,
numerical training and a separate reader against Nano 2.7 and raw Qwen.
The [results](model/nano28/RESULTS.md) include public samples, three
new assessments and retention checks. Keep the installed version unchanged.

[Nano 2.9](model/nano29/README.md) tests a standalone neural update, two
arithmetic objectives, tokenizer changes and three model sizes. See the
[matched comparison](model/nano29/RESULTS.md) with standalone Nano 2.8,
Pythia 70M, SmolLM2 135M and raw Qwen.
The [answer selection study](model/nano_lab/READING.md) tests whether the
model uses a passage to choose a word before generating it. Nano 2.9 ranked
31 of 120 correctly with the passage and 30 without it. Neither training
trial qualified to replace the current model.

[Nano 3.0](model/nano30/README.md) adds learned copying to one standalone
70.1M-parameter decoder. It passed 13 of 24 new Python list tasks, up from
zero for 2.9. It missed the reading and retention requirements. See the
[comparison and decision](model/nano30/RESULTS.md) before using the local
research checkpoint. Installed models are unchanged.

[Nano 3.1](model/nano31/README.md) trains a 4.88M-parameter update over
the frozen 3.0 decoder. It answered 14 of 24 small arithmetic questions
correctly, up from 10. Both models missed all 24 new Python tasks under
the primary wording. The [five-model comparison](model/nano31/RESULTS.md)
records the lost prior successes that prevented adoption.

[Nano 3.2](model/nano32/README.md) tests two independently trained updates
to 3.1. On fresh stories the retention trial improved four-choice ranking
from 22 to 27 out of 80. Free answers rose from 12 to 14 with an uncertain
gain. It lost two previously correct logic sequences. Neither trial met
the [adoption requirements](model/nano32/RESULTS.md).

[Nano 3.3](model/nano33/README.md) trains a contrastive reader on
changes to questions and facts. On 80 unseen items, free answers rose
from 7 to 9 versus 3.2r. Both solved one complete story out of 40.
The [five-model comparison](model/nano33/RESULTS.md) shows no public
gain and losses on earlier tasks. The checkpoint remains experimental.

[Nano 3.4](model/nano34/README.md) tests two updates over 3.3. Both
matched 3.3 on unseen reading (12/80), reasoning (7/60) and public
subsets (1/143). The corrective trial solved seven Python specifications
but none under the alternate wording. Both lost prior successes.
The [comparison and diagnostics](model/nano34/RESULTS.md) explain why
the installed model stays unchanged.

[Nano 3.5](model/nano35/README.md) adds masked word training on
natural passages and a shared encoder for reading and Python. On
new stories it answered 12/20 literal questions correctly, up from
3/20 for 3.4. Reasoning fell from 11/60 to 9/60, public results
stayed at 1/143 and some earlier successes were lost. The
[five-model comparison](model/nano35/RESULTS.md) keeps 3.5 experimental.

[Nano 3.6](model/nano36/README.md) reproduced the exact weights, batch
order and training losses on the same Mac. Correct abstentions rose
from 5 to 9 out of 40 new missing facts. Both Nano versions solved just
one pair with and without the fact. Reasoning stayed at 5/60 and public results
at 1/143. The [five-model comparison](model/nano36/RESULTS.md) shows
gains on held-out Python combinations and losses on prior skills.
The checkpoint remains experimental.

[Nano 3.7](model/nano37/README.md) replaces five successive updates
with one encoder on the frozen 3.1 language model. Two full training
runs produced identical weights. It passed 11 of 48 Python prompts,
up from four, but lost all four earlier successes. On new stories,
free answers fell from 19 to 10 out of 80. Both versions scored 1/143
on the public subsets. The [five-model comparison](model/nano37/RESULTS.md)
documents the regressions. The installed model is unchanged.

[Nano 3.8](model/nano38/README.md) trains the underlying language
model on five million next-token targets. The selected full update
reproduced exactly. Prose loss fell, and Python passes rose from
11 to 17 of 48. In the [five-model comparison](model/nano38/RESULTS.md),
3.7 and 3.8 both scored 15/80 on a new set of stories, including
7/60 on reasoning. Both scored 1/143 on the public subsets. Earlier
skills regressed. The installed model is unchanged.

[Nano 3.9](model/nano39/README.md) improved fixed Python execution from
17 to 32 of 48 but lost previous successes. The retention gate rejected
the update. The installed model is unchanged.

[Axiom 4.0](model/nano40/README.md) compares continued training at 75M and
150M. Both improved repeated reading and Python results but lost prior
skills. Neither checkpoint was adopted.

[Axiom 4.1](model/nano41/README.md) trained the 75M model on 25 million
targets with individual retention checks. All measured 4.0 passes held,
but public performance stayed at 1/143. The model remains experimental.

[Axiom 4.2](model/nano42/README.md) added a frozen-base adapter for
integer function calls. Public passes rose from 1 to 5 of 143. It solved
none of twelve hand-written requests and remains experimental.

[Axiom 4.4](model/nano44/README.md) tests a trained integer matcher on
top of frozen 4.2. It improved explicit binding but made no gains on
independent paired requests. The installed default is unchanged.

[Axiom 4.5](model/nano45/README.md) tested direct numerical language
training. It solved one of 32 independent questions and failed the
retention check. The study remains experimental.

[Axiom 4.6](model/nano46/README.md) compared two training objectives.
The higher public score did not survive arithmetic counterfactuals.
Both candidates remain research experiments.

## Quick Start

Start on an Apple Silicon Mac with Python 3.11 or newer.

```sh
git clone https://github.com/mehul0810/axiom.git
cd axiom
./setup.sh
./axiom chat
```

`./setup.sh` installs the pinned MLX dependencies into `local/qwen-env`,
then downloads and verifies `qwen35-4b` (~3.1 GB). To choose your own model from
the start, run `./setup.sh --skip-model` instead. See [SETUP.md](SETUP.md)
for manual steps, memory guidance and troubleshooting.

`./axiom brief` and `./axiom check-python` need **no setup or model** (Python
3.10+ stdlib only).

## Find a model that fits

Start offline with the installed models and built-in catalog. Compare the
memory estimates for your task and inspect a model by its local name.

```sh
./axiom models recommend --for code
./axiom models info qwen35-4b
./axiom models storage
```

To explore public Hugging Face models, search by name and inspect a specific
repository. Search results are suggestions. `info OWNER/REPO` checks the
configuration, revision and estimated memory and disk requirements before
you download weights. Only a successful load confirms runtime compatibility.

```sh
./axiom models search "mlx-community/Qwen3-0.6B" --kind text --limit 5
./axiom models info mlx-community/Qwen3-0.6B-4bit --kind text
```

Already have a complete MLX export? Copy it into Axiom offline and try it
once. The original files and saved choices stay in place.

```sh
./axiom models import /path/to/mlx-model --as my-model --dry-run
./axiom models import /path/to/mlx-model --as my-model
./axiom chat --model my-model
```

See [local imports](SETUP.md#import-a-local-model) for vision models,
image pipelines and single-file SD or SDXL checkpoints. You can also
[update, remove or restore models](SETUP.md#manage-installed-models).
Removal archives a verified copy and **does not free disk space**.

## Choose a model for each task

Try a smaller model for chat while keeping the original coding defaults.
Run these commands from the Axiom directory.

```sh
./axiom models list
./axiom models download qwen35-2b --dry-run
./axiom models download qwen35-2b
./axiom models verify qwen35-2b
./axiom models use chat qwen35-2b
./axiom models defaults
./axiom chat
```

`download` installs weights without changing defaults. `./axiom models use TASK KEY` saves
one choice for this Axiom installation in `local/model-defaults.json`.
`./axiom models reset chat` restores the built-in chat choice and keeps
all downloads. If you skipped the initial model, download it before using
any task that still points to it.

If a file is missing or corrupt, use the local model name to preview a
[repair at the original revision](SETUP.md#repair-a-model). Both repair
commands contact Hugging Face. The preview leaves the installation alone.

```sh
./axiom models repair qwen35-4b --dry-run
./axiom models repair qwen35-4b
./axiom models verify qwen35-4b
```

| Task | Built-in model | Where the choice applies |
| --- | --- | --- |
| `chat` | `qwen35-4b` | Interactive chat and the shared `daemon` |
| `code` | `qwen35-4b` | Single-file edits and raw model benchmarks |
| `agent` | `qwen35-4b` | Repository coding agent |
| `image` | `flux2-klein-4b-q4` | Generate PNGs, edit a photo or extend its canvas |
| `vision` | `qwen35-4b` | Inspect an image with `vision` or chat's `inspect_image` tool |

Use `./axiom models list --installed --for agent` to find compatible local
choices. Pass `--model KEY` to override the task default for one run.

```sh
./axiom chat --model qwen35-4b
./axiom code /path/to/project src/example.py 'Validate empty input' --model qwen35-4b
./axiom agent /path/to/project 'Add a slugify helper' --model qwen35-4b
```

To download a public model outside the [catalog](models.json), give its
Hugging Face ID and choose a local name with `--as`.

```sh
./axiom models download mlx-community/Qwen3-0.6B-4bit --as qwen3-small --kind text
./axiom chat --model qwen3-small
```

See [download and compatibility details](SETUP.md#download-a-hugging-face-model)
for revision pins, supported formats and trust limits. After
[optional runtime setup](SETUP.md#optional-image-and-vision-runtimes), you
can generate an image and inspect it with a different model.

```sh
./axiom image 'A red canoe on a still lake at dawn' --model flux2-klein-4b-q4 --output canoe.png
./axiom vision canoe.png 'What is reflected in the water?' --model qwen35-4b
```

For a public Hugging Face image model, use `--kind image`. Axiom checks
the pipeline, selects MFLUX or Diffusers and estimates memory before
downloading weights. On a 16 GB Mac, start at 512 × 512.

```sh
./axiom models download stable-diffusion-v1-5/stable-diffusion-v1-5 --kind image --as sd15 --dry-run
./axiom models download stable-diffusion-v1-5/stable-diffusion-v1-5 --kind image --as sd15
./axiom image 'A lighthouse above the surf' --model sd15 --output lighthouse.png
./axiom models use image sd15
```

The last command makes `sd15` the default for future images. See
[image formats and memory limits](SETUP.md#generate-a-png) before choosing a repository.

## Edit a photo or generate variations

With the [image runtime](SETUP.md#generate-a-png) and the default Klein
model installed, try a reference edit. These commands use a local photo
called `cup.png`. The first produces two variations. The second uses a
same-size mask to keep the background unchanged at the working resolution.

```sh
./axiom image 'Change the cup to deep red. Keep the angle and lighting.' \
  --model flux2-klein-4b-q4 --reference cup.png --count 2 --seed 139 --output red.png
./axiom image 'Change the cup to green ceramic' --model flux2-klein-4b-q4 \
  --input cup.png --mask cup-mask.png --output green.png
```

The variations use seeds 139 and 140 and save as `red-01.png` and
`red-02.png`. A white mask selects pixels for editing, black protects
them and gray blends the result. Use a new filename for each run.

For a different style, start from the photo with `--input` and raise
`--strength` for a larger change. Use `--dry-run` to check the proposed
size, memory budget and filenames before loading the model.

```sh
./axiom image 'A watercolor painting on textured paper' --input cup.png \
  --strength 0.75 --output watercolor.png --dry-run
./axiom image --input cup.png --upscale 2 --output large.png
```

The second command uses Lanczos resizing without loading a model. See
[image editing and generation controls](SETUP.md#edit-and-upscale-images)
for outpainting, negative prompts, local LoRA adapters and model limits.

## Route tasks to installed models

Use `--route` for a single invocation. Axiom never downloads a model or changes
a saved choice while routing.

```sh
./axiom chat --route --profile low
./axiom code ./project src/totals.php 'Fix the rounding error' --route
./axiom agent ./project 'Review checkout totals' --route
```

- Coding requests and single-file edits prefer `qwen3-4b`. General chat,
  tool-enabled chat, repository agents and single-file repair attempts prefer
  `qwen35-4b`. If only one of these two is installed, Axiom can use it for
  both roles. If neither is installed, it uses the task's saved choice.
  A failed integrity check stops the request.
- Local chat uses the request, API names and filenames. For short follow-ups
  like “Make it handle empty input too”, it can consult the last two user
  turns. A language change takes priority over an older example. Ambiguous
  requests can still be misclassified. A switch clears the prompt
  cache and releases weights before loading the next model. Conversation
  history stays in the thread. Use `/model KEY` to stop routing and pin a model.
- Use either `--route` or `--model KEY`. Shared daemons serve one model, so
  omit `--use-daemon` when routing. `--route` never grants tool permission.

Chat, code and agent prompts can include up to three of the 47 [bundled
reference notes](axiom_knowledge.py) covering Blender, WordPress, PHP, Python
and JavaScript. Qualified calls like `json.loads` take priority over broad
topics. For a single-file edit with no matching note in the request, Axiom
also checks the supplied source for API clues. The 700-character
budget is separate from existing skill sheets and project context. The notes
are a small curated reference and may miss synonyms or version-specific behavior.
No online lookup, embedding model or index of private files is required.

## Chat with Axiom

From the repository directory, run:

```sh
./axiom chat
```

Use `/help` for commands, `/status` for resource readings and `/quit` to exit.
Use `/models` to see the current model, installation status and defaults.
In local chat, `/model KEY` switches to another installed model for the
rest of the session. For example, `/model qwen35-2b` keeps the thread
open and leaves saved defaults unchanged. With `--use-daemon`, Axiom prints
a command to resume separately and leaves the shared model running.

Shared-daemon sessions reuse one resident model, but each generation has its
own messages and cancellation request ID. The daemon serializes admitted
inference, reports queued requests as busy, and refuses unload until queued
generation and cleanup finish. A scoped cancellation does not cancel other
requests. An operator cancellation without an ID targets only the currently
running generation. An in-progress model load or
backend step may finish, but a cancelled load never enters generation.
Restart an existing daemon before using the updated lifecycle controls.

Chat streams responses on the GPU by default. CPU inference
(`--device cpu`) can be much slower. MLX startup may still require Metal.
The reply limit defaults to 1,024 tokens. Set `--max-tokens` from 1 to 4,096,
leaving room for the prompt in the selected profile.

### Check a calculation or look up an API

Inside chat, try these commands. They print local results without generating
a reply, adding a conversation turn or changing the last answer.

```text
/calc ceil(143 / 12) * 2
/calc (0.1 + 0.2) / 3
/solve What date is 3 days after March 30, 2027?
/solve Busy from 10:00 to 11:00. Earliest 30-minute slot from 09:45?
/solve Build takes 8 minutes. Test takes 5 minutes. Test needs Build. Minimum time?
/lookup Promise.all
/lookup WordPress permission_callback
```

`/calc` returns exact decimals or fractions. It accepts decimal numbers,
parentheses, `+ - * / // %`, `abs`, `floor`, `ceil`, `min` and `max`.
Here `%` means remainder. Expressions are limited to 256 characters,
96 syntax nodes and 256-bit intermediate numerators and denominators.
`/lookup` searches only the bundled notes and shows their source labels.

`/solve` shows a candidate and the reasoning behind it. The examples above
return `2027-04-02`, `11:00` and `13`. Ask one short English question at a
time (up to 1,024 characters). Use ISO or English month dates, 24-hour
times and explicit units. Meetings can touch at a boundary. Task schedules
assume unlimited parallel workers and require each dependency to finish
before its dependent starts. Simple ordering, repeated counts, retries and
two-plan cost comparisons are also supported.

The parser recognizes a limited range of wording. It can miss a condition.
Check the displayed assumptions before relying on a result. For unsupported
requests, simplify the question or supply an expression to `/calc`.

Try these additional questions.

```text
/solve How many minutes elapsed from 10:00 to 11:00 the next day?
/solve A is second. C immediately follows A. B before A. Give the letters in order.
/solve Start with 2,4,9. Double each number. Reverse the list. Reply with comma-separated numbers.
```

The results are `1500`, `BAC` and `18,8,4`. Working-day offsets count
Monday through Friday without a holiday calendar. For complex orderings
Axiom checks up to seven labels and 24 constraints, requiring a unique
solution. Simple precedence chains can have up to 26 single-letter labels.
List transformations support up to ten steps.

For word problems, use `./axiom chat --route`. The local solver can suggest
a result even when thinking is active. If no plan matches and thinking is
off, the model can propose arithmetic or a task graph. Axiom checks the
arithmetic or computes the longest dependency path, then supplies a hint
when space permits. It can repair a single missing closing parenthesis.
A valid operation can still represent the wrong question. Only the final
answer is shown. Use `/calc` when you know the expression.

These checks need at least 128 reply tokens and skip coding requests, tool
sessions and continuations. The optional model pass uses only the current
message and at most one quarter of the reply budget, capped at 96 tokens.

Thinking defaults to `off`. Use `--thinking auto` for selected prompts or
`--thinking on` to request it explicitly. On Qwen templates that open a
thinking block and support a single closing token, Axiom reserves half the
reply budget for the visible answer. Some templates ignore the thinking
option. In the [local comparison](evals/ASSISTED.md) automatic thinking
was slower and less accurate on short reasoning questions.

### Resume a conversation

**Chat history is saved locally.** Axiom stores messages, tool feedback, a
summary, a title derived from the first prompt, the project folder, tool
permissions and the last saved script selection in `local/threads.db` under
the Axiom installation. Use `/threads` to find a thread ID and
`./axiom chat --thread ID` to resume it. `/clear` deletes this thread's
messages, summary, derived title and script selection, and clears its prompt
cache. It keeps the project and permission settings and leaves files on disk.

Restart open sessions and the shared daemon when upgrading to 3.2.0.
For short follow-ups, Axiom can use recent user messages to recognize
list edits, corrections and code-word mappings. It uses up to six recent
messages to select these hints. Starting a message with “New topic”
suppresses these hints for that turn. It keeps the conversation history.
Use `/thread new` for a separate conversation.

### Reorder a list or undo part of a change

Start with an explicit list or order. Send each line as a separate message.

```text
Remember my queue is red, blue, teal, gold. Reply only OK.
Move gold before blue. Swap the first and last items.
Undo the move of gold. Show the queue.
```

The swap still applies to red and teal. The resulting order is teal,
blue, red, gold. For quantities, try another thread.

```text
I have 3 apples and 5 pears. Reply only OK.
Double the pear quantity, then add two apples.
Triple apples.
Undo the addition of apples. Show the totals.
```

The addition is canceled before the tripling, leaving 9 apples and
10 pears. This works on conversation data only. It cannot reverse
tool actions, purchases or file changes.

Axiom can reconstruct an order from up to 16 recent messages, using
only user turns. It supports short English instructions, distinct
single-word labels, whole quantities and up to 24 entries. It can also
reverse a row, move items before or after a named neighbor and
track simple properties or locations, such as “The key is in the drawer
and the pen is on the desk.” Keep one property per object. For a
recognized sequence it adds the calculated state to the model input
for that reply. The saved user text stays unchanged. Tool mode, code
requests and continuations skip this step. Ambiguous or unsupported
edits can fall back to ordinary chat. Check the result before relying
on it, especially for long threads or repeated names.

### Continue a saved conversation

As earlier messages leave the context, Axiom reserves part of its short
summary for recent corrections and constraints. It can miss a correction
or flag a long instruction as omitted. Restate critical details as needed.
If another Terminal changes your thread, Axiom stops the stale operation.
Use `/thread ID` to reload,
check the active project and permissions, then retry. New replies remember
where they reached the token limit. After a restart, `/continue` can resume
the reply and `/save` can use the complete code block across fragments.
Older replies lack this information. A continuation cannot run a tool. If
the previous fragment no longer fits, try a larger profile or fewer output
tokens.

Start a new project session with `./axiom chat --project /path/to/project --tools`.
Read the project and approval mode shown at startup or after `/thread ID`.
The destination thread's saved mode applies. New threads ask for permission
unless started with `--auto`. Use `/mode ask` or `/mode auto` to change the
current thread. Structured tools are optional. With tools enabled, file reads
and searches can run without a prompt.

`/save` writes the last Python block to `local/thread_<id>_script.py` under
the active project. Use `/save path.py` to choose another project file.
`/check` and `/blender` use the saved selection. If the file changed or
the selection is unknown, review it and give an explicit path or save again.

When a check fails, you can ask for a repair. Axiom gives the local model
the full UTF-8 script (up to 12,000 bytes) and a bounded diagnostic with tools
disabled. The repair prompt and response stay out of the saved conversation.
Inspect the diff for missing behavior. A syntax check alone cannot detect it.
Even in auto mode you must approve the replacement. For Blender, approval
permits one sandboxed run of the candidate. Axiom replaces the script only
after a successful run and a final check that the original is unchanged.

The normal profile allows 8,192 tokens including the response. The low and
high profiles allow 4,096 and 16,384 respectively, capped by the model.
The default `auto` profile adapts to the power mode and available readings. Chat summarizes older complete exchanges to fit the current turn.
It rejects messages over 65,536 characters or too large to fit on their own.

Local chat caches one prompt prefix in memory. `/unload` releases the model
and cache. The next message reloads the weights. With `--use-daemon`,
sessions share a single model and `/unload` affects all clients. A busy
server refuses unload. If the selected model, snapshot or device differs
from the running server, use a matching configuration or omit `--use-daemon`.
Cancellation takes effect between generated tokens.

### Memory and power modes

Use `--power` with `chat`, `daemon`, `code`, `agent`, `image` or `vision`.
The setting lasts for one invocation. Axiom keeps your model selection.

| Mode | Chat context with `--profile auto` | Behavior |
| --- | --- | --- |
| `eco` | Up to 4,096 tokens | Process the prompt in 128-token chunks and release chat weights after the reply. |
| `balanced` (default) | Up to 8,192 tokens | Keep the model available between turns while resources permit. |
| `performance` | Up to 16,384 tokens | Allow longer chat context when the model and system have room. |

```sh
./axiom doctor
./axiom chat --power eco
./axiom agent ./project 'Review the checkout totals' --power balanced
```

`./axiom doctor` reports the planning budget. A 16 GB Mac gets a 12 GiB
model budget, leaving 4 GiB for the system and other applications.
Axiom estimates whether the weights and working memory will fit before
downloading a new model and again when selecting it for inference.
It can lower the context ceiling or suggest a smaller model or image.
See [how the estimates work](SETUP.md#unified-memory-guidance).

Use `/status` in chat to see current readings. Axiom samples thermal state,
Low Power Mode, CPU load, MLX working set, system memory and swap. It
reduces prompt chunks and context under pressure, including when swap
grows by 128 MiB within 30 seconds in a session. The low profile caps
even an explicit high profile and limits image generation to 262,144 pixels
(e.g. 512 × 512). Critical thermal state or a reported memory-free
percentage below 8 pauses new inference. Shorten a prompt, free memory
or retry later. These readings are estimates. They cannot guarantee
responsiveness or fit on a 16 GB Mac.

A single installation coordinates model loads across Terminal windows.
When another task requests memory, idle chat or daemon sessions release
weights and reload on the next turn. Active inference finishes normally.
A waiting command gives up after eight seconds and can be retried.
`--idle-timeout 0` disables the timer only. Separate installations, older
processes and other apps do not participate. Restart older sessions after
updating. MLX uses the selected GPU or CPU. Axiom does not run inference
on the Neural Engine.

### Set up chat on this Mac

Run `./setup.sh` from the repository root (see [`SETUP.md`](SETUP.md) for
manual setup, version pins, `--skip-model`, `--check`, and `AXIOM_CHAT_PYTHON`).

## Project briefs

Use a folder of local project notes to draft a brief.

Requires Python 3.10 or newer. From the repository directory:

```sh
./axiom brief /path/to/notes --output /path/to/project-brief.md
```

1. Enter the topics the brief should cover, for example `launch date, budget`.
   Review the draft that appears.
2. Change the requirement mid-session by entering a replacement focus, such as
   `Actually, focus on staging access and data retention instead`. The CLI
   replaces the old focus and builds a fresh draft.
3. Use `/preview` to refresh the draft, `/save` to save and exit, or `/quit`
   to exit without saving. Choose a new filename in an existing directory.

Use specific words from the notes and separate topics with commas. The
workflow recursively reads up to 200 UTF-8 Markdown or text notes, each up to
128 KiB. It quotes up to two matching excerpts per topic and reports missing
evidence. Each citation includes the note path and line numbers. Relative
links point from the saved brief to the source files. Line navigation depends
on your Markdown viewer.

When evidence scores tie, Axiom favors an exact phrase in the body, then
more matching words and a shorter span between them. It can miss
synonyms and return passages that share words with the request. When notes
disagree, review the sources to decide which applies. This command runs
locally on the CPU with Python's standard library. It uses no model weights
or network calls. Runnable earlier Axiom chat experiments and checkpoints live
separately from this source repository.

Notes and saved briefs can live outside the checkout. If you prefer to keep
them in the checkout, place them under the gitignored `local/` directory.

## Check Python syntax

Run `./axiom check-python path/to/script.py` on a regular file up to 1 MiB.
Axiom uses the local Python compiler without running the file or writing
bytecode. Exit status 0 means the file compiled, 1 reports a syntax error
with its filename and line, and 2 signals a usage or file problem. A syntax
check cannot catch missing imports or runtime errors.

## Verify

After setup, run these checks from the repository root on Apple Silicon.

```sh
./verify.sh
./verify.sh --bench
```

The first command checks shell syntax, the installation and hardware, compiles
Python, runs the test suites and executes handwritten Python, PHP, Node and
headless Blender examples. The second also compares cached and uncached
generation on Metal and tests code produced by the configured `code` model. Missing
runtimes appear as skips. An incomplete live model benchmark exits nonzero.
Verification runs locally. See [SETUP.md](SETUP.md) for requirements.

For the [seven-suite public pilot](evals/PUBLIC.md), use
`./axiom bench --public --check` after preparing the data. The comparison
requires both locally trained Axiom pilots and a separate raw Qwen reference.

For a broader model evaluation, run the [100-task benchmark](evals/README.md).
Use a fresh output path. Run the reference solutions first to check the
environment, then measure the installed model. An incomplete or failing
suite returns a nonzero exit status. The optional report contains model replies.

```sh
./axiom bench --check
./axiom bench --output local/workflows.json
./axiom bench --assist --output local/assisted.json
./axiom bench --transfer --assist --output local/transfer-assisted.json
./axiom bench --followup --assist --output local/followup-assisted.json
./axiom bench --reasoning --assist --output local/reasoning-assisted.json
./axiom bench --transfer294 --assist --output local/transfer294.json
```

## Optional Reason chat

### Reason 3.2

Start local chat with the experimental duration engine. No new weights
or training are required.

```sh
./axiom chat --reason3
```

```text
/reason I have 70 minutes. I work for 11 minutes then walk for 38 minutes. How many minutes are left?
/reason A takes 13 minutes. B takes 27 minutes. C takes 12 minutes. C depends on A and B. What is the earliest finish in minutes?
/reason I walk 10 minutes, then wait, then ride 15 minutes. How many minutes in all?
```

The first two answers are 21 and 39. The last question needs the length
of the wait. Include the missing facts when repeating a standalone question.

Use explicit positive integer minutes for consecutive stages, concurrent
work, remaining time, named tasks or a percentage change to one of two
durations. Reason 3.2 supports two to five tasks labeled with uppercase
letters. It can match lists of durations to tasks in order and check
whether dependencies conflict with simultaneous starts. State each
duration and prerequisite explicitly. The schedule assumes enough
workers to start each task as soon as its prerequisites finish.

For a whole-project schedule that the built-in rules cannot resolve,
Reason 3.2 can ask the local chat model to identify each task's duration
and prerequisites. This requires a chat cap of at least 64 tokens. Axiom
checks the proposed relationships against the question, then compares a
critical-path calculation with a separate simulation. If those checks fail,
it asks for clarification. For example, try this question with qwen35-4b.

```text
/reason Job A takes 6 minutes, B takes 11 minutes. The crew cannot begin B until A wraps up. How many minutes to finish the whole project at the earliest?
```

The expected answer is 17. The model can decline a schedule even when
there is enough information. Try restating each prerequisite explicitly.

When multiple plans fit, the local model can choose a numbered
option. Axiom checks the choice against the wording and computes the result
locally. A clarification asks for missing information. If requested, it can
return `UNKNOWN` instead. Always check assumptions on unfamiliar wording.

Ordinary chat is unchanged. The command disables tools for the turn and
requires a local session. For the same fallback as the [benchmark](evals/README.md#reason-32),
add `--reason-run reason297-pilot` if that adapter is installed. Without
an adapter, questions needing its agreement go to ordinary chat.
Restart without either flag to disable Reason.

### Legacy adapter

Axiom 2.9.10 introduced support for additional clock formats. You can try a local [roles-v1 adapter](tuning/README.md#operation-classification)
for one standalone question. Use a completed run name from this installation.
The example assumes you trained `reason297-pilot`. No adapter ships with the
checkout.

```sh
./axiom chat --reason-run reason297-pilot
```

```text
/reason My train was due at 23:48 and is running 27 minutes late. What is the new arrival time?
```

A checked reply appears as `axiom [Reason] > 00:15`. Use one short English
question about a clock shift, parallel jobs, score ranking or a chain of
ordering clues. Include all relevant facts in the question. The specialist
sees only this question. It receives no history, project files or tools.

Axiom can answer explicit rankings and unique before/after chains of
four to six single-letter labels directly, without loading the adapter.
Ask for the full order as joined letters. For example, try
`/reason Scores A 4 B 5 C 3 D 1. Highest first. Return only the letters.`

Axiom also handles some clock shifts directly. For example, try
`/reason What time is 17 minutes before 00:08? Reply only HH:MM.`
Use one 24-hour clock and one or two explicit minute offsets (1–99).
Use “then” for consecutive steps. For missing travel times, unspecified directions or two possibly
independent offsets, Axiom can ask a question labeled
`axiom [Clarification]`. Repeat the full request with the missing detail
when using `/reason` again. Other ambiguous shifts may go to regular chat.

For other eligible time shifts and parallel jobs, Axiom accepts a specialist reply
only when a complete plan yields the same answer as the local rules. This
agreement check is a heuristic. Both paths can misinterpret the same
wording. If the input is unsupported, the adapter is unavailable or the
checks disagree, Axiom announces the handoff and sends the original
question to regular chat with its usual context and tools disabled for
that turn. For a clock question ending in a request for only HH:MM,
regular chat may also get a short list of possible times calculated
by adding and subtracting each duration. It can still choose the wrong
direction. Regular replies do not carry the Reason label. The thread
records the question and final answer, never the hidden plan.

This option requires local chat. Omit `--use-daemon`. Axiom unloads the
chat model before loading the specialist, releases the specialist after
the attempt and reloads regular chat when needed. This adds latency.
Ordinary messages bypass Reason. Restart without `--reason-run` to disable
the command. Saved model choices do not change. See the [chat evaluation](evals/README.md#reason-chat-evaluation)
for measured coverage and limitations.

## Experimental LoRA training

Axiom 2.9.7 adds [operation classification](tuning/README.md#operation-classification).
Run `./axiom train prepare --profile roles-v1` to create its offline dataset.
The model identifies operations and the solver reads labels and numbers
from the question. You can also try it with [optional Reason chat](#optional-reason-chat).

Axiom 2.9.6 introduced the [plan extraction profile](tuning/README.md#plan-extraction).
The model translates a question into a short instruction for a local solver.
Use `./axiom train prepare --profile plans-v1` for this experiment.
Chat and the default training profile stay unchanged.

For [direct answer training](tuning/README.md#axiom-reason), use the original profile.
Run `./axiom train prepare` to generate 2,048 training examples, 64 validation
examples and 200 held-out questions locally. Start with `./axiom train validate`
to verify the files before spending GPU time. The comparison uses the same
pinned Qwen3.5 4B base with and without the adapter.

[Train a local adapter](tuning/README.md) for reasoning, JavaScript or
Blender. The [60-case comparison](evals/LORA.md) measures each specialist
against its own base model, with first attempts and retries scored separately.
The adapters are opt-in for benchmarking and leave everyday model choices
unchanged.

## License

Licensed under the [MIT License](LICENSE).

## Archived model and training source

The [model guide](model/README.md) explains how to find the earlier v2.4
decoder, training code and Core ML probe in the `archive/scratch-experiments`
tag. The current chat, code and agent commands use installed MLX models.
The brief command uses lexical retrieval.

## Review and apply a coding change

Use `code` to replace one existing UTF-8 file up to 12,000 bytes.
Use `agent` to search a project and propose exact edits to as many as
five files in one patch. Both commands default to a preview.

Add `--save-proposal` to keep the change for approval. For example, run
one of the following commands with your own paths and task.

```sh
./axiom code ./project settings.php 'Preserve null when an option exists' --save-proposal
./axiom agent ./project 'Add a shipping total helper and export it' --save-proposal
```

Copy the full 64-character proposal ID. You can review, apply and undo
that exact proposal in separate sessions without loading a model again.

```sh
./axiom patch show ./project ID
./axiom patch apply ./project ID --test 'python3 -m unittest' --test 'python3 -m doctest shipping.py'
./axiom patch undo ./project ID
```

- Saving stores the original and proposed file contents in a private
  `local/proposals/` directory under the Axiom installation. They remain
  there after undo. Keep the directory private. A normal preview saves nothing.
- Apply checks the proposal digest, project identity, target contents and
  permissions before writing. Changed files, unsafe paths and new-file
  collisions stop the operation. Review a fresh proposal if a target changed.
- To propose new text files and parent directories, use
  `agent --save-proposal --allow-create`. Review all new paths. Undo checks
  the applied state before restoring originals, removing created files and
  removing directories it created if still empty.
- Pass up to five explicit `--test` commands. They run in order after
  application, without shell expansion, and stop at the first failure.
  A failed check leaves the reviewed changes in place for inspection or
  undo. Undo covers the proposal only. It cannot reverse test side effects.
- If you already restored every original file and removed every new file
  outside Axiom, `./axiom patch reconcile ./project ID` verifies the revert
  and clears the application receipt. It leaves your project files alone.
- Writes are staged with rollback on handled errors. Keep a backup for
  crashes and avoid concurrent writers. These checks do not defend against
  a hostile process racing filesystem operations.

### How the agent works

Axiom includes a bounded excerpt from the project root's `AGENTS.md`
(fallback `CLAUDE.md`) and relevant bundled skill notes as untrusted hints.
The agent ranks explicit paths and named calls such as `round_money()`
ahead of loose matches. It looks for definitions, callers, multiline imports,
re-exports and WordPress hooks. It must read existing targets before
proposing edits. The map
samples up to 1,200 indexed entries, skipping sources over 8 KB and common
credential names. Treat this as a search aid. Keep secrets out of the
project and review each diff.

The agent has up to nine model actions. It can search, read, patch, ask
for clarification or finish. It cannot choose commands to run. Each search
scans at most 1,200 text files and 16 MiB. The context ceiling for `code`
and `agent` is 8,192 tokens, subject to the installed model and current
resource limits. Python and JSON candidates get syntax checks. Preview,
direct apply and repair check top-level Python imports like
`from .rates import price` when both files are edited. Dynamic bindings,
wildcard imports, conditional definitions and unedited callers can escape
these checks.
Run the project's own tests to verify behavior.

For an isolated preview, `agent --worktree /path/to/new-directory`
creates a detached checkout of the project repository's HEAD. This
excludes uncommitted files. The checkout remains available for review
and any saved proposal belongs to that checkout.

### Apply immediately

The existing `--apply` option generates and writes a fresh change without
waiting for approval. It cannot reuse a previous preview. With `agent
--apply`, a failed test can trigger one model repair using bounded test
output followed by another run of the supplied checks. Only exit codes
1 through 123 qualify. Timeouts, launch failures and signal exits stop
the run. After each test, `agent`, `code` and `patch apply` recheck every
applied target. A file changed by a test, formatter or other writer stops
further edits even when the test returned success.

For a single file, add `--repair` only if you want Axiom to write a second
version after a failed test. Use a disposable checkout or save your work first.
The commands run with your normal permissions and can run twice.

```sh
./axiom code ./project shipping.py 'Fix the fee calculation' \
  --route --apply --repair --test 'python3 -m unittest test_shipping'
```

A test exit code from 1 through 123 triggers at most one repair. The model gets
the applied file and a bounded excerpt from the failed check. Axiom checks
the target for changes, reviews the new candidate, then reruns the original
checks from the beginning if it writes the repair. A changed target, invalid
candidate, timeout or launch failure stops the operation. Without `--route`,
the repair uses the same model. A failed run can leave the last edit in place.
Direct writes have no proposal or automatic undo. For review before writing,
use `--save-proposal` and `patch apply` instead.

## Chat flags & slash commands

```sh
./axiom chat --use-daemon --tools --profile auto --thinking auto
```

| Flag | Default | Purpose |
| --- | --- | --- |
| `--model <key>` | Saved `chat` choice | Use an installed chat model for this session |
| `--route` | off | Choose a model locally for each new request |
| `--use-daemon` | off | Share one loaded model across Terminal sessions via `./axiom daemon` |
| `--tools` | off | Enable structured JSON tool calling (`search_files`, `read_file`, `save_script`, `check_python`, `run_blender`, `inspect_image`, `ask_user`) |
| `--project DIR` | current directory for new threads | Select project files and instructions. Must match the stored directory on resume. |
| `--auto` | off | On a new thread, auto-approve `save_script` and `run_blender` tool calls |
| `--power` | `balanced` | Use `eco`, `balanced` or `performance` for this session |
| `--profile` | `auto` | Context ceiling profile: `low` (4K), `normal` (8K), `high` (16K), or `auto` |
| `--thinking` | `off` | Adaptive reasoning toggle: `off`, `on`, or `auto` |
| `--idle-timeout` | `120` | Seconds idle before unloading model weights (`0` disables) |
| `--thread <id>` | new | Resume a persistent SQLite task thread (`local/threads.db`) |

In-chat commands include `/reason QUESTION` (opt-in), `/calc EXPRESSION`, `/solve QUESTION`, `/lookup TOPIC`, `/continue`, `/save [path]`, `/check [path]`, `/blender [path]`, `/threads`, `/thread <id|new>`, `/models`, `/model KEY`, `/mode ask|auto`, `/status`, `/unload`, `/clear`, `/help` and `/quit`.

## Running generated code

Chat's Blender runner and the [execution checks](evals/run_eval.py) require
macOS `/usr/bin/sandbox-exec`. If the sandbox cannot start, execution stops.
The child runs in a temporary directory with restricted reads, writes and
network access. It cannot rely on project files or the caller's environment.
Review scripts before running them. The sandbox has no disk quota.

For Blender previews, set `scene.render.filepath = os.environ["AXIOM_PREVIEW_PATH"]`
after importing `os`, then render with `write_still=True`. Chat reports a new
`render-*` folder beside the script for exported assets. The creative loop
checks each iteration's private preview before replacing the previous file.
The export limit is 128 supported files totalling at most 512 MiB per run.

The `--test` commands you provide to `code`, `agent` and `patch apply` run with your normal
user permissions. Only use them with a project and test command you trust.
