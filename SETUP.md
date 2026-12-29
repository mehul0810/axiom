# Axiom Setup & Compatibility Guide

This guide covers setting up Axiom from a fresh clone on Apple Silicon.

## Quick start (Apple Silicon Mac)

```sh
git clone https://github.com/mehul0810/axiom.git
cd axiom
./setup.sh
./axiom chat
```

`./setup.sh` performs the following steps.

1. Checks that you are running **macOS on Apple Silicon (`arm64`)**.
2. Finds **Python 3.11 or newer** (prefers `python3.11`, falls back to `python3`).
3. Creates `local/qwen-env/` and installs the pinned dependencies from
   [`model/qwen_eval/requirements-chat.txt`](model/qwen_eval/requirements-chat.txt).
4. Uses the model manager to check memory and disk space, then downloads
   the pinned `mlx-community/Qwen3.5-4B-4bit` snapshot
   (`revision 0e7ffd5c629ef7719d4cbc04069232580bfa9d9c`, ~3.1 GB) into
   `local/qwen-models/qwen35-4b/` and verifies every file checksum.

The offline setup check verifies your environment and the original
`qwen35-4b` snapshot regardless of your saved task defaults.

```sh
./setup.sh --check
```

To start with a different model, install just the main environment, then
[download a model](#download-a-hugging-face-model).

```sh
./setup.sh --skip-model
./setup.sh --check --skip-model
```

## Requirements & compatibility

| Commands | Platform | Python environment |
| --- | --- | --- |
| `brief`, `check-python`, `patch` | macOS, Linux | 3.10+ (stdlib only) |
| `models`, `chat`, `code`, `agent`, `bench`, `daemon` | macOS Apple Silicon | 3.11+ in `local/qwen-env` |
| `image` | macOS Apple Silicon | Separate 3.13 environment with MFLUX and Diffusers |
| `vision`, chat's `inspect_image` tool | macOS Apple Silicon | Main environment plus a 3.11 worker with MLX-VLM |

### Unified memory guidance

In the [24-task text evaluation](model/qwen_eval/RESULTS.md), `qwen35-4b`
peaked at 2.75 GB MLX allocation and 3.03 GB process RSS on a 32 GB M1 Max
running macOS 27.0.1 with the [pinned dependencies](model/qwen_eval/requirements-chat.txt).
These measurements overlap. Memory use varies with context, model, image
size and other running applications. Download size alone cannot predict fit.

For a Mac with 16 GB, start with `./axiom doctor` and `./axiom chat --power eco`.
The [memory planner](axiom_memory.py) reserves 4 GiB for macOS and other
apps. If the hardware reading is unavailable, it assumes 16 GiB total.
These are planning estimates. They do not reserve physical memory or
guarantee that a workload will fit.

| Workload | Estimate in addition to the selected model files |
| --- | --- |
| Chat, daemon, code and agent | 2 GiB plus the attention cache |
| Vision | 3 GiB plus the attention cache |
| Experimental adapter training | 4 GiB plus a cache allowance for the training batch |
| Image generation | 3 GiB plus 4,096 bytes per output pixel |

The cache estimate uses two bytes per key or value element, the configured
layer count, key/value heads and head width. Missing dimensions use a
256 KiB per-token estimate. Axiom tries the model's context ceiling, then
8,192 and 4,096 tokens when those are smaller. It stops before transferring
weights or loading a model if no estimate fits. An installed model keeps
its original context metadata when you move it to a different Mac.

See [power modes and handoffs](README.md#memory-and-power-modes) for the
shared resource limits. If another running task holds the model slot,
wait for it to finish and retry. Leave the coordination files in place.
Their locks are released by the operating system when a process exits.

## Manual setup (alternative to `./setup.sh`)

```sh
python3.11 -m venv local/qwen-env
local/qwen-env/bin/python -m pip install -r model/qwen_eval/requirements-chat.txt
./axiom models download qwen35-4b
./axiom models verify qwen35-4b
```

## Find a model

```sh
./axiom models recommend --for chat
./axiom models recommend --for image --width 512 --height 512
./axiom models info qwen35-4b
./axiom models search "SmolLM3" --kind text --limit 5
./axiom models info mlx-community/SmolLM3-3B-4bit --kind text
```

`recommend` works offline. It checks the task, estimated memory and available
disk space, preferring installed models, then task defaults and smaller
working sets. It skips full weight verification. Use `info KEY` to check a
local installation or see an estimate for an uninstalled catalog model.

`search` sends your query to Hugging Face and returns up to 20 public
candidates. Tags can be inaccurate. Use `info OWNER/REPO` to check a specific
revision against the download rules. It retrieves metadata and may fetch
small configuration files. Check the reported status and license before
downloading. Pass `--kind text`, `vision` or `image` to specify the intended
use. For image models, supply the dimensions you plan to render.
All three commands accept `--json`.

## Download a Hugging Face model

Use a name from `./axiom models list` or a public, ungated `OWNER/REPO`.
For a new repository, preview the revision and size with `--dry-run`.
This contacts Hugging Face for metadata and may fetch small configuration
files. Omit `--dry-run` to download the weights. Allow at least the reported
size plus 1 GiB of free space.

```sh
./axiom models download mlx-community/Qwen3-0.6B-4bit --as qwen3-small --kind text \
  --revision 73e3e38d981303bc594367cd910ea6eb48349da8 --dry-run
```

- `--revision` takes a full commit hash. Omit it to use the catalog pin or
  resolve the current revision once. Repeating a download checks the existing
  installation and leaves it in place.
- `--as` names a new repository locally. Use 1–80 lowercase letters, digits,
  underscores or hyphens, starting with a letter or digit. Omit `--as` to
  derive the name from the repository ID. Catalog entries keep their names.
  Use distinct names for multiple revisions of a custom repository.
- `--kind` defaults to the catalog type or `text`. Use `vision` to inspect
  existing images and `image` for [text-to-image models](#generate-a-png).

Choose an MLX chat or instruct snapshot with top-level `model*.safetensors`,
a tokenizer and a chat template. The [architecture checks](axiom_model_manager.py)
accept selected Qwen, Llama, Mistral, Phi, Gemma, Cohere, Granite, LFM2,
OLMo, SmolLM3 and StarCoder2 variants for text. Vision options include
selected Qwen, Gemma, Idefics3, LLaVA, Mistral 3 and SmolVLM variants with a vision
configuration and an image processor. Sharded MLX exports need a matching
`model.safetensors.index.json`. GGUF and repositories
requiring custom Python are unsupported. Passing the checks does not
guarantee that a particular export loads or follows tool instructions.

Two small exports tested with Axiom 2.7.0 on a 32 GiB M1 Max are
Granite 4.0 for chat and SmolVLM for image questions. These examples
pin the tested revisions. The vision command needs the
[vision runtime](#ask-about-an-existing-image).

```sh
./axiom models download mlx-community/granite-4.0-350m-4bit --as granite-small --kind text \
  --revision f118e62936e8a845680a4c614997e14d7441f26e
./axiom chat --model granite-small
./axiom models download mlx-community/SmolVLM-256M-Instruct-4bit --as smol-vision --kind vision \
  --revision 69cb5195f414ceb6398c5581254673d2c6c8d0d8
./axiom vision /path/to/photo.png 'What is in the foreground?' --model smol-vision
```

Use `./axiom models list --installed --json` to see local keys and revisions.
You can select a model by repository ID if it matches exactly one key.
See [task defaults and one-run overrides](README.md#choose-a-model-for-each-task).

## Import a local model

Use a self-contained model folder with regular files. Axiom copies the
selected files into `local/models/KEY/snapshot/` and records their SHA-256
hashes in `install.json`. Keep your original export. Axiom stores a local
content identifier and does not save the source path or contact the Hub.

```sh
./axiom models import /path/to/mlx-model --as my-chat --dry-run
./axiom models import /path/to/mlx-model --as my-chat
./axiom models verify my-chat
./axiom chat --model my-chat
```

Choose a new name for each import. Allow space for the copied files plus
1 GiB. The preview checks configuration and size. Import checks the copied
weights and rejects links and incomplete shard sets. For a single MLX
`.safetensors` file, keep its config, tokenizer and chat template beside it.
For multiple shards, supply the complete folder. Use `--kind vision` for
a vision-only installation or `--kind image` for a complete supported
[MFLUX or Diffusers folder](#generate-a-png).

For a single Stable Diffusion 1.x or SDXL text-to-image checkpoint, install
the [image runtime](#optional-image-and-vision-runtimes) and a matching
Diffusers base first. This example uses the `sd15` key from the
[image setup example](#generate-a-png).

```sh
./axiom models import /path/to/custom.safetensors --base sd15 --as custom-sd --dry-run
./axiom models import /path/to/custom.safetensors --base sd15 --as custom-sd
./axiom image 'A lighthouse above the surf' --model custom-sd --output custom.png
```

The preview compares tensor names and shapes with the installed base.
Conversion uses the checkpoint's UNet, VAE and text encoder weights and
keeps the base configuration, tokenizer, scheduler and any safety checker.
Allow room for both conversion and installation. Only complete original
LDM or component-prefixed Diffusers safetensors are supported. Axiom rejects
missing or mismatched tensors, LoRA adapters and pickle files. Matching
tensor shapes cannot establish that a tokenizer or scheduler is appropriate.
Use the base specified by the checkpoint publisher.

## Manage installed models

`models storage` reports logical file sizes, retained copies, defaults and
free disk space. Use `--json` for full paths and revisions. Close active
sessions and the daemon before changing a model. Axiom refuses to switch
files during inference. Restart a command if its verified model changed.

```sh
./axiom models storage
./axiom models update qwen3-small --dry-run
./axiom models update qwen3-small
```

Use the local key of a public download, such as `qwen3-small` above.
`update` resolves the current public revision once per command. To apply
the exact revision you previewed, add `--revision` with the full commit hash.
Axiom verifies a new copy before switching, keeps the previous revision
and prints the archive ID. Saved defaults keep the same key. Catalog pins
stay fixed. To replace a local import, import a new copy under another key.

```sh
./axiom models remove my-chat --dry-run
./axiom models remove my-chat
./axiom models storage
./axiom models restore ARCHIVE_ID --dry-run
./axiom models restore ARCHIVE_ID
```

Replace `ARCHIVE_ID` with the complete ID printed by `remove`, `update` or
`storage`. **Removal frees no disk space.** It moves a verified installation
to `local/model-archive/`. If any task uses the model as its default, first
select another with `models use TASK KEY`. Restoring a removal needs the
original name to be free. Restoring an update swaps the active and retained
revisions of the same model. Repeat with the same ID to switch back.
These operations require the library and archive to share a filesystem.

## Repair a model

Repair is for public downloads. For a local import, copy the original
export again with `models import` under a new name. For a download, use
its key from `./axiom models list` or the name you chose with `--as`.
Stop sessions using the model first. Verification works offline.
Both repair commands check the original public revision on Hugging Face.

```sh
./axiom models verify qwen35-4b
./axiom models repair qwen35-4b --dry-run
./axiom models repair qwen35-4b
./axiom models verify qwen35-4b
```

The preview compares local files with fresh metadata. It can fetch small
configuration files and never downloads weights. A repair fetches only
missing or damaged files, copies verified files locally and checks the
complete staged snapshot before switching directories. Allow space for
another full copy plus 1 GiB. Healthy installations and saved defaults stay
unchanged. For image repairs, Axiom checks whether the minimum 256 × 256
size fits. Rendering still checks the actual dimensions.

When replacing a directory, Axiom prints the hidden `.repair-KEY-…` path
of the retained original. This backup uses disk space until you remove it.
To roll back, close Axiom, move the new directory aside and rename the
retained directory to the original key in the same parent folder. Run
`models verify` again. The backup includes any damage present before repair.

Pinned catalog models can be restored even if missing. Other models need
their original repository, kind and revision in `install.json`. If that
identity is lost, Axiom will not guess a revision. Download a known public
revision separately or restore your backup. The original `local/qwen-models/qwen35-9b` layout must match the pinned
11-file revision `8b2b98c00a6b4d291155e4890773ca8f769aee53`.
Run `./axiom models verify qwen35-9b` to check the bytes. Inventory shows
the expected revision only. Unexpected files, links and mismatched legacy
directories require manual inspection. Managed 9B installations continue
to use their own verified installation records.

## Optional image and vision runtimes

Install the main environment first. Run each optional setup independently
from the repository root to keep the runtime dependencies separate.

Both runtimes temporarily build Pillow from a SHA-256 pinned source archive
with the [ImageMath fix](https://github.com/python-pillow/Pillow/pull/10641).
Install Xcode Command Line Tools and ensure zlib (macOS SDK), JPEG and WebP
headers are available before building. On Apple Silicon with Homebrew, use
`brew install jpeg-turbo webp` if missing. The input tests below check all
three supported formats.

The image runtime also builds an [unmerged MFLUX patch](https://github.com/mflux-community/mflux/pull/1078)
for Hub 2.x and patched Transformers. The published 0.25.0 wheel has the
same version number but requires Hub 1.x. Use the pinned archive below
even for an existing environment. Return to release wheels once both
fixes ship and the runtime checks pass.

### Generate a PNG

The first pip command replaces any same-version MFLUX wheel that pip
would otherwise keep. Run the full dependency install immediately after it.
The 4-bit Klein model is the built-in default.

```sh
python3.13 -m venv local/image-env
local/image-env/bin/python -m pip install --force-reinstall --no-deps "$(grep '^mflux @' requirements-image.txt)"
local/image-env/bin/python -m pip install --upgrade -r requirements-image.txt
local/image-env/bin/python -m pip check
local/image-env/bin/python -m unittest -q test_image_inputs
./axiom models download flux2-klein-4b-q4
./axiom image 'A red canoe on a still lake at dawn' --model flux2-klein-4b-q4 --output canoe.png
```

To try a different public, ungated repository, use `--kind image`. Check the
model card and license before use. Preview the selected files' total size,
revision, backend, memory budget and available disk space before starting a
large transfer. If Axiom cannot read the Mac's capacity, it assumes 16 GB.

```sh
./axiom models download stable-diffusion-v1-5/stable-diffusion-v1-5 --kind image --as sd15 --dry-run
./axiom models download stable-diffusion-v1-5/stable-diffusion-v1-5 --kind image --as sd15
./axiom models verify sd15
./axiom models list --for image --installed
./axiom image 'A lighthouse above the surf' --model sd15 --seed 15 --output lighthouse.png
./axiom models use image sd15
```

Only `use` changes the saved choice. `./axiom models reset image` restores
Klein 4-bit and keeps your downloads. Use `--revision` with the full commit
hash from the preview to pin that exact export. Generation runs offline.

| Backend | Supported text-to-image exports |
| --- | --- |
| MFLUX on MLX | Indexed, quantized FLUX.2 Klein 4B and Z-Image exports with local Qwen tokenizer, transformer, text encoder and VAE. Older exports without variant metadata use the distilled Klein or Z-Image Turbo defaults. |
| Diffusers on PyTorch MPS | Standard Stable Diffusion and SDXL pipelines with a four-channel UNet, VAE, CLIP text encoder(s), tokenizer(s) and a [supported scheduler](axiom_image_models.py). Axiom prefers FP16 safetensors for each component and loads declared safety checkers. |

For Hub downloads, use complete safetensors repositories. Axiom rejects
unsupported pipelines, missing required safety checkers, adapter-only repos,
pickle-only weights and custom Python loaders. A successful preview checks
configuration only. Installation verifies file hashes and the selected
snapshot. The first render tests the actual runtime and weights.

**On a 16 GB Mac**, start with Klein 4-bit or SD 1.5 and 512 × 512.
Axiom leaves 4 GiB for macOS and other apps. It estimates the model's
working set as the selected files plus 3 GiB and 1 GiB per 512 × 512
pixels. The download check defaults to 512 × 512. To plan for a smaller
image, pass `--width 384 --height 384` on both `models download` and
`image`. These dimensions are per invocation. Axiom checks the requested
size again before rendering. Real usage varies. If memory pressure is high,
close other large apps, reduce the image size or choose a smaller model.
The 8-bit Klein catalog entry is `flux2-klein-4b-q8`.

Choose a new PNG filename or omit `--output` to save under `local/images/`.
Set `--width` and `--height` in multiples of 16 from 256 to 1,024.
Use `--steps` (1–100) and `--guidance` (0–20) for model-specific settings.
Distilled Klein uses fixed guidance 1 and Z-Image Turbo uses 0.

### Edit and upscale images

Run `./axiom image --help` for the full list of controls. Start with a local
still PNG, JPEG or WebP. Input files are limited to 32 MiB, 16,777,216
pixels and 8,192 pixels per side. Axiom applies EXIF orientation, puts
transparent source pixels on white and saves a new PNG without source
metadata or prompt text. Choose ordinary files without symlinks.

| Operation | Klein 4B | Z-Image | Stable Diffusion and SDXL |
| --- | --- | --- | --- |
| Prompt or image-to-image | Yes | Yes | Yes |
| One or two reference images | Native KleinEdit | Unsupported | Unsupported |
| Masked edits | Reference edit or image-to-image, then composite | Image-to-image, then composite | Native four-channel inpainting, then composite |
| Extend canvas | Reference edit or image-to-image | Unsupported | Native inpainting |
| Negative prompt | Unsupported | Base only | Models with classifier-free guidance |
| Local LoRA | Transformer | Transformer | UNet attention |

**Choose how to guide generation.** Use `--input` for an image-to-image
variation, or use `--reference` once or twice to condition a Klein edit.
Use one mode per command. References keep their aspect ratio and fit within
the longer side of the canvas. Klein crops the remaining partial 16-pixel
blocks at the edges. Describe what should change and what should stay.

```sh
./axiom image 'A watercolor of a blue cup on white paper' --input cup.png \
  --strength 0.75 --seed 395 --output watercolor.png
./axiom image 'Give the cup in the first photo the glaze in the second' \
  --model flux2-klein-4b-q4 --reference cup.png --reference glaze.jpg --output glazed.png
```

The canvas uses the input size where possible. Axiom fits it to the
256–1,024 pixel range and rounds to multiples of 16. Specifying one
dimension infers the other from the aspect ratio. Specifying both resizes
the entire source to those dimensions. Text and reference jobs default to
512 × 512. `--strength` is the fraction of denoising steps to run (above
0 through 1, default 0.75 for image-to-image). At least one whole step
must remain. MFLUX needs at least two steps and reserves one for the input.

**Edit a region.** Paint an opaque grayscale mask at the original photo's
display dimensions. White selects the edit, black preserves the source and
gray blends between them. To extend an image, use `--outpaint` instead of
a mask. Set a larger canvas without shrinking either side. The example
below starts with a 384 × 384 photo.

```sh
./axiom image 'Make the cup green' --input cup.png --mask cup-mask.png --output green.png
./axiom image 'Continue the sunlit tabletop on both sides' --input cup.png \
  --outpaint --width 512 --height 384 --output wide.png
```

Klein uses reference conditioning for masks and outpainting by default.
Supplying `--strength` selects its image-to-image method. MFLUX applies
the selection when combining the generated image with the source. On
SD and SDXL, the mask also guides denoising and defaults to strength 1.
Protected pixels match the prepared input exactly before optional scaling.
Outpainting centers the unscaled source and blends the join within the new
margin. Generated edges may still show seams or introduce new objects.

**Control variations.** Use `--count 1` through `8` to render consecutive
seeds, one image at a time with one model load. Axiom checks all filenames
first, then decodes and verifies every PNG before publishing any. A render
failure leaves the batch unpublished. Each final file is created separately.
If a different program claims a name during publication, previous saves
remain and Axiom reports the conflict. With `--output scene.png` the batch
uses `scene-01.png`, `scene-02.png` and so on. Omit the option to use the
seed in each filename under `local/images/`.

```sh
./axiom image 'A lighthouse at sunset' --model sd15 --negative-prompt 'fog, lettering' \
  --guidance 7.5 --count 3 --seed 42 --output scene.png
./axiom image 'A lighthouse at sunset' --model sd15 --lora ./style.safetensors \
  --lora-scale 0.7 --seed 42 --output style.png
```

Negative prompts require guidance above 1 and a compatible model.
For LoRA, choose one trusted, matching local `.safetensors` file up to
256 MiB. Scale defaults to 1 and accepts values above 0 through 2.
The adapter applies only to this run. The installed model stays unchanged.
Use direct low-rank pairs (rank 1–256, FP16, BF16 or FP32). MFLUX accepts
mapped transformer projections. SD and SDXL accept UNet attention query,
key, value and output pairs in supported PEFT, Diffusers or Kohya layouts.
Text encoder layers, unsupported fused projections, DoRA, rsLoRA and
per-layer metadata patterns are rejected. Check any required trigger words
with the adapter publisher.

**Enlarge the result.** Add `--upscale 2` or `--upscale 4` to a render, or
omit the prompt to enlarge a file without loading a model. This uses Lanczos
resampling, with a 4,096 pixel limit on each final side. For model-generated
detail, use a larger working canvas and a low denoising strength first.

```sh
./axiom image --input cup.png --upscale 2 --output large.png
./axiom image 'Blue cup with a fine ceramic glaze' --input cup.png \
  --width 768 --height 768 --steps 8 --strength 0.25 --output detail.png
```

**Preview a job.** Append `--dry-run` to inspect input compatibility,
dimensions, memory estimates, output paths and seeds. Preview verifies
the installed files without loading the model. Adapter layer matching and
actual generation still require a render. The estimate adds reference
pixels, adapter buffers and any enlarged output to the model budget.
Eco mode and the low resource profile limit the canvas and reference
images together to 262,144 pixels. Try a 256 × 256 canvas with references
on a busy Mac. Axiom checks live pressure again between images.

### Ask about an existing image

```sh
python3.11 -m venv local/vision-env
local/vision-env/bin/python -m pip install --upgrade -r requirements-vision.txt
local/vision-env/bin/python -m pip check
local/vision-env/bin/python -m unittest -q test_image_inputs
./axiom vision /path/to/photo.png 'What is in the foreground?' --model qwen35-4b
```

The `qwen35-4b` snapshot from standard setup and `qwen35-2b` both support
vision. Reuse either download or install `qwen25-vl-3b` for vision alone.
`./axiom models use vision qwen35-2b` selects the installed 2B model for
both `vision` and chat's `inspect_image` tool, independently of the chat model.

## Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `AXIOM_SETUP_PYTHON` | `python3.11` / `python3` | Interpreter (3.11+) used by `./setup.sh` to create `local/qwen-env` |
| `AXIOM_CHAT_PYTHON` | `./local/qwen-env/bin/python` | Launcher for `models`, `chat`, `code`, `agent`, `bench`, `daemon` and `vision` |
| `AXIOM_IMAGE_PYTHON` | `./local/image-env/bin/python` | Image generation |
| `AXIOM_VISION_PYTHON` | `./local/vision-env/bin/python` if present, otherwise the launcher's interpreter | Image inspection worker |
| `AXIOM_PYTHON` | `python3` | Interpreter for `brief`, `check-python` and `doctor` |

## Offline use & privacy

- Model selection, recommendations, local-key inspection, imports, verification,
  storage reports, removal, restoration and inference work offline.
  Search, public repository inspection, downloads, updates and repairs can
  contact Hugging Face, including previews. The model manager requests
  public data without sending a Hugging Face token.
- `./axiom models verify KEY` checks pinned evaluation snapshots under
  `local/qwen-models/` against [Axiom's file hashes](model/qwen_eval/speed.py).
  Other models live under `local/models/KEY/` and are checked against Hub
  metadata or local import hashes saved in `install.json`. These checks detect file
  changes. Choose publishers you trust and review each model's license.
  Legacy `local/qwen-models/qwen35-9b/` installations have only file
  presence checks and cannot pass checksum verification.
- Chat persists messages, tool feedback and thread settings in
  `local/threads.db`. See [chat history and project settings](README.md#chat-with-axiom)
  before working with private data.
- Saved [coding proposals](README.md#review-and-apply-a-coding-change)
  keep both file versions in `local/proposals/`. Tests passed to `code`,
  `agent` and `patch apply` run with your normal permissions, without a sandbox.

## Verification and optional tools

After setup, `./verify.sh` uses the installed Python environment. Install PHP
and Node on PATH and Blender on PATH or in `/Applications/Blender.app` for
all execution checks. These checks require macOS `/usr/bin/sandbox-exec`.
`./verify.sh` requires the original `qwen35-4b` installation. Add `--bench` to
exercise Metal inference and the [generated-code tasks](evals/model_bench.py)
using the configured `code` model. To override that benchmark alone, run
`local/qwen-env/bin/python -B evals/model_bench.py --model qwen35-2b`.

The [100-task suite](evals/README.md) is separate. `./axiom bench --check`
runs the reference solutions. `./axiom bench` scores the selected model.

## Earlier research

The [model guide](model/README.md) identifies the active Qwen evaluation
package and the Git archive tag for earlier experiments. Their training data
and local checkpoints are unnecessary for the current commands.

## Troubleshooting

- **`Python 3.11 or newer is required`:** Install Python 3.11 (for example,
  `brew install python@3.11`) and rerun `./setup.sh`, or set `AXIOM_SETUP_PYTHON=/path/to/python3.11`.
- **`Axiom needs the local Qwen environment`:** Run `./setup.sh --skip-model`
  (or point `AXIOM_CHAT_PYTHON` to a compatible environment).
- **Missing or damaged model files**
  Check for extra files or links and [preview a repair](#repair-a-model)
  before replacing the snapshot.
- **CPU mode is very slow:** `./axiom chat --device cpu` works as a diagnostic path,
  but Metal (`--device gpu`, the default) is strongly recommended on Apple Silicon.
- **No GPU / restricted sandbox:** MLX startup may still require Metal access even
  when `--device cpu` is selected.
- **Unit tests fail on optional Metal test:** `MetalParity` is opt-in and normally
  skipped during `python3 -B -m unittest -v`.
