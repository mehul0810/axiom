"""Manage local models. Only an explicit download contacts Hugging Face."""

import argparse
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile

import axiom_hub as hub
import axiom_models as registry
import axiom_image_models as images

# Native architectures supported by the pinned MLX runtimes. No repository Python.
TEXT_TYPES = {
    "qwen2", "qwen2_moe", "qwen3", "qwen3_moe", "qwen3_next", "qwen3_5", "qwen3_5_moe",
    "llama", "mistral", "phi3", "gemma", "gemma2", "gemma3", "gemma3_text",
}
VISION_TYPES = {"qwen2_vl", "qwen2_5_vl", "qwen3_vl", "qwen3_5", "qwen3_5_moe", "gemma3"}


def _source(name, alias, revision, kind):
    catalog = registry.load_registry()["models"]
    if "/" in name:
        repo = hub.validate_repo(name)
        key = next((k for k, spec in catalog.items() if spec["repo"].lower() == repo.lower()), None)
        if key is None and not alias:
            installed = registry._catalog()["models"]
            if any(m["repo"].casefold() == repo.casefold() for m in installed.values()):
                key = registry._lookup(installed, repo)
                catalog[key] = installed[key]
    else:
        key = registry.validate_key(name)
        if key not in catalog:
            # An already-installed local name also supports idempotent downloads.
            _, spec = registry.get_model(key)
            catalog[key] = spec
    revision = hub.validate_revision(revision)
    if key:
        spec = catalog[key]
        if alias is not None and alias != key:
            raise ValueError(f"This repository has a catalog name. Use {key}.")
        expected = registry.model_kind(spec)
        if kind and kind != expected and kind not in spec["capabilities"]:
            raise ValueError(f"{key} is a {expected} model, incompatible with --kind {kind}.")
        pin = registry.pinned_snapshot(key)[0] if spec.get("pinned_eval") else spec.get("revision")
        if pin and revision and revision != pin:
            raise ValueError(f"{key} requires revision {pin}. Use a different --as name for other custom revisions.")
        return key, spec["repo"], pin or revision, expected, spec
    if kind != "image" and repo.lower().startswith(("mflux-community/", "black-forest-labs/")):
        raise ValueError("Use --kind image to check this image repository.")
    default_key = re.sub("[^a-z0-9_-]+", "-", repo.lower()).strip("-_")
    key = registry.validate_key(alias if alias is not None else default_key)
    if key in catalog:
        raise ValueError(f"Name {key} is reserved for {catalog[key]['repo']}. Choose another --as name.")
    return key, repo, revision, kind or "text", {}


def _check_names(files, kind):
    if kind == "image":
        required = {"tokenizer/chat_template.jinja", "tokenizer/tokenizer_config.json", "tokenizer/tokenizer.json"}
        required.update(f"{part}/model.safetensors.index.json" for part in ("transformer", "text_encoder", "vae"))
    else:
        required = {"config.json", "tokenizer_config.json"}
        if not {"tokenizer.json", "tokenizer.model"}.intersection(files):
            raise ValueError("The repository needs a tokenizer.json or tokenizer.model.")
        if not any(re.fullmatch(r"model[^/]*\.safetensors", name) for name in files):
            raise ValueError("Choose an MLX snapshot with model*.safetensors weights.")
    if missing := required.difference(files):
        raise ValueError(f"Incomplete {kind} model. Missing: {', '.join(sorted(missing))}.")


def _check_shards(folder):
    for index in folder.rglob("*.safetensors.index.json"):
        mapping = registry.read_object(index).get("weight_map")
        available = {file.name for file in index.parent.glob("*.safetensors")}
        if not isinstance(mapping, dict) or not mapping or any(
                not isinstance(name, str) or name not in available for name in mapping.values()):
            raise ValueError(f"Invalid or missing weight shards in {index.name}.")


def _inspect(folder, plan, kind):
    """Check small, verified configuration files before downloading weights."""
    config = registry.read_object(folder / "config.json")
    tokenizer = registry.read_object(folder / "tokenizer_config.json")
    if any(obj.get("model_file") or obj.get("auto_map") for obj in (config, tokenizer)):
        raise ValueError("Repositories requesting custom Python code are unsupported.")
    template = tokenizer.get("chat_template")
    if not ((isinstance(template, str) and template.strip()) or "chat_template.jinja" in plan["files"]):
        raise ValueError("This model has no chat template. Choose a chat or instruct snapshot.")
    family = config.get("model_type")
    if not isinstance(family, str) or family not in (VISION_TYPES if kind == "vision" else TEXT_TYPES):
        raise ValueError(f"Unsupported {kind} model architecture. Choose a compatible MLX snapshot.")
    supports_images = bool(family in VISION_TYPES and config.get("vision_config") and
                           {"preprocessor_config.json", "processor_config.json"}.intersection(plan["files"]))
    if kind == "vision" and not supports_images:
        raise ValueError("The vision model needs a vision configuration and an image processor.")
    text = config.get("text_config", config)
    context = text.get("max_position_embeddings", 8192) if isinstance(text, dict) else None
    if type(context) is not int or context < 512:
        raise ValueError("Invalid model context length.")
    return {"max_context": min(context, 16384), "vision": supports_images}


def _preflight(plan, kind):
    _check_names(plan["files"], kind)
    if kind == "image":  # Pinned legacy Klein exports have a fixed catalog recipe.
        return {}
    subset = {name: plan["files"][name] for name in ("config.json", "tokenizer_config.json")}
    size = hub.manifest_size(subset)
    if size > 8 * 1024**2:
        raise ValueError("Model configuration exceeds 8 MiB.")
    with tempfile.TemporaryDirectory(prefix="axiom-config-") as tmp:
        folder = Path(tmp).resolve()
        hub.download_plan({**plan, "size": size, "files": subset}, folder)
        return _inspect(folder, plan, kind)


def _existing(key, repo, revision, kind):
    try:
        _, spec = registry.get_model(key)
    except ValueError:
        return False
    folder = registry._location(key, spec)
    if not folder.exists():
        return False
    if spec["repo"].casefold() != repo.casefold() or registry.model_kind(spec) != kind:
        raise ValueError(f"Name {key} is already in use. Choose a different --as name.")
    _, _, installed = registry.resolve_model_path(key)
    if revision and installed.get("revision") != revision:
        raise ValueError(f"Another revision is installed as {key}. Existing files were left intact.")
    return True


def install(name, *, alias=None, revision=None, kind=None, dry_run=False):
    key, repo, revision, kind, spec = _source(name, alias, revision, kind)
    if _existing(key, repo, revision, kind):
        print(f"Already installed: {key} ({repo}). No files changed.")
        return key
    pinned = bool(spec.get("pinned_eval"))
    parent = registry._directory(registry.MODELS_DIR if pinned else registry.LIBRARY)
    dest = parent / key
    if dest.is_symlink() or dest.exists():
        raise ValueError(f"Existing model directory left unchanged: {dest}.")
    plan = hub.plan_download(repo, revision, kind=kind)
    if kind == "image" and not spec:
        plan, profile = images.preflight(plan, registry.read_object)
        properties = {"image": profile}
    else:
        properties = _preflight(plan, kind)
    if kind == "image":
        profile = properties.get("image", spec)
        family = profile.get("family", "flux2-klein-4b")
        bits = f" {profile['bits']}-bit" if profile.get("bits") else ""
        budget = images.check_memory(plan["size"])
        disk = (plan["size"] + images.GIB) / images.GIB
        available = shutil.disk_usage(next(p for p in dest.parents if p.is_dir())).free / images.GIB
        print(f"Image: {profile.get('backend', 'mflux')} / {family}{bits}. "
              f"Estimated working set at 512x512: {images.memory_estimate(plan['size']) / images.GIB:.2f} GiB "
              f"of a {budget:g} GiB budget. Disk required: {disk:.2f} GiB ({available:.2f} GiB free).")
        if dry_run and available < disk:
            print("Insufficient disk space. Free more storage before downloading.", file=sys.stderr)
    print(f"{key} · {kind} · {repo}\nRevision: {plan['revision']}\n"
          f"{len(plan['files'])} files · {plan['size'] / 1024**3:.2f} GiB · {dest}", flush=True)
    if dry_run:
        return key
    with registry.library_lock():
        if dest.is_symlink() or dest.exists():
            raise ValueError(f"Another download already created {dest}. No files replaced.")
        parent.mkdir(exist_ok=True)
        # Leave working space for the OS and the transaction's small metadata files.
        if shutil.disk_usage(parent).free < plan["size"] + 1024**3:
            raise ValueError("Not enough disk space for this snapshot plus 1 GiB free.")
        with tempfile.TemporaryDirectory(prefix=".install-", dir=parent) as tmp:
            root = Path(tmp)
            snapshot = root / "snapshot"
            snapshot.mkdir()
            def progress(index, count, filename, size):
                print(f"[{index}/{count}] {filename} ({size / 1024**2:.1f} MiB)", flush=True)

            hub.download_plan(plan, snapshot, progress=progress)
            _check_shards(snapshot)
            if "image" in properties:
                images.verify(snapshot, plan, properties["image"], registry.read_object)
            if pinned:
                registry.verify_pinned(key, snapshot)
                ready = snapshot
            else:
                record = {**plan, **properties, "key": key, "kind": kind, "version": 1}
                (root / "install.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
                ready = root
            if dest.exists() or dest.is_symlink():
                raise ValueError("Destination appeared during download. No files replaced.")
            ready.rename(dest)
    print(f"Installed and verified {key}. Defaults unchanged.")
    return key


def show_list(args):
    rows = [row for row in registry.list_models()
            if (not args.installed or row["installed"])
            and (not args.purpose or args.purpose in row["capabilities"])]
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    print(f"{'MODEL':<24} {'STATE':<12} {'DEFAULT FOR':<24} REPOSITORY")
    for row in rows:
        state = "local" if row["installed"] else "available"
        detail = f" ({row['backend']}/{row['family']})" if "backend" in row else ""
        print(f"{row['key']:<24} {state:<12} {','.join(row['defaults']) or '-':<24} {row['repo']}{detail}")
    print("Use ./axiom models verify NAME to check local files.")


def main():
    parser = argparse.ArgumentParser(prog="axiom models", description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command")
    listing = commands.add_parser("list", help="show catalog and local models")
    listing.add_argument("--for", dest="purpose", choices=registry.PURPOSES)
    listing.add_argument("--installed", action="store_true")
    listing.add_argument("--json", action="store_true")
    commands.add_parser("defaults", help="show the model chosen for each command")
    download = commands.add_parser("download", help="install a public Hugging Face snapshot")
    download.add_argument("name", help="catalog name or Hugging Face OWNER/REPOSITORY")
    download.add_argument("--as", dest="alias", help="short local name for a new repository")
    download.add_argument("--kind", choices=("text", "vision", "image"), help="defaults to catalog type or text")
    download.add_argument("--revision", help="full commit hash (default: resolve current revision once)")
    download.add_argument("--dry-run", action="store_true", help="show files and size without downloading weights")
    verify = commands.add_parser("verify", help="check local weights and file integrity")
    verify.add_argument("name")
    use = commands.add_parser("use", help="save a default for one command")
    use.add_argument("purpose", choices=registry.PURPOSES)
    use.add_argument("name")
    reset = commands.add_parser("reset", help="restore the built-in choice for one command")
    reset.add_argument("purpose", choices=registry.PURPOSES)
    args = parser.parse_args(sys.argv[1:] or ["list"])
    try:
        if args.command == "list":
            show_list(args)
        elif args.command == "defaults":
            for task, name in registry.defaults().items():
                print(f"{task:<8} {name}")
        elif args.command == "download":
            install(args.name, alias=args.alias, revision=args.revision, kind=args.kind, dry_run=args.dry_run)
        elif args.command == "verify":
            key, folder, spec = registry.resolve_model_path(args.name)
            if folder.parent == registry.MODELS_DIR and not spec.get("pinned_eval"):
                parser.exit(1, f"{key} is a legacy installation without checksums. File presence only.\n")
            print(f"Verified {key} ({spec['repo']} at {spec['revision']})\n{folder}")
        else:
            selected = registry.set_default(args.purpose, args.name if args.command == "use" else None)
            print(f"Default for {args.purpose}: {selected}")
    except (OSError, ValueError, ImportError, RuntimeError, RecursionError) as error:
        parser.exit(2, f"Axiom models: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Model operation interrupted.\n")


if __name__ == "__main__":
    main()
