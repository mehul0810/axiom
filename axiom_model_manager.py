"""Manage local models. Search, public repo info, downloads, updates and repairs use Hugging Face."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile

import axiom_hub as hub
import axiom_memory as memory
import axiom_models as registry
import axiom_image_models as images
import axiom_recovery as recovery

# Native architectures supported by the pinned MLX runtimes. No repository Python.
TEXT_TYPES = {
    "qwen2", "qwen2_moe", "qwen3", "qwen3_moe", "qwen3_next", "qwen3_5", "qwen3_5_moe",
    "llama", "mistral", "phi3", "gemma", "gemma2", "gemma3", "gemma3_text",
    "cohere", "cohere2", "gemma3n", "gemma4", "gemma4_text", "granite", "granitemoehybrid", "lfm2",
    "mistral3", "mixtral", "olmo2", "olmo3", "phi", "qwen3_vl", "qwen3_vl_moe",
    "smollm3", "starcoder2",
}
VISION_TYPES = {"qwen2_vl", "qwen2_5_vl", "qwen3_vl", "qwen3_vl_moe", "qwen3_5", "qwen3_5_moe",
                "gemma3", "gemma3n", "gemma4", "idefics3", "llava", "llava_next", "mistral3", "smolvlm"}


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
        if spec.get("source") == "local":
            raise ValueError(f"{key} was imported locally. Use models verify or import under another name.")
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


def check_mlx_shards(folder, weights):
    index = folder / "model.safetensors.index.json"
    if weights and index.is_file():
        mapping = registry.read_object(index).get("weight_map")
        if (not isinstance(mapping, dict) or any(not isinstance(v, str) for v in mapping.values())
                or set(mapping.values()) != weights):
            raise ValueError("MLX shard index does not match the local weights. Check for missing or extra shards.")
    elif len(weights) > 1 or any(re.search(r"-of-\d+\.safetensors$", name) for name in weights):
        raise ValueError("Sharded weights require a matching model.safetensors.index.json.")


def _check_shards(folder):
    check_mlx_shards(folder, {p.name for p in folder.glob("model*.safetensors")})
    for index in folder.rglob("*.safetensors.index.json"):
        mapping = registry.read_object(index).get("weight_map")
        available = {file.name for file in index.parent.glob("*.safetensors")}
        if not isinstance(mapping, dict) or not mapping or any(
                not isinstance(name, str) or name not in available for name in mapping.values()):
            raise ValueError(f"Invalid or missing weight shards in {index.name}.")


def _inspect(folder, plan, kind, *, verified_config=None):
    """Check small, verified configuration files before downloading weights."""
    from axiom_import import check_config
    config = registry.read_object(folder / "config.json")
    tokenizer = registry.read_object(folder / "tokenizer_config.json")
    if any(obj.get("model_file") or obj.get("auto_map") for obj in (config, tokenizer)):
        raise ValueError("Repositories requesting custom Python code are unsupported.")
    check_config(config)
    check_config(tokenizer)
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
    kv_bytes = memory.kv_bytes_per_token(config)
    if verified_config is not None:
        # Discovery can describe the checked revision without writing display
        # metadata to install.json or downloading the same config twice.
        verified_config.update(config)
    return {"max_context": min(context, 16384), "vision": supports_images, "kv_bytes": kv_bytes}


def _preflight(plan, kind, *, verified_config=None):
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
        return _inspect(folder, plan, kind, verified_config=verified_config)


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
    try:
        _, _, installed = registry.resolve_model_path(key)
    except (OSError, ValueError) as error:
        raise ValueError(f"{error} Check recovery with ./axiom models repair {key} --dry-run.") from error
    if revision and installed.get("revision") != revision:
        raise ValueError(f"Another revision is installed as {key}. Existing files were left intact.")
    return True


def preview(repo, revision, kind, spec, *, width=512, height=512, requested=None, info=None, verified_config=None):
    """Use the same selection and working-set estimate for info, install and update."""
    width, height = memory.image_dimensions(width, height)
    plan = hub.plan_download(repo, revision, kind=kind, **({"info": info} if info is not None else {}))
    if kind == "image" and not spec:
        plan, profile = images.preflight(plan, registry.read_object)
        properties = {"image": profile}
    else:
        properties = _preflight(plan, kind, verified_config=verified_config)
    context = min(spec.get("max_context", 16384), properties.get("max_context", 8192))
    capacity = memory.plan_model(plan["size"], requested or kind, context=context,
                                 kv_bytes=properties.pop("kv_bytes", None), pixels=width * height)
    return plan, properties, capacity


def write_record(root, key, plan, kind, properties):
    record = {**plan, **properties, "key": key, "kind": kind, "version": 1}
    (root / "install.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    if registry._read_install(key, directory=root) != record:
        raise ValueError("Staged installation record did not verify.")


def _progress(index, count, filename, size):
    print(f"[{index}/{count}] {filename} ({size / 1024**2:.1f} MiB)", flush=True)


def stage_install(root, key, plan, kind, properties, *, pinned=False, progress=_progress):
    """Prepare a complete, verified snapshot for a subsequent atomic publication."""
    snapshot = root / "snapshot"
    snapshot.mkdir()
    hub.download_plan(plan, snapshot, progress=progress)
    verify_staged(snapshot, key, plan, properties, pinned=pinned)
    if pinned:
        return snapshot
    write_record(root, key, plan, kind, properties)
    return root


def install(name, *, alias=None, revision=None, kind=None, dry_run=False, width=None, height=None):
    requested = kind
    key, repo, revision, kind, spec = _source(name, alias, revision, kind)
    if kind != "image" and (width is not None or height is not None):
        raise ValueError("--width and --height apply only to image models.")
    width, height = memory.image_dimensions(width, height)
    if _existing(key, repo, revision, kind):
        print(f"Already installed: {key} ({repo}). No files changed.")
        return key
    pinned = bool(spec.get("pinned_eval"))
    parent = registry._directory(registry.MODELS_DIR if pinned else registry.LIBRARY)
    dest = parent / key
    if dest.is_symlink() or dest.exists():
        raise ValueError(f"Existing model directory left unchanged: {dest}.")
    plan, properties, capacity = preview(repo, revision, kind, spec, width=width, height=height, requested=requested)
    if kind == "image":
        profile = properties.get("image", spec)
        family = profile.get("family", "flux2-klein-4b")
        bits = f" {profile['bits']}-bit" if profile.get("bits") else ""
        detail = f"Image: {profile.get('backend', 'mflux')} / {family}{bits}. Estimated working set at {width}x{height}"
    else:
        detail = f"Estimated working set at {capacity.context} tokens"
    disk = (plan["size"] + memory.GIB) / memory.GIB
    available = shutil.disk_usage(next(p for p in dest.parents if p.is_dir())).free / memory.GIB
    print(f"{detail}: {capacity.describe()}. Disk required: {disk:.2f} GiB ({available:.2f} GiB free).")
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
            ready = stage_install(root, key, plan, kind, properties, pinned=pinned)
            if dest.exists() or dest.is_symlink():
                raise ValueError("Destination appeared during download. No files replaced.")
            ready.rename(dest)
    print(f"Installed and verified {key}. Defaults unchanged.")
    return key


def _repair_plan(plan, kind, spec, snapshot, damaged, configs):
    """Apply the install checks using fresh, verified configuration bytes."""
    custom_image = kind == "image" and not spec
    if custom_image:
        names = images._metadata(plan["files"])
    else:
        _check_names(plan["files"], kind)
        if kind == "image":
            return plan, {}
        names = {"config.json", "tokenizer_config.json"}
    metadata = images._subset(plan, names)
    if metadata["size"] > 8 * 1024**2:
        raise ValueError("Model configuration exceeds 8 MiB.")
    recovery.assemble(metadata, snapshot, configs, damaged)
    if custom_image:
        selected, profile = images._inspect(configs, plan, registry.read_object, full=False)
        return selected, {"image": profile}
    return plan, _inspect(configs, plan, kind)


def verify_staged(folder, key, plan, properties, *, pinned=False):
    _check_shards(folder)
    if "image" in properties:
        images.verify(folder, plan, properties["image"], registry.read_object)
    elif "max_context" in properties:
        from axiom_import import check_config
        for name in plan["files"]:
            if name.endswith("config.json") and name not in ("config.json", "tokenizer_config.json"):
                check_config(registry.read_object(folder / name))
    if pinned:
        registry.verify_pinned(key, folder)


def repair(key, *, dry_run=False):
    """Restore the same name and revision. Never resolve a moving branch."""
    spec = registry.load_registry()["models"].get(registry.validate_key(key), {})
    pinned = bool(spec.get("pinned_eval"))
    with nullcontext() if dry_run else registry.library_lock():
        dest, repo, revision, kind, entry = recovery.source(key, spec)
        snapshot = dest if pinned else dest / "snapshot"
        plan = hub.plan_download(repo, revision, kind=kind)
        if plan["repo"] != repo or plan["revision"] != revision:
            raise ValueError("The Hub returned a different repository or revision.")
        print(f"Checking {key} · {kind} · {repo} at {revision}", flush=True)
        state, damaged = recovery.inventory(dest, plan["files"], pinned, verify=True)
        with tempfile.TemporaryDirectory(prefix="axiom-repair-config-") as tmp:
            configs = Path(tmp).resolve()
            plan, properties = _repair_plan(plan, kind, spec, snapshot, damaged, configs)
            damaged.intersection_update(plan["files"])
            # A Hub listing may offer several variants. The original must contain
            # only the selected files and must have stayed stable during hashing.
            if recovery.inventory(dest, plan["files"], pinned)[0] != state:
                raise ValueError("Model changed during inspection. Retry repair.")
            kv_bytes = properties.pop("kv_bytes", None)
            record = None if pinned else {**plan, **properties, "key": key, "kind": kind, "version": 1}
            # Compare JSON types too. In Python, a broken vision=1 equals True.
            if not damaged and json.dumps(entry, sort_keys=True) == json.dumps(record, sort_keys=True):
                verify_staged(snapshot, key, plan, properties, pinned=pinned)
                print(f"Verified {key}. No repairs needed.")
                return key

            context = min(spec.get("max_context", 16384), properties.get("max_context", 8192))
            capacity = memory.plan_model(plan["size"], kind, context=context, kv_bytes=kv_bytes,
                                         pixels=memory.MIN_PIXELS)
            scope = "256x256" if kind == "image" else f"{capacity.context} tokens"
            print(f"Estimated working set at {scope}: {capacity.describe()}.")
            required = plan["size"] + memory.GIB
            transfer = sum(plan["files"][name]["size"] for name in damaged)
            if damaged:
                label = "file" if len(damaged) == 1 else "files"
                print(f"{len(damaged)} missing or damaged {label} ({transfer} bytes): {', '.join(sorted(damaged))}.")
            else:
                print("Repair needed for the installation record only. All model files verified.")
            print(f"Staging requires {required / memory.GIB:.2f} GiB including 1 GiB free.")
            if shutil.disk_usage(next(p for p in dest.parents if p.is_dir())).free < required:
                if dry_run:
                    print("Insufficient disk space for repair.", file=sys.stderr)
                else:
                    raise ValueError("Not enough disk space for repair plus 1 GiB free.")
            if dry_run:
                return key
            dest.parent.mkdir(exist_ok=True)
            with recovery.staging(dest) as ready:
                folder = ready if pinned else ready / "snapshot"
                folder.mkdir(exist_ok=True)
                recovery.assemble(plan, snapshot, folder, damaged, configs=configs)
                verify_staged(folder, key, plan, properties, pinned=pinned)
                if not pinned:
                    write_record(ready, key, plan, kind, properties)
                with registry.switch_lock():
                    if (recovery.inventory(dest, plan["files"], pinned)[0] != state
                            or recovery.source(key, spec)[-1] != entry):
                        raise ValueError("Model changed during repair. Original left intact.")
                    recovery.publish(ready, dest, existing=bool(state))
                if state:
                    print(f"Original retained at {ready}")
    print(f"Repaired and verified {key}. Defaults unchanged.")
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
    import axiom_discovery
    import axiom_import
    import axiom_lifecycle

    parser = argparse.ArgumentParser(prog="axiom models", description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command")
    for module in (axiom_discovery, axiom_import, axiom_lifecycle):
        module.add_commands(commands)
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
    download.add_argument("--width", type=int, help="image width for the memory estimate")
    download.add_argument("--height", type=int, help="image height for the memory estimate")
    restore = commands.add_parser("repair", help="restore damaged files at the original public revision")
    restore.add_argument("name", metavar="KEY", help="catalog key or existing local name")
    restore.add_argument("--dry-run", action="store_true", help="check Hub metadata and configs without fetching weights")
    verify = commands.add_parser("verify", help="check local weights and file integrity")
    verify.add_argument("name")
    use = commands.add_parser("use", help="save a default for one command")
    use.add_argument("purpose", choices=registry.PURPOSES)
    use.add_argument("name")
    reset = commands.add_parser("reset", help="restore the built-in choice for one command")
    reset.add_argument("purpose", choices=registry.PURPOSES)
    args = parser.parse_args(sys.argv[1:] or ["list"])
    try:
        if hasattr(args, "handler"):
            args.handler(args)
        elif args.command == "list":
            show_list(args)
        elif args.command == "defaults":
            for task, name in registry.defaults().items():
                print(f"{task:<8} {name}")
        elif args.command == "download":
            install(args.name, alias=args.alias, revision=args.revision, kind=args.kind, dry_run=args.dry_run,
                    width=args.width, height=args.height)
        elif args.command == "repair":
            repair(args.name, dry_run=args.dry_run)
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
