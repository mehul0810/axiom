"""Copy a self-contained local model into the offline Axiom library."""

from contextlib import ExitStack
import hashlib
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tempfile

import axiom_hub as hub
import axiom_image_models as images
import axiom_memory as memory
import axiom_models as registry
import axiom_recovery as recovery

_TEXT_ASSETS = {
    "config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json", "tokenizer.model",
    "vocab.json", "vocab.txt", "merges.txt", "added_tokens.json", "special_tokens_map.json",
    "chat_template.jinja", "preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json",
    "model.safetensors.index.json",
}
_DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_CHANGED = "Source changed during import. Leave the model files in place and retry."
_DISK_ERROR = "Not enough space for an independent model copy plus 1 GiB free."


def source_path(source):
    """Accept macOS's system temp aliases but no links into or within the export."""
    path = Path(source).expanduser().absolute()
    for part in (path, *path.parents):
        if part.is_symlink() and not (str(part) in ("/tmp", "/var") and part.resolve() == Path("/private") / part.name):
            raise ValueError("Import a real model directory or file without symlinks.")
    return path.resolve(strict=True)


def check_config(config):
    """Disallow custom loaders and external file overrides, including nested configs."""
    if isinstance(config, list):
        for child in config:
            check_config(child)
    elif isinstance(config, dict):
        for key, child in config.items():
            if child and key not in ("name_or_path", "_name_or_path") and (
                    key in {"auto_map", "trust_remote_code", "_module", "custom_pipeline", "custom_pipelines",
                            "adapter_config", "code_revision", "tokenizer_class_path"}
                    or key.endswith(("_file", "_files", "_path", "_paths", "_dir", "_url"))):
                raise ValueError("Custom loaders and external files are unsupported. Choose a self-contained model.")
            check_config(child)


def _version(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_ctime_ns, info.st_mtime_ns)


def _scan(folder):
    """Look only at the model root and supported image component directories."""
    state = {}
    count = 0

    def visit(fd, prefix):
        nonlocal count
        with os.scandir(fd) as entries:
            for entry in entries:
                count += 1
                if count > 4096:
                    raise ValueError("Too many entries. Choose the model folder itself.")
                info = entry.stat(follow_symlinks=False)
                name = prefix + entry.name
                if stat.S_ISDIR(info.st_mode):
                    if not prefix and name in hub._IMAGE_DIRS:
                        child = os.open(name, _DIRECTORY, dir_fd=fd)
                        try:
                            visit(child, name + "/")
                        finally:
                            os.close(child)
                    continue
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise ValueError("Use a standalone model copy without links or special files.")
                if hub._inference_file(name):
                    state[name] = _version(info)

    fd = os.open(folder, _DIRECTORY)
    try:
        visit(fd, "")
    finally:
        os.close(fd)
    return state


def _clone_weight(fd, output):
    """Clone a checked descriptor into private staging on APFS, or fall back to copying."""
    if sys.platform != "darwin" or output.suffix != ".safetensors":
        return False
    import ctypes

    # Never reopen an untrusted source path or clone file flags/custom attributes.
    try:
        libc = ctypes.CDLL(None)
        clone = libc.fclonefileat
        attributes = libc.flistxattr
    except (AttributeError, OSError):
        return False
    attributes.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    attributes.restype = ctypes.c_ssize_t
    names = ctypes.create_string_buffer(256)
    size = attributes(fd, names, len(names), 0)
    if size < 0 or names.raw[:size] not in (b"", b"com.apple.provenance\0") or os.fstat(fd).st_flags:
        return False
    clone.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
    clone.restype = ctypes.c_int
    directory = os.open(output.parent, _DIRECTORY)
    try:
        # CLONE_NOOWNERCOPY, no ACL copy. The syscall requires an absent leaf.
        if clone(fd, directory, os.fsencode(output.name), 0x0002) != 0:
            return False
        os.chmod(output.name, 0o600, dir_fd=directory, follow_symlinks=False)
        return True
    finally:
        os.close(directory)


def _copy(folder, inventory, names, destination):
    """Read only the inspected regular files, hashing the exact bytes copied."""
    files = {}
    for name, original in names.items():
        directory, _, leaf = original.rpartition("/")
        expected = inventory[original]
        output = destination / name
        output.parent.mkdir(exist_ok=True)
        with ExitStack() as stack:
            parent = os.open(folder, _DIRECTORY)
            stack.callback(os.close, parent)
            if directory:
                parent = os.open(directory, _DIRECTORY, dir_fd=parent)
                stack.callback(os.close, parent)
            fd = os.open(leaf, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
            stream = stack.enter_context(os.fdopen(fd, "rb"))
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or _version(info) != expected:
                raise ValueError(_CHANGED)
            target = None if _clone_weight(fd, output) else stack.enter_context(output.open("xb"))
            digest = hashlib.sha256()
            remaining = info.st_size
            while remaining:
                chunk = stream.read(min(4 * 1024**2, remaining))
                if not chunk:
                    raise ValueError(_CHANGED)
                if target is not None:
                    target.write(chunk)
                digest.update(chunk)
                remaining -= len(chunk)
            if stream.read(1) or _version(os.fstat(fd)) != expected:
                raise ValueError(_CHANGED)
            files[name] = {"size": info.st_size, "sha256": digest.hexdigest()}
    return files


def _select(inventory, single, kind):
    image = "model_index.json" in inventory or "transformer/model.safetensors.index.json" in inventory
    if single:
        if kind == "image" or "config.json" not in inventory:
            raise ValueError("An MLX file needs its config and tokenizer. For SD or SDXL use --base KEY.")
        if single not in inventory:
            raise ValueError("Choose an MLX safetensors file with a standard filename.")
    elif not kind and image:
        if "config.json" in inventory:
            raise ValueError("Ambiguous directory. Specify --kind text, vision or image.")
        kind = "image"
    if kind == "image":
        return kind, {n: n for n in inventory if hub._inference_file(n, "image")}

    names = {n: n for n in _TEXT_ASSETS if n in inventory}
    weights = {n for n in inventory if n.endswith(".safetensors") and hub._inference_file(n, "text")}
    if single and (weights - {single} or re.search(r"-of-\d+\.safetensors$", single)):
        raise ValueError("For sharded MLX weights, import the complete model directory.")
    if single and not weights:
        names["model.safetensors"] = single
    else:
        names.update({n: n for n in weights})
    if not names:
        raise ValueError("Choose an MLX, Diffusers or MFLUX model directory.")
    return kind, names


def _inspect(folder, inventory, names, kind):
    import axiom_model_manager as manager

    files = {name: {"size": inventory[original][2]} for name, original in names.items()}
    plan = {"files": files, "size": hub.manifest_size(files, sizes_only=True), "local_preview": True}
    if kind == "image":
        configs = images._metadata(files)
    else:
        manager._check_names(files, kind or "text")
        configs = {n for n in files if n.endswith(("config.json", ".safetensors.index.json", ".jinja"))}
        if sum(meta["size"] for n, meta in files.items() if not n.endswith(".safetensors")) > 128 * 1024**2:
            raise ValueError("Tokenizer and MLX metadata exceed 128 MiB.")
    if sum(files[n]["size"] for n in configs) > 8 * 1024**2:
        raise ValueError("Model configuration exceeds 8 MiB.")
    with tempfile.TemporaryDirectory(prefix="axiom-import-config-") as tmp:
        staging = Path(tmp).resolve()
        metadata = _copy(folder, inventory, {n: names[n] for n in configs}, staging)
        for name in configs:
            if name.endswith(".jinja") and not (staging / name).read_text(encoding="utf-8").strip():
                raise ValueError("The supplied chat template is empty.")
            if name.endswith("config.json") and name not in ("config.json", "tokenizer_config.json"):
                check_config(registry.read_object(staging / name))
        if kind == "image":
            plan, profile = images._inspect(staging, plan, registry.read_object, full=False)
            properties = {"image": profile}
        else:
            if not kind:
                family = registry.read_object(staging / "config.json").get("model_type")
                vision_only = isinstance(family, str) and family in manager.VISION_TYPES - manager.TEXT_TYPES
                kind = "vision" if vision_only else "text"
            properties = manager._inspect(staging, plan, kind)
            shards = {n for n in files if n.endswith(".safetensors")}
            manager.check_mlx_shards(staging, shards)
    return kind, plan, properties, metadata


def import_model(source, *, alias, kind=None, dry_run=False, width=None, height=None):
    """Import a verified copy. The record contains no reference to the external source."""
    import axiom_model_manager as manager

    key = registry.validate_key(alias)
    if key in registry.load_registry()["models"]:
        raise ValueError(f"{key} is a catalog name. Choose a different --as name.")
    dest = registry._directory(registry.LIBRARY) / key
    if dest.exists() or dest.is_symlink():
        raise ValueError(f"Name {key} is already in use. Choose a different --as name.")
    if kind not in (None, "text", "vision", "image"):
        raise ValueError("Choose --kind text, vision or image.")
    path = source_path(source)
    single = None
    if path.is_file() and path.suffix == ".safetensors":
        single = path.name
        path = path.parent
    if not path.is_dir() or registry.LIBRARY.is_relative_to(path):
        raise ValueError("Choose a separate local model directory or a compatible .safetensors file.")
    inventory = _scan(path)
    kind, names = _select(inventory, single, kind)
    if kind != "image" and (width is not None or height is not None):
        raise ValueError("--width and --height apply only to image models.")
    width, height = memory.image_dimensions(width, height)
    kind, preview, properties, metadata = _inspect(path, inventory, names, kind)
    size = preview["size"]
    capacity = memory.plan_model(size, kind, context=properties.get("max_context", 8192),
                                 kv_bytes=properties.pop("kv_bytes", None), pixels=width * height)
    selected = {n: names[n] for n in preview["files"]}
    required = size + memory.GIB
    available = shutil.disk_usage(next(p for p in dest.parents if p.is_dir())).free
    scope = f"{width}x{height}" if kind == "image" else f"{capacity.context} tokens"
    print(f"{key} · {kind} · {len(selected)} local files · {size / memory.GIB:.2f} GiB")
    print(f"Estimated working set at {scope}: {capacity.describe()}. "
          f"Disk required: {required / memory.GIB:.2f} GiB ({available / memory.GIB:.2f} GiB free).")
    if available < required:
        raise ValueError(_DISK_ERROR)
    if dry_run:
        print("Preview only. Weights will be checked during import.")
        return key

    with registry.library_lock():
        registry._directory(dest.parent).mkdir(exist_ok=True)
        if dest.exists() or dest.is_symlink():
            raise ValueError("A model with this key appeared during import. No files replaced.")
        if shutil.disk_usage(dest.parent).free < required:
            raise ValueError(_DISK_ERROR)
        with recovery.staging(dest, prefix=".import-") as ready:
            snapshot = ready / "snapshot"
            snapshot.mkdir()
            files = _copy(path, inventory, selected, snapshot)
            if any(files[n] != metadata[n] for n in metadata.keys() & files.keys()):
                raise ValueError(_CHANGED)
            plan = {"files": files, "size": size, "source": "local", "repo": f"local:{key}",
                    "revision": registry.local_revision(files)}
            hub.verify_files(snapshot, files)
            manager.verify_staged(snapshot, key, plan, properties)
            if kind != "image":
                images._check_headers(snapshot, files, registry.read_object, mlx=True)
            manager.write_record(ready, key, plan, kind, properties)
            if _scan(path) != inventory:
                raise ValueError(_CHANGED)
            recovery.publish(ready, dest, existing=False)
    print(f"Imported and verified {key}. Source files and defaults unchanged.")
    return key


def _run(args):
    options = dict(alias=args.alias, kind=args.kind, dry_run=args.dry_run, width=args.width, height=args.height)
    if args.base is not None:
        from axiom_checkpoint import import_checkpoint
        return import_checkpoint(args.source, base=args.base, **options)
    return import_model(args.source, **options)


def add_commands(commands):
    command = commands.add_parser("import", help="copy a local model into the library offline", allow_abbrev=False)
    command.add_argument("source", metavar="PATH", help="model directory or compatible .safetensors file")
    command.add_argument("--as", dest="alias", metavar="KEY", required=True, help="new local model name")
    command.add_argument("--kind", choices=("text", "vision", "image"), help="override automatic model type")
    command.add_argument("--base", metavar="KEY",
                         help="installed SD or SDXL base for a compatible single-file .safetensors checkpoint")
    command.add_argument("--width", type=int, help="image width for the memory estimate")
    command.add_argument("--height", type=int, help="image height for the memory estimate")
    command.add_argument("--dry-run", action="store_true", help="preview files and memory without copying model weights")
    command.set_defaults(handler=_run)
