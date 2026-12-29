"""Axiom model catalog, local installations and per-command selection (offline)."""

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile

import axiom_hub as hub
import axiom_memory as memory

ROOT = Path(__file__).resolve().parent
REGISTRY_PATH = ROOT / "models.json"
LOCAL = ROOT / "local"
MODELS_DIR = LOCAL / "qwen-models"  # Original setup.sh and frozen evaluation snapshots.
LIBRARY = LOCAL / "models"
DEFAULTS = LOCAL / "model-defaults.json"
PURPOSES = ("chat", "code", "agent", "image", "vision")
KEY = re.compile(r"[a-z0-9][a-z0-9_-]{0,79}")
TEXT_TASKS = ("text", "chat", "code", "agent")


# Preserve the frozen evaluation catalog. The original 9B setup predates
# install.json. Pin its 11-file SHA-256 map only for the legacy layout.
_LEGACY_PINS = {
    "qwen35-9b": ("8b2b98c00a6b4d291155e4890773ca8f769aee53",
                  "e50cb908a9bd6d2077f7012e40e623ecf59fe472f83f8473c63be2c562499b2a"),
}


def storage_roots():
    """Outputs must not invalidate active snapshots or their rollback copies."""
    return MODELS_DIR, LIBRARY, LOCAL / "model-archive"


def validate_key(key):
    if not isinstance(key, str) or not KEY.fullmatch(key):
        raise ValueError("Use a model name of 1–80 lowercase letters, digits, underscores or hyphens.")
    return key


def read_object(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 8 * 1024 * 1024:
        raise ValueError(f"Expected a regular JSON file up to 8 MiB: {path}")
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, RecursionError) as error:
        raise ValueError(f"Invalid JSON in {path}") from error
    if not isinstance(obj, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return obj


def load_registry(path=REGISTRY_PATH):
    data = read_object(Path(path))
    if not isinstance(data.get("models"), dict) or data.get("default") not in data["models"]:
        raise ValueError("Invalid model registry or missing default model.")
    for key, spec in data["models"].items():
        validate_key(key)
        if not isinstance(spec, dict) or not isinstance(spec.get("repo"), str):
            raise ValueError(f"Invalid catalog entry for {key}.")
    return data


def _directory(path):
    if path.resolve() != path:
        raise ValueError(f"Refusing a linked model directory: {path}")
    return path


@contextmanager
def library_lock():
    """Serialize changes across CLI processes without locking inference."""
    _directory(LOCAL).mkdir(exist_ok=True)
    fd = os.open(LOCAL / "models.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


@contextmanager
def switch_lock():
    """Do not exchange the underlying files while inference is using them."""
    from axiom_resources import ModelSlot

    slot = ModelSlot(directory=LOCAL, timeout=0)
    slot.acquire()
    try:
        yield
    finally:
        slot.release()


def _manifest(key):
    return _directory(LIBRARY / validate_key(key)) / "install.json"


def local_revision(files):
    """Content identity for a copied local snapshot. Never a remote revision."""
    hub.manifest_size(files)
    if any(not meta.get("sha256") for meta in files.values()):
        raise ValueError("Local imports require SHA-256 hashes for all files.")
    data = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def _read_install(key, *, directory=None):
    validate_key(key)
    path = _manifest(key) if directory is None else _directory(directory) / "install.json"
    entry = read_object(path)
    if (entry.get("key") != key or type(entry.get("version")) is not int or entry["version"] != 1
            or entry.get("kind") not in ("text", "vision", "image")
            or type(entry.get("size")) is not int
            or hub.manifest_size(entry.get("files")) != entry["size"]):
        raise ValueError(f"Invalid installation record for {key}.")
    if entry.get("source") == "local":
        if entry.get("repo") != f"local:{key}" or entry.get("revision") != local_revision(entry["files"]):
            raise ValueError(f"Invalid local import record for {key}.")
    elif ("source" in entry or not hub.validate_repo(entry.get("repo"))
          or not hub.validate_revision(entry.get("revision"))):
        raise ValueError(f"Invalid public model identity for {key}.")
    if entry["kind"] != "image":
        context = entry.get("max_context")
        if type(context) is not int or not 512 <= context <= 16384 or type(entry.get("vision")) is not bool:
            raise ValueError(f"Invalid context or capabilities for {key}.")
    return entry


def _local_spec(key, entry):
    kind = entry["kind"]
    identity = {"repo": entry["repo"], "revision": entry["revision"]}
    if entry.get("source") == "local":
        identity["source"] = "local"
    if kind == "image":
        from axiom_mflux import FAMILIES

        profile = entry.get("image")
        if not isinstance(profile, dict):
            raise ValueError("Missing image model metadata.")
        family = profile.get("family")
        if profile.get("backend") == "diffusers":
            valid = family in ("sd", "sdxl") and set(profile) == {"family", "backend"}
        else:
            valid = (profile.get("backend") == "mflux" and isinstance(family, str) and family in FAMILIES
                     and type(profile.get("bits")) is int and profile["bits"] in (3, 4, 5, 6, 8)
                     and set(profile) == {"family", "backend", "bits"})
        if not valid:
            raise ValueError("Unsupported image model metadata.")
        return {**identity, "capabilities": ["image"], **profile}
    caps = list(TEXT_TASKS) if kind == "text" else ["vision"]
    if kind == "text" and entry.get("vision"):
        caps.append("vision")
    return {**identity, "capabilities": caps, "max_context": entry["max_context"]}


def _catalog(path=REGISTRY_PATH):
    catalog = load_registry(path)
    for key, spec in catalog["models"].items():
        if spec.get("pinned_eval"):
            spec["revision"] = pinned_snapshot(key)[0]
    if _directory(LIBRARY).is_dir():
        for folder in sorted(LIBRARY.iterdir()):
            key = folder.name
            if key in catalog["models"] or not KEY.fullmatch(key):
                continue
            if folder.is_symlink() or not (folder / "install.json").is_file():
                continue
            try:
                catalog["models"][key] = _local_spec(key, _read_install(key))
            except (ValueError, OSError):
                # A broken optional installation must not prevent using the others.
                continue
    return catalog


def _overrides():
    _directory(LOCAL)
    if not DEFAULTS.exists() and not DEFAULTS.is_symlink():
        return {}
    data = read_object(DEFAULTS)
    for task, key in data.items():
        if task not in PURPOSES:
            raise ValueError(f"Unknown command in {DEFAULTS}: {task}")
        validate_key(key)
    return data


def defaults(catalog=None):
    if catalog is None:
        catalog = _catalog()
    return {**dict.fromkeys(("chat", "code", "agent"), catalog["default"]),
            **catalog.get("defaults", {}), **_overrides()}


def _lookup(models, name):
    if name in models:
        return name
    matches = [key for key, spec in models.items() if spec["repo"].casefold() == name.casefold()]
    if len(matches) == 1:
        return matches[0]
    if matches:
        raise ValueError(f"Several revisions are installed. Use a local name: {', '.join(matches)}")
    raise ValueError(f"Unknown model {name!r}. Run ./axiom models list or ./axiom models download OWNER/REPO.")


def get_model(key=None, path=REGISTRY_PATH, *, capability=None):
    reg = _catalog(path)
    if capability is not None and capability not in PURPOSES:
        raise ValueError(f"Unknown model purpose: {capability}")
    if key is None:
        key = defaults(reg).get(capability or "chat")
        if not key:
            raise ValueError(f"No default model for {capability}. Choose one with ./axiom models use.")
    chosen = _lookup(reg["models"], key)
    spec = reg["models"][chosen]
    if capability and capability not in spec["capabilities"]:
        raise ValueError(f"{chosen} cannot be used for {capability}. Run ./axiom models list --for {capability}.")
    return chosen, spec


def _location(key, spec):
    if spec.get("pinned_eval"):
        return _directory(MODELS_DIR / key)
    if key in _LEGACY_PINS and not _manifest(key).exists():
        return _directory(MODELS_DIR / key)
    return _directory(LIBRARY / key / "snapshot")


def _matching_install(key, spec, *, directory=None):
    entry = _read_install(key, directory=directory)
    if (entry["repo"] != spec["repo"] or (spec.get("revision") and entry["revision"] != spec["revision"])
            or entry["kind"] != model_kind(spec)):
        raise ValueError(f"Installation record does not match {key}.")
    return entry


def list_models(path=REGISTRY_PATH):
    reg = _catalog(path)
    selected = defaults(reg)
    rows = []
    for key, spec in reg["models"].items():
        installed = False
        try:
            folder = _location(key, spec)
            if folder.is_dir():
                if folder.parent == MODELS_DIR:
                    if key in _LEGACY_PINS:
                        spec = {**spec, "revision": pinned_snapshot(key)[0]}
                    installed = (folder / "config.json").is_file() and any(folder.glob("model*.safetensors"))
                else:
                    entry = _matching_install(key, spec)
                    installed = all((folder / name).resolve() == folder / name and
                                    (folder / name).is_file() and (folder / name).stat().st_size == info["size"]
                                    for name, info in entry["files"].items())
                    if installed:
                        spec = {**spec, "revision": entry["revision"]}
        except (OSError, TypeError, KeyError, ValueError):
            installed = False
        tasks = [task for task in PURPOSES if selected.get(task) == key]
        rows.append({**spec, "key": key, "default": "chat" in tasks, "defaults": tasks, "installed": installed})
    return rows


def pinned_snapshot(key):
    package = str(ROOT / "model" / "qwen_eval")
    if package not in sys.path:
        sys.path.insert(0, package)
    from speed import MODELS
    return _LEGACY_PINS[key] if key in _LEGACY_PINS else MODELS[key]


def verify_pinned(key, folder):
    """Use the same canonical file map as the frozen evaluation package, including in staging."""
    revision, expected = pinned_snapshot(key)
    import run
    from speed import canonical
    if (folder / ".cache").is_symlink():
        raise ValueError(f"Linked snapshot cache for {key}.")
    entries = [p for p in folder.iterdir() if p.name != ".cache"]
    if any(p.is_symlink() or not p.is_file() for p in entries):
        raise ValueError(f"Unexpected snapshot entry for {key}.")
    files = run.model_files(folder)
    if {p.name for p in entries} != set(files) or canonical(files) != expected:
        raise ValueError(f"Snapshot {key} does not match the pinned files at {revision}.")
    return revision


def _snapshot_id(folder):
    """Bounded identity for the verified files and the record that selected them."""
    rows = []

    def remember(relative, info):
        if len(rows) > hub.MAX_FILES + 24:
            raise ValueError("Unexpected number of entries in model directory.")
        rows.append((relative, info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))

    def visit(path, prefix=""):
        with os.scandir(path) as entries:
            for item in entries:
                if not prefix and folder.parent == MODELS_DIR and item.name == ".cache":
                    continue
                remember(prefix + item.name, item.stat(follow_symlinks=False))
                if not prefix and item.is_dir(follow_symlinks=False):
                    visit(item.path, item.name + "/")

    remember("", _directory(folder).stat())
    if folder.parent.parent == LIBRARY:
        remember("../install.json", (folder.parent / "install.json").lstat())
    visit(folder)
    return hashlib.sha256(repr(sorted(rows)).encode()).hexdigest()


def check_snapshot(folder, spec):
    """Refuse to load a replacement after verification, even after idle unload."""
    identity = spec.get("_snapshot_id")
    if identity is not None:
        try:
            if _snapshot_id(Path(folder)) == identity:
                return
        except (OSError, ValueError):
            pass
        raise ValueError("The selected model changed or was removed. Restart the command to verify it again.")


def guarded_loader(loader, folder, spec):
    def load():
        check_snapshot(folder, spec)
        return loader()
    return load


def resolve_model_path(key=None, path=REGISTRY_PATH, *, capability=None):
    """Select and verify a local model. Inference never contacts the Hub."""
    chosen, spec = get_model(key, path=path, capability=capability)
    folder = _location(chosen, spec)
    if not folder.is_dir():
        raise ValueError(f"Model {chosen} is not installed. Run ./axiom models download {chosen}.")
    identity = _snapshot_id(folder)
    if folder.parent == MODELS_DIR:
        spec = {**spec, "revision": verify_pinned(chosen, folder)}
    else:
        entry = _matching_install(chosen, spec)
        hub.verify_files(folder, entry["files"])
        spec = {**spec, "revision": entry["revision"]}
        if entry["kind"] == "image":
            if chosen not in load_registry(path)["models"]:
                import axiom_image_models as images
                images.verify(folder, entry, entry.get("image"), read_object)
                spec = _local_spec(chosen, entry)
            spec = {**spec, "size": entry["size"]}
        else:
            spec["max_context"] = min(spec["max_context"], entry["max_context"])
    # Keep offline verification and recovery possible even on a smaller Mac.
    # Image generation checks the requested pixel count immediately before load.
    if capability in ("chat", "code", "agent", "vision"):
        kind = "vision" if capability == "vision" else "text"
        maximum = spec["max_context"]
        if folder.parent == MODELS_DIR:
            size = sum(p.stat().st_size for p in folder.iterdir() if p.is_file())
        else:
            size = entry["size"]
        config = read_object(folder / "config.json")
        capacity = memory.plan_model(size, kind, context=maximum, kv_bytes=memory.kv_bytes_per_token(config))
        if capacity.context < maximum:
            print(f"Memory budget limits {chosen} to {capacity.context} tokens ({capacity.describe()}).",
                  file=sys.stderr)
        spec = {**spec, "max_context": capacity.context, "size": size}
    spec = {**spec, "_snapshot_id": identity}
    check_snapshot(folder, spec)
    return chosen, folder, spec


def model_kind(spec):
    caps = spec["capabilities"]
    return "image" if "image" in caps else "text" if "text" in caps else "vision"


def set_default(purpose, key):
    if purpose not in PURPOSES:
        raise ValueError(f"Unknown command: {purpose}")
    with library_lock():
        if key is not None:
            key, _, _ = resolve_model_path(key, capability=purpose)
        saved = _overrides()
        if key is None:
            saved.pop(purpose, None)
        else:
            saved[purpose] = key
        with tempfile.NamedTemporaryFile("w", dir=LOCAL, encoding="utf-8", delete=False) as tmp:
            json.dump(saved, tmp, indent=2, sort_keys=True)
            tmp.write("\n")
        try:
            os.replace(tmp.name, DEFAULTS)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    return defaults()[purpose]
