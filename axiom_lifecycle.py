"""Inspect local storage and retain a reversible snapshot for every model change."""

from collections import Counter, defaultdict
from contextlib import ExitStack, nullcontext
import hashlib
import json
from pathlib import Path
import os
import re
import secrets
import shutil
import stat

import axiom_hub as hub
import axiom_image_models as images
import axiom_memory as memory
import axiom_models as registry
import axiom_recovery as recovery

_ARCHIVE_ID = re.compile(r"(removed|update)-([a-z0-9][a-z0-9_-]{0,79})-[a-z0-9_]{8,32}")
_MAX_MODELS = 1024
_MAX_ENTRIES = 2048
_OPEN_DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


def _archive(*, create=False, target=None):
    path = registry._directory(registry.LOCAL / "model-archive")
    if create:
        path.mkdir(mode=0o700, exist_ok=True)
    if path.exists():
        info = path.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("The model archive must be a private directory owned by this user.")
    if target is not None:
        volume = path if path.exists() else registry.LOCAL
        if target.exists() and target.stat().st_dev != volume.stat().st_dev:
            raise ValueError("Atomic changes require the models and archive to share one filesystem.")
    return path


def _tree(path, *, on_file=None):
    """Bound disk accounting and remember identities through verification and publication."""
    entries = {}

    def visit(fd, prefix, depth):
        with os.scandir(fd) as contents:
            for child in contents:
                if len(entries) >= _MAX_ENTRIES or depth > 8:
                    raise ValueError("Unexpectedly large model directory.")
                name = prefix + child.name
                info = child.stat(follow_symlinks=False)
                entries[name] = info
                if stat.S_ISDIR(info.st_mode):
                    sub = os.open(child.name, _OPEN_DIR, dir_fd=fd)
                    try:
                        visit(sub, name + "/", depth + 1)
                    finally:
                        os.close(sub)
                elif not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise ValueError("Unexpected link or special file in the model directory.")
                elif on_file and info.st_size:
                    on_file(fd, child.name, path / name, info)

    fd = os.open(registry._directory(path), _OPEN_DIR)
    try:
        entries[""] = os.fstat(fd)
        visit(fd, "", 1)
    finally:
        os.close(fd)
    state = {name: (s.st_dev, s.st_ino, s.st_size, s.st_ctime_ns, s.st_mtime_ns)
             for name, s in entries.items()}
    return state, sum(s.st_size for s in entries.values() if stat.S_ISREG(s.st_mode))


def _stored_row(folder, catalog, defaults, archived):
    name = folder.name
    archive_id = None
    if archived:
        match = _ARCHIVE_ID.fullmatch(name)
        if not match:
            raise ValueError("Unexpected archive entry.")
        state, key = match.groups()
        archive_id = name
    elif name.startswith(".repair-"):
        state, key = "backup", None
    else:
        key = registry.validate_key(name)
        state = "installed"
    _, size = _tree(folder)
    revision = None
    if key is not None:
        spec = catalog["models"].get(key, {})
        if spec.get("pinned_eval"):
            revision = registry.pinned_snapshot(key)[0]
        elif folder.parent == registry.MODELS_DIR:
            state = "legacy"
            if key in registry._LEGACY_PINS:
                revision = registry.pinned_snapshot(key)[0]
        else:
            revision = registry._read_install(key, directory=folder)["revision"]
    tasks = [task for task, value in defaults.items() if key == value and not archived]
    return dict(key=key, state=state, bytes=size, revision=revision, defaults=tasks,
                archive_id=archive_id, path=str(folder))


def storage():
    """Report logical file sizes, excluding unsafe or inaccessible trees."""
    catalog = registry.load_registry()
    defaults = registry.defaults(catalog)
    rows = []
    skipped = 0
    archive = _archive()
    for parent in (registry.MODELS_DIR, registry.LIBRARY, archive):
        if not registry._directory(parent).exists():
            continue
        with ExitStack() as stack:
            fd = os.open(parent, _OPEN_DIR)
            stack.callback(os.close, fd)
            children = stack.enter_context(os.scandir(fd))
            for item in children:
                if len(rows) + skipped >= _MAX_MODELS:
                    raise ValueError("Too many model directories to report safely.")
                try:
                    if not item.is_dir(follow_symlinks=False):
                        raise ValueError("Unexpected file in model storage.")
                    rows.append(_stored_row(parent / item.name, catalog, defaults, parent == archive))
                except (OSError, ValueError):
                    skipped += 1
    rows.sort(key=lambda row: (row["state"], row["path"]))
    total = sum(row["bytes"] for row in rows)
    retained = sum(row["bytes"] for row in rows if row["archive_id"] or row["state"] == "backup")
    base = next(p for p in (registry.LOCAL, *registry.LOCAL.parents) if p.is_dir())
    return dict(models=rows, defaults=defaults, total_bytes=total, retained_bytes=retained,
                free_bytes=shutil.disk_usage(base).free, skipped=skipped)


def _duplicates(rows):
    """Hash only size collisions in safe trees. Never infer reclaimable APFS blocks."""
    sizes = Counter()
    groups = defaultdict(list)

    def count(fd, leaf, path, info):
        sizes[info.st_size] += 1

    def hash_candidate(fd, leaf, path, info):
        if sizes[info.st_size] < 2:
            return
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        with os.fdopen(os.open(leaf, flags, dir_fd=fd), "rb") as stream:
            opened = os.fstat(stream.fileno())
            if not stat.S_ISREG(opened.st_mode) or not os.path.samestat(opened, info):
                raise ValueError("Model changed before hashing. Retry storage inspection.")
            digest = hashlib.sha256()
            remaining = info.st_size
            while remaining:
                chunk = stream.read(min(remaining, 4 * 1024**2))
                if not chunk:
                    raise ValueError("Model changed during hashing. Retry storage inspection.")
                digest.update(chunk)
                remaining -= len(chunk)
            if os.fstat(stream.fileno()).st_ctime_ns != info.st_ctime_ns:
                raise ValueError("Model changed during hashing. Retry storage inspection.")
        groups[info.st_size, digest.hexdigest()].append(str(path))

    for inspect in (count, hash_candidate):
        for row in rows:
            _tree(Path(row["path"]), on_file=inspect)
    return [dict(bytes=size, sha256=digest, paths=sorted(paths))
            for (size, digest), paths in sorted(groups.items(), reverse=True) if len(paths) > 1]


def _show_storage(args):
    data = storage()
    if args.duplicates:
        data["duplicates"] = _duplicates(data["models"])
        data["duplicate_bytes"] = sum(group["bytes"] * (len(group["paths"]) - 1)
                                      for group in data["duplicates"])
    if args.json:
        print(json.dumps(data, indent=2))
        return
    print("STATE       MiB         REVISION      MODEL OR ARCHIVE ID           DEFAULT FOR")
    for row in data["models"]:
        label = row["archive_id"] or row["key"] or repr(row["path"])
        revision = (row["revision"] or "-")[:12]
        print(f"{row['state']:<11} {row['bytes']/1024**2:>9.2f}   {revision:<12}  "
              f"{label:<29} {','.join(row['defaults']) or '-'}")
    print(f"Model files: {data['total_bytes']/memory.GIB:.3f} GiB including "
          f"{data['retained_bytes']/memory.GIB:.3f} GiB retained. Free: {data['free_bytes']/memory.GIB:.2f} GiB.")
    if args.duplicates:
        print(f"Duplicate logical bytes: {data['duplicate_bytes']} (physical savings unknown).")
        for group in data["duplicates"]:
            print(f"{group['bytes']} bytes each · SHA-256 {group['sha256']}")
            for path in group["paths"]:
                print(f"  {path!r}")
    if data["retained_bytes"]:
        print("Use ./axiom models restore ID for removed models and updates. Inspect repair backups manually.")
    if data["skipped"]:
        print(f"Excluded {data['skipped']} unsafe, incomplete or unrecognized entries from the totals.")


def _target(key, catalog):
    spec = catalog["models"].get(registry.validate_key(key), {})
    if key == "qwen35-9b" and registry._directory(registry.MODELS_DIR / key).exists():
        raise ValueError("Cannot manage a legacy installation in place. Inspect it manually.")
    parent = registry.MODELS_DIR if spec.get("pinned_eval") else registry.LIBRARY
    return spec, registry._directory(parent / key)


def _checked(key, folder, spec):
    """Verify an active or archived installation using the same model contracts."""
    import axiom_model_manager as manager

    if not folder.is_dir():
        raise ValueError(f"No installation at {folder}. Check ./axiom models storage.")
    state, size = _tree(folder)
    if spec.get("pinned_eval"):
        registry.verify_pinned(key, folder)
        return {"revision": registry.pinned_snapshot(key)[0]}, state, size
    if {name for name in state if name and "/" not in name} != {"snapshot", "install.json"}:
        raise ValueError("Unexpected or missing model entries. Inspect the installation before continuing.")
    entry = (registry._matching_install(key, spec, directory=folder) if spec else
             registry._read_install(key, directory=folder))
    snapshot = folder / "snapshot"
    hub.verify_files(snapshot, entry["files"])
    properties = {}
    if entry["kind"] == "image" and not spec:
        registry._local_spec(key, entry)
        properties["image"] = entry["image"]
    else:
        manager._check_names(entry["files"], entry["kind"])
        if entry["kind"] != "image":
            details = manager._inspect(snapshot, entry, entry["kind"])
            properties = details
            if any(entry[field] != details[field] for field in ("vision", "max_context")):
                raise ValueError("Local capabilities no longer match the model. Check the installation.")
    manager.verify_staged(snapshot, key, entry, properties)
    if entry["kind"] != "image":
        # A matching upstream checksum alone cannot establish a valid tensor layout.
        images._check_headers(snapshot, entry["files"], registry.read_object, mlx=True)
    return entry, state, size


def _switch(source, dest, state, defaults, previous=None):
    """Hold the inference slot only for the final checks and atomic move or swap."""
    with registry.switch_lock():
        if (registry.defaults(registry.load_registry()) != defaults
                or _tree(source)[0] != state
                or previous is not None and _tree(dest)[0] != previous):
            raise ValueError("Model or defaults changed during the operation. Inspect storage and retry.")
        registry._directory(dest)
        recovery.publish(source, dest, existing=previous is not None)


def remove(key, *, dry_run=False):
    with nullcontext() if dry_run else registry.library_lock():
        catalog = registry.load_registry()
        spec, current = _target(key, catalog)
        defaults = registry.defaults(catalog)
        tasks = [task for task, name in defaults.items() if name == key]
        if tasks:
            raise ValueError(f"{key} is the default for {', '.join(tasks)}. Select another model first.")
        _, state, size = _checked(key, current, spec)
        archive = _archive(create=not dry_run, target=current.parent)
        print(f"Archive {key} ({size/memory.GIB:.3f} GiB) in {archive}. No disk space will be freed.")
        if dry_run:
            return
        dest = archive / f"removed-{key}-{secrets.token_hex(8)}"
        _switch(current, dest, state, defaults)
        print(f"Removed {key} from the active library. Restore with ./axiom models restore {dest.name}")
        return dest.name


def _check_defaults(key, archived, entry, spec, size, defaults):
    selected = [task for task, name in defaults.items() if name == key]
    if not selected:
        return
    model = spec or registry._local_spec(key, entry)
    for task in selected:
        if task not in model["capabilities"]:
            raise ValueError(f"Choose another default for {task} before restoring this revision.")
    # Rollback may happen on a smaller Mac than the original installation.
    if "image" in selected:
        memory.plan_model(entry["size"], "image", pixels=memory.MIN_PIXELS)
    else:
        folder = archived if spec.get("pinned_eval") else archived / "snapshot"
        config = registry.read_object(folder / "config.json")
        context = min(model["max_context"], entry.get("max_context", model["max_context"]))
        memory.plan_model(entry.get("size", size), "vision" if "vision" in selected else "text",
                          context=context, kv_bytes=memory.kv_bytes_per_token(config))


def restore(archive_id, *, dry_run=False):
    match = _ARCHIVE_ID.fullmatch(archive_id)
    if not match:
        raise ValueError("Use the full archive ID shown by ./axiom models storage.")
    action, key = match.groups()
    with nullcontext() if dry_run else registry.library_lock():
        catalog = registry.load_registry()
        defaults = registry.defaults(catalog)
        spec, current = _target(key, catalog)
        archived = registry._directory(_archive(target=current.parent) / archive_id)
        entry, state, size = _checked(key, archived, spec)
        previous = None
        if current.exists():
            if action != "update" or spec.get("pinned_eval") or spec.get("revision"):
                raise ValueError(f"{key} already exists. No files replaced.")
            active, previous, _ = _checked(key, current, spec)
            if (entry.get("source") == "local" or
                    (active["repo"], active["kind"]) != (entry["repo"], entry["kind"])):
                raise ValueError("The active name belongs to a different model. No files replaced.")
            print(f"The current revision {active['revision']} will take the place of {archive_id}.")
        _check_defaults(key, archived, entry, spec, size, defaults)
        print(f"Restore {key} at {entry['revision']} from {archive_id}.")
        if dry_run:
            return
        current.parent.mkdir(exist_ok=True)
        _switch(archived, current, state, defaults, previous)
        print(f"Restored and verified {key}. Defaults unchanged.")
        if previous is not None:
            print(f"Switch back with ./axiom models restore {archive_id}")
        return key


def update(key, *, revision=None, dry_run=False, width=None, height=None):
    import axiom_model_manager as manager

    revision = hub.validate_revision(revision)
    with nullcontext() if dry_run else registry.library_lock():
        catalog = registry.load_registry()
        defaults = registry.defaults(catalog)
        spec, current = _target(key, catalog)
        if spec.get("pinned_eval") or spec.get("revision"):
            raise ValueError(f"{key} is pinned by the catalog. Use ./axiom models repair {key} for damaged files.")
        old, state, _ = _checked(key, current, spec)
        if old.get("source") == "local":
            raise ValueError("Local imports are offline. Import a newer copy under another name.")
        _archive(target=current.parent)
        kind = old["kind"]
        if kind != "image" and (width is not None or height is not None):
            raise ValueError("--width and --height apply only to image models.")
        width, height = memory.image_dimensions(width, height)
        requested = "vision" if defaults.get("vision") == key else kind
        plan, props, capacity = manager.preview(old["repo"], revision, kind, spec, width=width,
                                                height=height, requested=requested)
        if plan["repo"] != old["repo"] or revision and plan["revision"] != revision:
            raise ValueError("Update returned a different repository or revision.")
        if plan["revision"] == old["revision"]:
            print(f"{key} is already at {old['revision']}. No files changed.")
            return
        if old.get("vision") and not props.get("vision"):
            raise ValueError("Update would remove vision support. Install it under a different name.")
        required = plan["size"] + memory.GIB
        free = shutil.disk_usage(current.parent).free
        scope = f"{width}x{height}" if kind == "image" else f"{capacity.context} tokens"
        print(f"Update {key} ({old['repo']}) from {old['revision']} to {plan['revision']}.\n"
              f"Working set at {scope}: {capacity.describe()}. Disk required: {required/memory.GIB:.2f} GiB "
              f"({free/memory.GIB:.2f} GiB free). The current installation will be retained.", flush=True)
        if required > free:
            raise ValueError("Not enough disk space for this snapshot plus 1 GiB free.")
        if dry_run:
            return
        archive = _archive(create=True, target=current.parent)
        # Stage directly in the future rollback slot. After the exchange the
        # original directory survives even if the process is interrupted.
        with recovery.staging(archive / key, prefix=f"update-{key}-") as ready:
            manager.stage_install(ready, key, plan, kind, props)
            staged, new_state, _ = _checked(key, ready, spec)
            if staged != {**plan, **props, "key": key, "kind": kind, "version": 1}:
                raise ValueError("Staged model does not match the requested update.")
            _switch(ready, current, new_state, defaults, state)
            print(f"Updated and verified {key}. Defaults unchanged. Roll back with ./axiom models restore {ready.name}")
            return ready.name


def add_commands(commands):
    storage_cmd = commands.add_parser("storage", help="report local model sizes, defaults and retained copies",
                                      allow_abbrev=False)
    storage_cmd.add_argument("--json", action="store_true")
    storage_cmd.add_argument("--duplicates", action="store_true",
                             help="read-only SHA-256 scan of equal-size files, including retained copies")
    storage_cmd.set_defaults(handler=_show_storage)
    for action, function, label, help_text in (
        ("remove", remove, "KEY", "move an installed model into the private archive without freeing disk space"),
        ("restore", restore, "ID", "restore a removed model or swap back to a retained revision"),
        ("update", update, "KEY", "check for and install a newer public revision, retaining the previous copy"),
    ):
        cmd = commands.add_parser(action, help=help_text, description=help_text, allow_abbrev=False)
        cmd.add_argument("name", metavar=label)
        cmd.add_argument("--dry-run", action="store_true", help="verify and preview without changing the library")
        if action == "update":
            cmd.add_argument("--revision", help="full public commit hash (default: resolve the latest once)")
            cmd.add_argument("--width", type=int, help="image width for the memory estimate")
            cmd.add_argument("--height", type=int, help="image height for the memory estimate")
            cmd.set_defaults(handler=lambda args: update(
                args.name, dry_run=args.dry_run, revision=args.revision, width=args.width, height=args.height))
        else:
            cmd.set_defaults(handler=lambda args, fn=function: fn(args.name, dry_run=args.dry_run))
