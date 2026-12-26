"""Inspect Nano files without deleting them. Optionally index verified checkpoint references."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil

from axiom_lifecycle import _tree
from model.nano.data import BASE
from model.nano11.sources import digest
from .cache import NanoCache


def require_space(directory, pending_bytes, *, reserve=3 * 1024**3):
    """Check peak *additional* bytes, including staging, before scheduling a fit."""
    if any(type(n) is not int or n < 0 for n in (pending_bytes, reserve)):
        raise ValueError("Expected non-negative byte counts")
    free = shutil.disk_usage(directory).free
    if free < pending_bytes + reserve:
        raise OSError(f"Nano needs {pending_bytes + reserve} free bytes, found {free}")
    return free


def inventory(root=BASE):
    """Group checkpoint paths by content. Logical overlap is not physical free space."""
    root = Path(root).absolute()
    state, total = _tree(root)
    groups = defaultdict(list)
    for name in sorted(state):
        if name.endswith(".safetensors"):
            groups[digest(root / name)].append(name)
    if _tree(root)[0] != state:
        raise ValueError("Nano files changed during inventory")
    sizes = {sha: state[paths[0]][2] for sha, paths in groups.items()}
    logical = sum(sizes[h] * len(names) for h, names in groups.items())
    return dict(logical_bytes=total, free_bytes=shutil.disk_usage(root).free,
                checkpoint_paths=sum(map(len, groups.values())),
                checkpoint_bytes=logical, distinct_checkpoint_bytes=sum(sizes.values()),
                checkpoints=dict(groups))


def reference(cache, version, index, paths, root=BASE):
    """Index existing weights in place. A cached path never authorizes a load."""
    selected = set(paths)
    groups = {sha: sorted(selected.intersection(names)) for sha, names in index["checkpoints"].items()}
    if not selected or {name for names in groups.values() for name in names} != selected:
        raise ValueError("Incomplete checkpoint inventory")
    items = {}
    for sha, names in groups.items():
        if names:
            for name in names:
                _checked_path(root, name, sha)
            items[sha] = json.dumps(names).encode()
    cache.store(version, items)


def _checked_path(root, name, sha):
    root = Path(root).absolute()
    path = root / name
    if (path.suffix != ".safetensors" or Path(name).is_absolute() or ".." in path.parts
            or path.resolve() != path or not path.is_file() or path.stat().st_nlink != 1):
        raise ValueError("Unsafe or missing Nano checkpoint")
    before = path.stat()
    if digest(path) != sha or path.stat().st_ctime_ns != before.st_ctime_ns:
        raise ValueError("Changed Nano checkpoint")
    return path


def locate(cache, version, sha, root=BASE):
    """Return an existing regular file only after a fresh digest check."""
    entry = cache.get(version, sha)
    if entry is None:
        return None
    names = json.loads(entry)
    if not isinstance(names, list) or not names or not isinstance(names[0], str):
        raise ValueError("Invalid checkpoint reference")
    return _checked_path(root, names[0], sha)


def index_current(index):
    """Register current training inputs and fit weights, including shared parents.

    This is a lookup index, not a complete graph of runtime or evaluation dependencies.
    """
    from model.nano21 import runtime as parent
    from model.nano24 import runtime, select
    from model.nano25 import runtime as latest, train

    selection = select.verify()
    fit = train.verify()
    candidate = latest.verify()
    joint = json.loads(runtime.FIT_PIN.read_text())["files"]
    cache = NanoCache(BASE.parent)
    earlier = {parent.EXPORT / parent.WEIGHTS: fit["identity"]["parent"],
               runtime.FIT / runtime.WEIGHTS: joint[runtime.WEIGHTS],
               runtime.FIT / runtime.READER: joint[runtime.READER],
               runtime.SELECTED / runtime.WEIGHTS: selection["weights"]}
    newer = {**earlier, latest.WEIGHTS: candidate["weights"]}
    for arm, row in fit["arms"].items():
        newer[latest.FIT / (arm + ".safetensors")] = row["sha256"]
    if any(str(path.relative_to(BASE)) not in index["checkpoints"].get(sha, [])
           for path, sha in newer.items()):
        raise ValueError("Checkpoint inventory differs from verified fits")
    for version, files in (("2.4", earlier), ("2.5", newer)):
        reference(cache, version, index, [str(path.relative_to(BASE)) for path in files])
    return cache.info()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", action="store_true", help="cache references to 2.4 and 2.5 fit weights")
    args = parser.parse_args()
    result = inventory()
    if args.index:
        result["cache"] = index_current(result)
    print(json.dumps(result, indent=2))
