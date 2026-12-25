"""Local, reproducible Axiom Reason corpus snapshots. No imported user data."""
import hashlib
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from axiom_models import LOCAL, read_object, validate_key

ROOT = LOCAL / "training"
DEFAULT = "reason-v1"
COUNTS = {"train": 2048, "valid": 64, "holdout": 200}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def serialize(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode()


def directory(kind, name):
    try:
        validate_key(name)
    except ValueError as error:
        label = "dataset" if kind == "datasets" else "run"
        raise ValueError(f"Use a {label} name of 1–80 lowercase letters, digits, underscores or "
                         "hyphens, starting with a letter or digit.") from error
    path = ROOT / kind / name
    if path.resolve() != path:
        raise ValueError("Refusing a linked training path.")
    return path


def normalized(prompt):
    return " ".join(re.findall(r"\w+", prompt.casefold()))


def check_splits(splits, reserved):
    seen = {normalized(prompt) for prompt in reserved}
    families = set()
    templates = set()
    for split, count in COUNTS.items():
        rows = splits[split]
        if len(rows) != count:
            raise ValueError(f"Expected {count} examples in {split}.")
        current, patterns = set(), set()
        for row in rows:
            if (set(row) != {"prompt", "answer", "family"} or
                    any(not isinstance(v, str) or not v.strip() or len(v) > 2048 for v in row.values()) or
                    not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", row["family"])):
                raise ValueError(f"Invalid example in {split}.")
            key = normalized(row["prompt"])
            if not key or key in seen:
                raise ValueError(f"Duplicate or reserved prompt in {split}.")
            seen.add(key)
            current.add(row["family"])
            patterns.add(re.sub(r"\b(?:\d+|[a-z])\b", "_", key))
        if current & families or patterns & templates:
            raise ValueError(f"Family or template overlap in {split}.")
        families.update(current)
        templates.update(patterns)


def build():
    from evals import workflows as w
    from tuning import reason_corpus, reason_holdout, reason_data

    splits = {s: reason_corpus.rows(s) for s in ("train", "valid")}
    splits["holdout"] = reason_holdout.rows()
    reserved = [c.prompt for suite in (w.CASES, w.TRANSFER_CASES, w.INDEPENDENT_CASES, w.FOLLOWUP_CASES,
                                      w.REASONING_CASES, w.TRANSFER_294_CASES, w.CONFIRM_294_CASES)
                for c in suite]
    reserved += [q for s in ("train", "valid") for q, _ in reason_data.examples(s)]
    check_splits(splits, reserved)
    metadata = {s: dict(count=len(rows), sha256=digest(serialize(rows)),
                        families=sorted({r["family"] for r in rows})) for s, rows in splits.items()}
    return splits, {"schema": 1, "source": "original Axiom Reason generators", "splits": metadata}


def prepare(name):
    target = directory("datasets", name)
    if target.exists():
        raise ValueError("Dataset already exists. Validate it or choose another --dataset.")
    splits, manifest = build()
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with TemporaryDirectory(dir=target.parent) as tmp:
        staging = Path(tmp)
        for split, rows in splits.items():
            (staging / (split + ".json")).write_bytes(serialize({"rows": rows}))
        (staging / "manifest.json").write_bytes(serialize(manifest))
        staging.rename(target)
    return manifest


def validate(name):
    target = directory("datasets", name)
    if not target.is_dir():
        raise ValueError(f"Missing dataset. Run axiom train prepare --dataset {name} first.")
    expected, manifest = build()
    if serialize(read_object(target / "manifest.json")) != serialize(manifest):
        raise ValueError("Dataset manifest differs from this version's generators.")
    for split, rows in expected.items():
        packet = read_object(target / (split + ".json"))
        if packet != {"rows": rows}:
            raise ValueError(f"Changed {split} examples. Prepare a new dataset.")
    return expected, manifest
