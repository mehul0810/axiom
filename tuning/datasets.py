"""Local, reproducible Axiom Reason corpus snapshots. No imported user data."""
import hashlib
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from axiom_models import LOCAL, read_object, validate_key
from tuning import roles
from tuning.protocols import PROFILES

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


def template(prompt):
    return re.sub(r"\b(?:\d+|[a-z])\b", "_", normalized(prompt))


def check_splits(splits, reserved, *, held_out=()):
    seen = {normalized(prompt) for prompt in reserved}
    families = set()
    templates = {template(prompt) for prompt in held_out}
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
            patterns.add(template(key))
        if current & families or patterns & templates:
            raise ValueError(f"Family or template overlap in {split}.")
        families.update(current)
        templates.update(patterns)


def cases(holdout):
    from evals.workflow_cases import Case
    return [Case(f"{r['family']}_{i:03d}", "reasoning", r["prompt"], r["answer"])
            for i, r in enumerate(holdout)]


def build(profile=DEFAULT, *, extra=None):
    from evals import workflows as w
    from tuning import reason_corpus, reason_holdout, reason_data

    if extra is not None and (profile != roles.PROFILE or extra not in ("confirmation", "audit")):
        raise ValueError("Choose confirmation or audit for a roles-v1 run.")
    splits = {s: reason_corpus.rows(s) for s in ("train", "valid")}
    splits["holdout"] = reason_holdout.rows()
    reserved = [c.prompt for suite in (w.CASES, w.TRANSFER_CASES, w.INDEPENDENT_CASES, w.FOLLOWUP_CASES,
                                      w.REASONING_CASES, w.TRANSFER_294_CASES, w.CONFIRM_294_CASES)
                for c in suite]
    reserved += [q for s in ("train", "valid") for q, _ in reason_data.examples(s)]
    attributes = {}
    held_out = []
    if not isinstance(profile, str):
        raise ValueError("Invalid training profile.")
    if profile in PROFILES:
        from tuning import plan_corpus, transfer296

        reserved.extend(row["prompt"] for split in splits.values() for row in split)
        corpus, packet = plan_corpus, transfer296
        if profile == roles.PROFILE:
            from tuning import roles_corpus, transfer297

            for split in ("train", "valid"):
                reserved.extend(row["prompt"] for row in plan_corpus.rows(split))
            reserved.extend(row["prompt"] for row in transfer296.rows())
            corpus, packet = roles_corpus, transfer297
            if extra:
                from tuning import confirm297

                held_out = [row["prompt"] for row in transfer297.rows()]
                packet = confirm297
                if extra == "audit":
                    from tuning import audit297

                    held_out.extend(row["prompt"] for row in confirm297.rows())
                    packet = audit297
                reserved.extend(held_out)
        protocol = PROFILES[profile]
        splits = {s: corpus.rows(s) for s in ("train", "valid")}
        for split in splits.values():
            if any(not protocol.solve(row["prompt"], row["answer"]) for row in split):
                raise ValueError("Invalid extraction target in the plan corpus.")
        splits["holdout"] = packet.rows()
        attributes = dict(profile=profile, system_sha256=digest(protocol.SYSTEM.encode()))
    elif profile != DEFAULT:
        raise ValueError("Unknown training profile.")
    check_splits(splits, reserved, held_out=held_out)
    metadata = {s: dict(count=len(rows), sha256=digest(serialize(rows)),
                        families=sorted({r["family"] for r in rows})) for s, rows in splits.items()}
    return splits, {"schema": 1, "source": "original Axiom Reason generators", "splits": metadata, **attributes}


def _profile(name, profile):
    if profile is None:
        profile = name if name in PROFILES else DEFAULT
    if name in (*PROFILES, DEFAULT) and name != profile:
        raise ValueError("Use the matching profile or choose a custom dataset name.")
    return profile


def prepare(name, profile=None):
    profile = _profile(name, profile)
    target = directory("datasets", name)
    if target.exists():
        raise ValueError("Dataset already exists. Validate it or choose another --dataset.")
    splits, manifest = build(profile)
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with TemporaryDirectory(dir=target.parent) as tmp:
        staging = Path(tmp)
        for split, rows in splits.items():
            (staging / (split + ".json")).write_bytes(serialize({"rows": rows}))
        (staging / "manifest.json").write_bytes(serialize(manifest))
        staging.rename(target)
    return manifest


def validate(name, *, expected_profile=None):
    target = directory("datasets", name)
    if not target.is_dir():
        if expected_profile is None and name not in (*PROFILES, DEFAULT):
            raise ValueError(f"Missing dataset {name}. Prepare it with its original --profile and --dataset.")
        profile_flag = f" --profile {expected_profile}" if expected_profile in PROFILES else ""
        raise ValueError(f"Missing dataset. Run axiom train prepare --dataset {name}{profile_flag} first.")
    saved = read_object(target / "manifest.json")
    expected, manifest = build(_profile(name, saved.get("profile", DEFAULT)))
    if serialize(saved) != serialize(manifest):
        raise ValueError("Dataset manifest differs from this version's generators.")
    for split, rows in expected.items():
        packet = read_object(target / (split + ".json"))
        if packet != {"rows": rows}:
            raise ValueError(f"Changed {split} examples. Prepare a new dataset.")
    return expected, manifest
