"""Browse public Hugging Face metadata and find models within the local budget."""

from itertools import islice
import json
import re
import shutil

import axiom_hub as hub
import axiom_memory as memory
import axiom_models as registry

KINDS = ("text", "vision", "image")
_FIELDS = ["private", "gated", "disabled", "sha", "tags", "downloads", "pipeline_tag", "library_name"]
_SKIP_TAGS = {"gguf", "adapter", "lora", "sentence-similarity", "peft", "automatic-speech-recognition",
              "text-to-speech", "text-to-audio", "feature-extraction"}


def _label(value):
    """Bound untrusted Hub labels and keep terminal control characters out."""
    if isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.+-]{0,99}", value):
        return value


def _metadata(info):
    tags = getattr(info, "tags", None) or []
    tags = [s for s in tags[:256] if isinstance(s, str) and len(s) <= 120] if isinstance(tags, list) else []
    license_id = next((_label(s[8:]) for s in tags if s.startswith("license:")), None)
    card = getattr(info, "card_data", None)
    downloads = getattr(info, "downloads", None)
    return dict(repo=hub.validate_repo(getattr(info, "id", None)),
                revision=hub.validate_revision(getattr(info, "sha", None)),
                license=_label(getattr(card, "license", None)) or license_id,
                library=_label(getattr(info, "library_name", None)),
                task=_label(getattr(info, "pipeline_tag", None)),
                downloads=downloads if type(downloads) is int and downloads >= 0 else None), tags


def _kind(meta, files=()):
    if (meta["library"] == "mflux" or meta["task"] == "text-to-image"
            or "model_index.json" in files or "transformer/model.safetensors.index.json" in files):
        return "image"
    if meta["task"] in ("image-text-to-text", "visual-question-answering", "image-to-text"):
        return "vision"
    if meta["task"] == "text-generation":
        return "text"
    if not meta["task"]:
        return {"mlx": "text", "diffusers": "image"}.get(meta["library"])


def search(query, kind=None, limit=10):
    """Rank candidates from one bounded public listing. Tags alone cannot verify compatibility."""
    if not query.strip() or len(query) > 120 or not query.isprintable():
        raise ValueError("Enter 1 to 120 printable characters to search Hugging Face.")
    if not 1 <= limit <= 20:
        raise ValueError("Choose a result limit from 1 to 20.")
    sdk = hub._hub()
    # Request room for filtering adapters, other tasks and restricted results.
    bound = limit * 5
    try:
        with hub._quiet_transport():
            api = sdk.HfApi(endpoint=hub.ENDPOINT, token=False)
            results = api.list_models(search=query.strip(), sort="downloads", gated=False, token=False,
                                      limit=bound, expand=_FIELDS)
            candidates = list(islice(results, bound))
    except Exception as error:
        raise ValueError(f"Could not search Hugging Face ({type(error).__name__}). Check your connection.") from None

    rows = {}
    for model in candidates:
        if (getattr(model, "private", None) is not False or getattr(model, "gated", None) is not False
                or getattr(model, "disabled", False)):
            continue
        try:
            meta, tags = _metadata(model)
        except ValueError:
            continue
        if not meta["revision"] or _SKIP_TAGS.intersection(tags):
            continue
        category = _kind(meta)
        if not category or kind and kind != category:
            continue
        preferred = meta["library"] in ("mlx", "mflux", "diffusers") or "mlx" in tags
        rank = (not preferred, -(meta["downloads"] or 0), meta["repo"])
        rows[meta["repo"].lower()] = (rank, {**meta, "kind": category, "status": "unverified"})
    return [row for _, row in sorted(rows.values())[:limit]]


def _precision(config):
    for key in ("quantization", "quantization_config"):
        quantization = config.get(key)
        if isinstance(quantization, dict):
            bits = quantization.get("bits")
            if type(bits) is int and 1 <= bits <= 32:
                return f"{bits}-bit"
    return _label(config.get("dtype")) or _label(config.get("torch_dtype"))


def _describe(kind, spec, config, *, summary=None):
    summary = summary or {}
    bits = spec.get("bits")
    precision = f"{bits}-bit" if type(bits) is int and 1 <= bits <= 32 else None
    precision = precision or _precision(config) or _precision(summary)
    if not precision:
        match = re.search(r"-(\d{1,2})-?bit(?:-|$)", spec.get("repo", ""), re.I)
        if match:
            precision = f"{match[1]}-bit (name)"
    backend = "mlx-vlm" if kind == "vision" else "mlx-lm"
    return dict(architecture=_label(spec.get("family") or config.get("model_type") or summary.get("model_type")),
                precision=precision, backend=spec.get("backend") if kind == "image" else backend)


def _capacity(size, capacity, kind, dimensions, download):
    disk = size + memory.GIB if download else 0
    free = shutil.disk_usage(next(p for p in (registry.LOCAL, *registry.LOCAL.parents) if p.is_dir())).free
    return dict(size_bytes=size, disk_required_bytes=disk, disk_free_bytes=free,
                working_set_bytes=capacity.required, cache_bytes=capacity.cache_bytes,
                budget_gib=capacity.budget_gib,
                assumed_memory=capacity.assumed, context=capacity.context,
                dimensions=dimensions if kind == "image" else None,
                fits_disk=free >= disk)


def _check_kind(kind, spec, dimensions):
    if kind and spec and kind not in spec["capabilities"]:
        raise ValueError(f"This model does not support --kind {kind}.")
    if kind != "image" and any(n is not None for n in dimensions):
        raise ValueError("--width and --height apply only to image models.")
    return memory.image_dimensions(*dimensions)


def public_info(repo, revision=None, kind=None, dimensions=(None, None)):
    """Read one public listing and run the normal download preview against that revision."""
    from axiom_model_manager import preview

    hub.validate_repo(repo)
    revision = hub.validate_revision(revision)
    memory.image_dimensions(*dimensions)
    # Consult only the built-in catalog. Never send aliases or private import records.
    catalog = registry.load_registry()["models"]
    key = next((k for k, item in catalog.items() if item["repo"].lower() == repo.lower()), None)
    spec = catalog.get(key, {})
    if spec:
        pin = registry.pinned_snapshot(key)[0] if spec.get("pinned_eval") else spec.get("revision")
        if pin and revision and revision != pin:
            raise ValueError(f"The Axiom catalog requires revision {pin}.")
        revision = pin or revision
        kind = kind or registry.model_kind(spec)
    if kind:
        _check_kind(kind, spec, dimensions)
    info = hub.model_info(repo, revision)
    meta, _ = _metadata(info)
    selected = kind or _kind(meta, tuple(file.rfilename for file in info.siblings)) or "text"
    width, height = _check_kind(selected, spec, dimensions)
    summary = info.config if isinstance(getattr(info, "config", None), dict) else {}
    verified = {}
    row = {**meta, "source": "hub", "kind": selected}
    try:
        plan, properties, capacity = preview(
            repo, meta["revision"], registry.model_kind(spec) if spec else selected, spec,
            info=info, width=width, height=height, requested=selected, verified_config=verified,
        )
    except ValueError as error:
        row.update(status="preflight failed", reason=str(error))
    else:
        spec = properties.get("image", spec)
        row.update(_capacity(plan["size"], capacity, selected, (width, height), download=True))
        row["status"] = "preflight passed" if row["fits_disk"] else "insufficient disk"
    row.update(_describe(selected, spec, verified, summary=summary))
    parameters = getattr(getattr(info, "safetensors", None), "parameters", None)
    if not row["precision"] and isinstance(parameters, dict) and len(parameters) == 1:
        dtype = next(iter(parameters))
        if dtype in ("F16", "F32", "BF16"):
            row["precision"] = f"{dtype} (Hub tensors)"
    return row


def _local(item, kind, dimensions, *, verify=False, ceiling=None):
    """Read metadata without scanning every weight for a recommendation."""
    key = item["key"]
    kind = kind or registry.model_kind(item)
    width, height = _check_kind(kind, item, dimensions)
    folder = registry._location(key, item)
    config, cache = {}, None
    context = item.get("max_context", 8192)
    if item["installed"]:
        if verify:
            registry.resolve_model_path(key)
        if folder.parent == registry.MODELS_DIR:
            files = [p for p in islice(folder.iterdir(), hub.MAX_FILES + 2) if p.name != ".cache"]
            if len(files) > hub.MAX_FILES or any(p.is_symlink() or not p.is_file() for p in files):
                raise ValueError("Unexpected model directory contents.")
            size = sum(p.stat().st_size for p in files)
        else:
            entry = registry._matching_install(key, item)
            size = entry["size"]
            context = min(context, entry.get("max_context", context))
        if kind != "image":
            config = registry.read_object(folder / "config.json")
            cache = memory.cache_budget(config)
        status = "verified files" if verify else "installed"
        if not verify and folder.parent == registry.MODELS_DIR and not item.get("pinned_eval"):
            status = "legacy, unverified"
    else:
        if folder.exists() or (registry.LIBRARY / key).exists() or not item.get("approx_gb"):
            raise ValueError(f"Incomplete {key} installation. Run ./axiom models verify {key}.")
        size = int(item["approx_gb"] * 1_000_000_000)
        status = "catalog estimate"
    row = dict(key=key, kind=kind, repo=item["repo"], revision=item.get("revision"),
               installed=item["installed"], defaults=item["defaults"], capabilities=item["capabilities"],
               source=item.get("source", "hub"), status=status, **_describe(kind, item, config))
    if ceiling:
        context = min(context, ceiling)
    try:
        capacity = memory.plan_model(size, kind, context=context, cache=cache, pixels=width * height)
    except ValueError as error:
        return {**row, "status": "preflight failed", "size_bytes": size, "reason": str(error)}
    row.update(_capacity(size, capacity, kind, (width, height), download=not item["installed"]))
    if not row["fits_disk"]:
        row["status"] = "insufficient disk"
    return row


def recommend(purpose, dimensions=(None, None)):
    kind = purpose if purpose in ("image", "vision") else "text"
    _check_kind(kind, {}, dimensions)
    if purpose == "agent":
        from axiom_agent import CONTEXT as ceiling
    elif purpose == "code":
        from axiom_code import CONTEXT as ceiling
    else:
        ceiling = None
    rows = []
    for item in registry.list_models():
        if purpose not in item["capabilities"]:
            continue
        try:
            row = _local(item, kind, dimensions, ceiling=ceiling)
        except (OSError, ValueError):
            continue
        if not row.get("fits_disk") or row["status"] == "legacy, unverified":
            continue
        row["reason"] = "task default" if purpose in item["defaults"] else "fits estimated budget"
        rows.append(row)
    return sorted(rows, key=lambda r: (not r["installed"], purpose not in r["defaults"],
                                       r["working_set_bytes"], r["key"]))


def _show_search(args):
    rows = search(args.query, args.kind, args.limit)
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    if not rows:
        print("No matching public candidates in this result window. Try a different query or omit --kind.")
        return
    print("Public candidates by Hub metadata. Compatibility is unverified.")
    for row in rows:
        print(f"{row['repo']}  ·  {row['kind']}  ·  {row['library'] or 'unknown library'}"
              f"  ·  {row['license'] or 'unknown license'}")
    print("Check a candidate with ./axiom models info OWNER/REPO before downloading.")


def _budget(row):
    amount = row["working_set_bytes"] / memory.GIB
    scope = "x".join(map(str, row["dimensions"])) if row["dimensions"] else f"{row['context']:,} tokens"
    assumption = " (assuming 16 GiB)" if row["assumed_memory"] else ""
    return f"{amount:.2f} GiB of {row['budget_gib']:g} GiB at {scope}{assumption}"


def _show_info(args):
    dimensions = args.width, args.height
    if "/" in args.name:
        row = public_info(args.name, args.revision, args.kind, dimensions)
    else:
        key = registry.validate_key(args.name)
        if args.revision:
            raise ValueError("--revision requires a public OWNER/REPO.")
        item = next((m for m in registry.list_models() if m["key"] == key), None)
        if item is None:
            raise ValueError(f"Unknown model {key}. Use ./axiom models list or give a public OWNER/REPO.")
        row = _local(item, args.kind, dimensions, verify=True)
    if args.json:
        print(json.dumps(row, indent=2))
        return
    print(f"{row['repo']}  ·  {row['kind']}  ·  {row['status']}")
    print(f"Revision: {row.get('revision') or 'unpinned'}")
    print(f"Backend: {row['backend'] or 'unknown'}  ·  Architecture: {row['architecture'] or 'unknown'}"
          f"  ·  Precision: {row['precision'] or 'unknown'}")
    print(f"License: {row.get('license') or 'unknown'}")
    if row.get("capabilities"):
        tasks = (task for task in row["capabilities"] if task in registry.PURPOSES)
        print(f"Tasks: {', '.join(tasks)}")
    if row.get("installed"):
        print(f"Default for: {', '.join(row['defaults']) or 'none'}")
    if "reason" in row:
        print(row["reason"])
        return
    print(f"Model files: {row['size_bytes'] / memory.GIB:.2f} GiB  ·  Estimated memory: {_budget(row)}")
    if row["disk_required_bytes"]:
        print(f"Disk required: {row['disk_required_bytes'] / memory.GIB:.2f} GiB"
              f" ({row['disk_free_bytes'] / memory.GIB:.2f} GiB free)")
    if row["status"] == "preflight passed":
        size = f" --width {row['dimensions'][0]} --height {row['dimensions'][1]}" if row["dimensions"] else ""
        print(f"Preview: ./axiom models download {row['repo']} --kind {row['kind']}"
              f" --revision {row['revision']}{size} --dry-run")
    print("Runtime compatibility requires a successful load.")


def _show_recommend(args):
    rows = recommend(args.purpose, (args.width, args.height))
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    if not rows:
        print("No candidates fit the current estimates. Free disk space or try a smaller model or image.")
        return
    print(f"Suggested for {args.purpose}, preferring installed models and task defaults:")
    for row in rows:
        print(f"{row['key']}  ·  {row['status']}  ·  {row['reason']}  ·  {_budget(row)}")
    print("Estimates only. Use ./axiom models info KEY to inspect a model.")


def add_commands(commands):
    search_cli = commands.add_parser("search", help="search public Hugging Face metadata", allow_abbrev=False)
    search_cli.add_argument("query", help="search terms sent to Hugging Face")
    search_cli.add_argument("--limit", type=int, default=10, help="1 to 20 results (default: 10)")
    search_cli.set_defaults(handler=_show_search)
    info = commands.add_parser("info", help="inspect an offline key or public OWNER/REPO", allow_abbrev=False)
    info.add_argument("name", help="offline KEY or online OWNER/REPO")
    info.add_argument("--revision", help="full commit hash for a public repository")
    info.set_defaults(handler=_show_info)
    choices = commands.add_parser("recommend", help="rank installed and catalog models offline", allow_abbrev=False)
    choices.add_argument("--for", dest="purpose", choices=registry.PURPOSES, required=True)
    choices.set_defaults(handler=_show_recommend)
    for command in (info, search_cli):
        command.add_argument("--kind", choices=KINDS)
    for command in (info, choices):
        command.add_argument("--width", type=int, help="image width for the memory estimate")
        command.add_argument("--height", type=int, help="image height for the memory estimate")
    for command in (info, choices, search_cli):
        command.add_argument("--json", action="store_true", help="print machine-readable output")
