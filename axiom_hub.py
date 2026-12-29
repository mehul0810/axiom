"""Resolve public Hugging Face models, then fetch and verify one immutable snapshot."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import hashlib
import logging
import os
from pathlib import Path
import re
import shutil
import stat


ENDPOINT = "https://huggingface.co"
MAX_FILES = 256
_PARALLEL_SHARD_BYTES = 64 * 1024**2
MAX_BYTES = 128 * 1024**3
# The pinned Hub client limits HTTP (non-Xet) transfers to 50 decimal GB per file.
MAX_FILE_BYTES = 50_000_000_000
_REPO_PART = re.compile(r"\b[\w.-]{1,96}\b", re.ASCII)
_GIT_ID = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")
_COMPONENTS = {"text_encoder", "transformer", "vae"}
_IMAGE_DIRS = _COMPONENTS | {"tokenizer", "scheduler", "unet", "text_encoder_2", "tokenizer_2",
                              "feature_extractor", "safety_checker"}


def validate_repo(repo):
    if (not isinstance(repo, str) or len(repo) > 193 or repo.count("/") != 1
            or not all(_REPO_PART.fullmatch(part) for part in repo.split("/"))
            or ".." in repo or "--" in repo or repo.endswith(".git")):
        raise ValueError("Use a public Hugging Face model ID in the form owner/model.")
    return repo


def validate_revision(revision):
    if revision is None:
        return None
    if not isinstance(revision, str) or not _GIT_ID.fullmatch(revision.lower()):
        raise ValueError("Use a full Hugging Face commit hash or omit the revision.")
    return revision.lower()


def _hub():
    # Keep offline model listing and verification independent of the optional SDK.
    # Read by the SDK at first import. Use HTTPS and a staging-only cache, avoiding
    # Xet's separate user-wide cache and logs on large downloads.
    os.environ.update(HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_TELEMETRY="1",
                      HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
                      HF_HUB_VERBOSITY="critical", HF_DEBUG="0")
    try:
        import huggingface_hub
        from huggingface_hub import constants
    except ImportError:
        raise ValueError("Run ./setup.sh --skip-model to install the Hugging Face client.") from None
    if not constants.HF_HUB_DISABLE_XET:
        raise ValueError("Restart the download with ./axiom models download to isolate the Hub cache.")
    return huggingface_hub


@contextmanager
def _quiet_transport():
    # Retry logs can include signed CDN URLs. Hub warning headers can also ask
    # users to authenticate. Keep our own diagnostics and progress independent.
    names = ("huggingface_hub", "huggingface_hub.file_download", "huggingface_hub.utils._http",
             "httpx", "httpx2", "httpcore", "httpcore2")
    loggers = [logging.getLogger(name) for name in names]
    levels = [logger.level for logger in loggers]
    try:
        for logger in loggers:
            logger.setLevel(logging.CRITICAL + 1)
        yield
    finally:
        for logger, level in zip(loggers, levels):
            logger.setLevel(level)


def _inference_file(name, kind=None):
    if not isinstance(name, str) or len(name) > 200:
        return False
    directory, _, leaf = name.rpartition("/")
    if directory and (kind in ("text", "vision") or directory not in _IMAGE_DIRS):
        return False
    if kind == "image" and not directory:
        return name in ("model_index.json", "mflux_model.json")
    if kind == "text" and leaf.endswith((".safetensors", ".safetensors.index.json")):
        if not leaf.startswith("model"):  # mlx_lm loads only model*.safetensors.
            return False
    return (not name.startswith("/") and ".." not in leaf
            and re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9._-]*", leaf) is not None
            and (leaf.endswith((".safetensors", ".json", ".jinja", ".txt")) or leaf == "tokenizer.model"))


def manifest_size(files, *, sizes_only=False):
    """Check saved manifests as strictly as new metadata before using any paths."""
    if not isinstance(files, dict) or not 0 < len(files) <= MAX_FILES:
        raise ValueError(f"Expected between 1 and {MAX_FILES} model files.")
    total = 0
    seen = set()
    for name, meta in files.items():
        if not _inference_file(name) or name.lower() in seen:
            raise ValueError("Unsafe or duplicate model filename.")
        seen.add(name.lower())  # Default macOS volumes are case insensitive.
        if not isinstance(meta, dict) or type(meta.get("size")) is not int or meta["size"] <= 0:
            raise ValueError(f"Missing or invalid size for {name}.")
        if meta["size"] > MAX_FILE_BYTES:
            raise ValueError(f"{name} exceeds the 50 GB per-file limit. Choose a sharded model.")
        total += meta["size"]
        if sizes_only:  # Offline import preview, before hashing the local source.
            continue
        sha, blob = meta.get("sha256"), meta.get("blob_id")
        if sha is not None:
            if blob is not None or not isinstance(sha, str) or not re.fullmatch("[0-9a-f]{64}", sha):
                raise ValueError(f"Invalid SHA-256 metadata for {name}.")
        elif not isinstance(blob, str) or not _GIT_ID.fullmatch(blob):
            raise ValueError(f"Missing or invalid Git blob ID for {name}.")
    if total > MAX_BYTES:
        raise ValueError("Model exceeds the 128 GiB download limit.")
    return total


def model_info(repo, revision=None):
    """Get one public, revision-checked listing for discovery or installation."""
    validate_repo(repo)
    revision = validate_revision(revision)
    hub = _hub()
    try:
        with _quiet_transport():
            info = hub.HfApi(endpoint=ENDPOINT, token=False).model_info(
                repo, revision=revision, files_metadata=True, token=False, timeout=20,
            )
    except Exception as exc:
        # SDK errors can include signed URLs. Keep the diagnostic local and bounded.
        raise ValueError(f"Could not read {repo} ({type(exc).__name__}). Check your connection, "
                         "revision and public model ID.") from None
    _check_listing(info, repo, revision)
    return info


def _check_listing(info, repo, revision):
    if info.private or info.gated or getattr(info, "disabled", False):
        raise ValueError("Only public, ungated Hugging Face models are supported.")
    commit = validate_revision(info.sha)
    if (not commit or revision and commit != revision
            or not isinstance(info.id, str) or info.id.lower() != repo.lower()):
        raise ValueError("Hugging Face returned a different model or revision.")
    if not info.siblings or len(info.siblings) > 4096:
        raise ValueError("Missing or oversized Hugging Face file listing.")
    return commit


def plan_download(repo, revision=None, *, kind="text", info=None):
    """Never use a moving branch for the transfer, even with a reused listing."""
    validate_repo(repo)
    revision = validate_revision(revision)
    if kind not in ("text", "vision", "image"):
        raise ValueError("Choose a text, vision or image model.")
    if info is None:
        info = model_info(repo, revision)
    commit = _check_listing(info, repo, revision)
    files = {}
    for item in info.siblings:
        name = item.rfilename
        if not _inference_file(name, kind):
            continue
        if name in files:
            raise ValueError(f"Duplicate Hugging Face model file {name}.")
        if item.lfs is not None:
            if item.lfs.size != item.size or not item.lfs.sha256:
                raise ValueError(f"Invalid Hugging Face LFS metadata for {name}.")
            files[name] = dict(size=item.size, sha256=item.lfs.sha256, blob_id=None)
        else:
            files[name] = dict(size=item.size, sha256=None, blob_id=item.blob_id)
    size = manifest_size(files)
    weights = {name.partition("/")[0] for name in files if name.endswith(".safetensors")}
    if kind == "image":
        native = _COMPONENTS <= weights and "tokenizer/tokenizer.json" in files
        diffusion = {"unet", "text_encoder", "vae"} <= weights and "model_index.json" in files
        if not (native or diffusion):
            raise ValueError("Expected a complete text-to-image repository with safetensors components. "
                             "Single-file checkpoints, adapters and pickle weights are unsupported.")
    elif "config.json" not in files or not weights:
        raise ValueError("Expected top-level config.json and safetensors weights.")
    return dict(repo=repo, revision=commit, files=files, size=size)


def _identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_nlink


def _verify_file(directory, leaf, name, meta):
    size = meta["size"]
    expected = meta.get("sha256") or meta["blob_id"]
    digest = hashlib.sha256() if len(expected) == 64 else hashlib.sha1()
    if not meta.get("sha256"):
        # Git object IDs cover the blob header too. LFS hashes cover just the data.
        digest.update(f"blob {size}\0".encode("ascii"))
    fd = os.open(leaf, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size != size:
            raise ValueError(f"Unexpected file type, link or size for {name}.")
        remaining = size
        while remaining:
            chunk = stream.read(min(remaining, 4 * 1024**2))
            if not chunk:
                raise ValueError(f"Truncated model file {name}.")
            digest.update(chunk)
            remaining -= len(chunk)
        if stream.read(1) or digest.hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {name}.")
        if _identity(os.fstat(fd)) != _identity(info):
            raise ValueError(f"Model file changed during verification: {name}.")
        return _identity(info)


def verify_files(folder, files):
    """Verify exactly this file set without following links or opening unrelated files."""
    manifest_size(files)
    directories = {name.partition("/")[0] for name in files if "/" in name}
    missing = set(files)
    pending = {}
    identities = []

    def collect(path, parent=None, prefix=""):
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
        stack.callback(os.close, fd)
        identities.append((parent, path, _identity(os.fstat(fd))))
        with os.scandir(fd) as entries:
            for entry in entries:
                name = prefix + entry.name
                info = entry.stat(follow_symlinks=False)
                if name in directories and stat.S_ISDIR(info.st_mode):
                    collect(entry.name, fd, name + "/")
                elif name in missing and stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                    missing.remove(name)
                    identity = _identity(info)
                    identities.append((fd, entry.name, identity))
                    pending[name] = fd, entry.name, files[name].copy(), identity
                else:
                    raise ValueError("Unexpected entry or symlink in model directory.")

    def verify(name):
        fd, leaf, meta, identity = pending[name]
        if _verify_file(fd, leaf, name, meta) != identity:
            raise ValueError(f"Model file replaced during verification: {name}.")

    try:
        # Only the caller inventories names. Keep the directory handles valid
        # until all readers have joined, even on checksum failure or interrupt.
        with ExitStack() as stack:
            collect(folder)
            if missing:
                raise ValueError(f"Missing model file {min(missing)}.")
            shards = []
            for name, (_, _, meta, _) in pending.items():
                if name.endswith(".safetensors") and meta["size"] >= _PARALLEL_SHARD_BYTES:
                    shards.append(name)
                else:
                    verify(name)
            if len(shards) > 1:
                shards.sort(key=lambda name: (-pending[name][2]["size"], name))
                with ThreadPoolExecutor(max_workers=min(3, len(shards))) as pool:
                    list(pool.map(verify, shards))
            elif shards:
                verify(shards[0])
            # Reject an already-hashed peer changing while another reader ran.
            for parent, path, identity in identities:
                if _identity(os.stat(path, dir_fd=parent, follow_symlinks=False)) != identity:
                    raise ValueError("Model directory changed during verification.")
    except OSError:
        raise ValueError("Cannot read model files. Check permissions and remove any links.") from None


def download_plan(plan, staging: Path, *, progress=None):
    """Download to an empty private directory. Report (index, count, name, bytes) before each file."""
    repo = validate_repo(plan.get("repo"))
    revision = validate_revision(plan.get("revision"))
    files = plan.get("files")
    if not revision or manifest_size(files) != plan.get("size"):
        raise ValueError("Expected a pinned model plan with an exact size.")
    staging = Path(staging)
    if staging.is_symlink() or not staging.is_dir() or any(staging.iterdir()):
        raise ValueError("Expected an empty local staging directory without symlinks.")
    staging = staging.resolve()  # The SDK canonicalizes macOS's /var and /tmp aliases.
    hub = _hub()
    cache = staging / ".cache"
    for index, name in enumerate(files, start=1):
        if progress is not None:
            progress(index, len(files), name, files[name]["size"])
        try:
            with _quiet_transport():
                downloaded = hub.hf_hub_download(
                    repo_id=repo, filename=name, revision=revision, endpoint=ENDPOINT, token=False,
                    local_dir=staging, cache_dir=cache, force_download=True, etag_timeout=20,
                )
        except Exception as exc:
            raise ValueError(f"Could not download {name} ({type(exc).__name__}). "
                             "Check your connection and available storage.") from None
        if Path(downloaded) != staging / name:
            raise ValueError("Unexpected download location.")
    if cache.is_symlink():
        raise ValueError("Unexpected Hugging Face cache symlink.")
    if cache.is_dir():
        shutil.rmtree(cache)
    verify_files(staging, files)
