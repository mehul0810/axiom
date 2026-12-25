"""Resumable, opt-in reasoning training. Completed weights use the existing adapter contract."""
from contextlib import contextmanager
import fcntl
from importlib.metadata import version
import io
from itertools import islice
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from axiom.runtime.backend import make_mlx_backend
from axiom_memory import plan_model
from axiom_models import check_snapshot, read_object, resolve_model_path
from axiom_resources import Planner, model_session
from tuning import adapters, datasets
from tuning.protocols import PROFILES
from tuning.datasets import digest, serialize
from tuning.train import BATCH, LIMIT, LR, SEED, assistant_loss, encode_pair

DOMAIN = "reasoning"
MODEL = "axiom-reason"
MAX_STEPS = datasets.COUNTS["train"] // BATCH
INTERVAL = 16


def _atomic(path, data):
    with TemporaryDirectory(dir=path.parent) as tmp:
        new = Path(tmp) / "write"
        new.write_bytes(data)
        new.replace(path)


@contextmanager
def _owner(folder):
    # Lock the directory inode so a crashed writer cannot leave a stale lock.
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("Another process owns this training run.") from error
        yield
    finally:
        os.close(fd)


def _config(run, name, manifest, spec, steps):
    if type(steps) is not int or not 1 <= steps <= MAX_STEPS:
        raise ValueError(f"Choose 1 to {MAX_STEPS} updates.")
    profile = dict(profile=manifest["profile"]) if "profile" in manifest else {}
    return dict(**profile, schema=1, run=run, model=MODEL, domain=DOMAIN, base=adapters.BASES[DOMAIN],
                revision=spec["revision"], repository=spec["repo"], dataset=name,
                dataset_sha256=digest(serialize(manifest)), steps=steps, seed=SEED,
                learning_rate=LR, batch_size=BATCH, limit=LIMIT, recipe=adapters.recipe(DOMAIN),
                versions={lib: version(lib) for lib in ("mlx", "mlx-lm", "numpy", "transformers")})


def _read(run):
    folder = datasets.directory("runs", run)
    if not folder.is_dir():
        raise ValueError(f"Unknown training run {run}. Check --run or use axiom train start.")
    state = read_object(folder / "state.json")
    cfg = state.get("config")
    if (not isinstance(cfg, dict) or cfg.get("run") != run or type(cfg.get("steps")) is not int
            or not 1 <= cfg["steps"] <= MAX_STEPS or not isinstance(cfg.get("dataset"), str)
            or type(state.get("completed")) is not int or not 0 <= state["completed"] <= cfg["steps"]):
        raise ValueError("Invalid training state.")
    if state["completed"] == 0:
        if set(state) != {"completed", "config"}:
            raise ValueError("Unexpected checkpoint fields at step zero.")
    else:
        for name in ("train_loss", "validation_before", "update_seconds"):
            value = state.get(name)
            if type(value) not in (float, int) or not 0 <= value < math.inf:
                raise ValueError(f"Invalid checkpoint field {name}.")
        if (type(state.get("trainable_parameters")) is not int or state["trainable_parameters"] <= 0
                or not isinstance(state.get("encoded_sha256"), str)):
            raise ValueError("Incomplete training state.")
    return folder, state


def _checkpoint(folder, state):
    slot = state.get("slot")
    if type(slot) is not int or slot not in (0, 1):
        raise ValueError("Invalid checkpoint slot.")
    data = adapters.read_weights(folder / f"checkpoint-{slot}.safetensors")
    if digest(data) != state.get("checkpoint_sha256"):
        raise ValueError("Checkpoint checksum mismatch.")
    return data


def status(run):
    folder, state = _read(run)
    output = adapters.location(run, DOMAIN)
    if output.exists():
        cfg = state["config"]
        record = read_object(output / "training.json")
        if (state["completed"] != cfg["steps"] or
                any(record.get(key) != value for key, value in state.items())):
            raise ValueError("Adapter does not belong to this run.")
        adapters.verified_adapter(run, DOMAIN, cfg["base"], cfg["revision"], profile=cfg.get("profile"))
        return dict(record, status="completed", evaluation=(folder / "comparison.json").is_file())
    if state["completed"]:
        _checkpoint(folder, state)
    try:
        with _owner(folder):
            label = "resumable"
    except ValueError:
        label = "running"
    return dict(state, status=label)


def _tensors(model, optimizer):
    from mlx.utils import tree_flatten
    return dict(tree_flatten({"model": model.trainable_parameters(), "adam": optimizer.state}))


def _restore(data, model, optimizer, completed):
    import mlx.core as mx
    from mlx.utils import tree_unflatten

    arrays = mx.load(io.BytesIO(data), format="safetensors")
    expected = _tensors(model, optimizer)
    if (arrays.keys() != expected.keys() or
            any(a.shape != expected[k].shape or a.dtype != expected[k].dtype for k, a in arrays.items())
            or arrays["adam.step"].item() != completed or arrays["adam.learning_rate"].item() != optimizer.learning_rate.item()
            or not mx.all(mx.stack([mx.all(mx.isfinite(v)) for v in arrays.values()])).item()):
        raise ValueError("Incompatible optimizer, step, or weights in checkpoint.")
    model.load_weights([(k[6:], v) for k, v in arrays.items() if k.startswith("model.")], strict=False)
    optimizer.state = tree_unflatten([(k[5:], v) for k, v in arrays.items() if k.startswith("adam.")])


def _fit(folder, state, splits, model, tokenizer, stop, planner, checkpoint):
    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx_lm.tuner.trainer import TrainingArgs, evaluate, iterate_batches, train
    from mlx.utils import tree_flatten

    profile = state["config"].get("profile")
    system = PROFILES[profile].SYSTEM if profile else None
    data = {s: [encode_pair(tokenizer, r["prompt"], r["answer"], system=system) for r in splits[s]]
            for s in ("train", "valid")}
    fingerprint = digest(serialize(data))
    done = state["completed"]
    if done and fingerprint != state.get("encoded_sha256"):
        raise ValueError("Training tokens changed. Use a new run.")
    # The frozen LoRA recipe disables dropout. Only initialization uses the MLX seed.
    mx.random.seed(SEED)
    params = adapters.prepare(model, DOMAIN)
    optimizer = optim.Adam(learning_rate=LR)
    optimizer.init(model.trainable_parameters())

    def validation():
        value = evaluate(model, data["valid"], BATCH, -1, max_seq_length=LIMIT, loss=assistant_loss)
        if not math.isfinite(value):
            raise ValueError("Non-finite validation loss.")
        return value

    if done:
        _restore(checkpoint, model, optimizer, done)
    else:
        state.update(encoded_sha256=fingerprint, validation_before=validation(),
                     trainable_parameters=sum(v.size for v in params.values()))
    started = time.monotonic()
    elapsed = state.get("update_seconds", 0)

    class Save:
        def on_train_loss_report(self, report):
            if not math.isfinite(report["train_loss"]):
                raise ValueError("Non-finite training loss.")
            step = done + report["iteration"]
            slot = 1 - state.get("slot", 1)
            buffer = io.BytesIO()
            mx.save_safetensors(buffer, _tensors(model, optimizer))
            raw = buffer.getvalue()
            _atomic(folder / f"checkpoint-{slot}.safetensors", raw)
            state.update(completed=step, slot=slot, checkpoint_sha256=digest(raw),
                         train_loss=report["train_loss"], update_seconds=round(elapsed + time.monotonic() - started, 3))
            _atomic(folder / "state.json", serialize(state))
            print(f"Checkpoint {step}/{state['config']['steps']}", flush=True)
            planner(BATCH * LIMIT).check()

    if stop > done:
        # Recreate the same seeded single-epoch permutation and skip committed batches.
        def remaining(**kwargs):
            return islice(iterate_batches(seed=SEED, **kwargs), done, stop)

        with TemporaryDirectory(dir=folder) as scratch:
            args = TrainingArgs(batch_size=BATCH, iters=stop - done, max_seq_length=LIMIT,
                                steps_per_report=min(stop - done, INTERVAL), steps_per_save=stop - done + 1,
                                adapter_file=str(Path(scratch) / adapters.WEIGHTS))
            train(model, optimizer, data["train"], args=args, loss=assistant_loss,
                  iterate_batches=remaining, training_callback=Save())
    if state["completed"] != stop:
        raise ValueError("Training ended before its last checkpoint.")
    if stop != state["config"]["steps"]:
        return
    after = validation()
    weights = dict(tree_flatten(model.trainable_parameters()))
    if not mx.all(mx.stack([mx.all(mx.isfinite(v)) for v in weights.values()])).item():
        raise ValueError("Non-finite adapter weights.")
    cfg = state["config"]
    output = adapters.location(cfg["run"], DOMAIN)
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp)
        mx.save_safetensors(str(staging / adapters.WEIGHTS), weights)
        record = dict(state, **cfg, validation_after=after, train_examples=len(data["train"]),
                      valid_examples=len(data["valid"]), mlx_peak_bytes=mx.get_peak_memory(),
                      weights_sha256=digest(adapters.read_weights(staging / adapters.WEIGHTS)))
        (staging / "adapter_config.json").write_bytes(serialize(cfg["recipe"]))
        (staging / "training.json").write_bytes(serialize(record))
        if output.exists():
            raise ValueError("Adapter already exists.")
        staging.rename(output)


def execute(run, *, dataset=None, steps=None, pause_after=None):
    folder = datasets.directory("runs", run)
    if adapters.location(run, DOMAIN).exists():
        raise ValueError("This adapter already exists. Choose a fresh --run.")
    resume = dataset is None
    if not resume and folder.exists():
        raise ValueError("Training run already exists. Use resume or choose a fresh --run.")
    if resume:
        _, state = _read(run)
        dataset, steps = state["config"]["dataset"], state["config"]["steps"]
    expected = state["config"].get("profile", datasets.DEFAULT) if resume else None
    splits, manifest = datasets.validate(dataset, expected_profile=expected)
    _, path, spec = resolve_model_path(adapters.BASES[DOMAIN], capability="code")
    if not spec.get("pinned_eval") or not spec.get("revision"):
        raise ValueError("Expected a pinned training model.")
    cfg = _config(run, dataset, manifest, spec, steps)
    done = state["completed"] if resume else 0
    if pause_after is not None and not done < pause_after < steps:
        raise ValueError("Pause at an absolute step after the last checkpoint and before completion.")
    stop = pause_after or steps
    plan_model(spec["size"], "training", context=BATCH * LIMIT)
    planner = Planner()
    with model_session("training", planner=planner):
        if adapters.location(run, DOMAIN).exists():
            raise ValueError("Adapter already exists.")
        if not resume:
            folder.mkdir(parents=True, mode=0o700, exist_ok=False)
        with _owner(folder):
            if resume:
                _, state = _read(run)
                if serialize(state["config"]) != serialize(cfg) or state["completed"] != done:
                    raise ValueError("Run, dataset, base or training settings changed.")
            else:
                state = dict(config=cfg, completed=0)
                _atomic(folder / "state.json", serialize(state))
            checkpoint = _checkpoint(folder, state) if done else None
            check_snapshot(path, spec)
            load, release, _ = make_mlx_backend(path)
            try:
                model, tokenizer = load()
                _fit(folder, state, splits, model, tokenizer, stop, planner, checkpoint)
            finally:
                model = tokenizer = None
                release()
    return status(run)
