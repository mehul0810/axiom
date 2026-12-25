"""Train one experimental LoRA adapter offline on original Axiom examples."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from axiom.runtime.backend import encode_chat, make_mlx_backend
from axiom_assist import reply_guidance
from axiom_models import check_snapshot, resolve_model_path
from axiom_memory import plan_model
from axiom_resources import model_session
from tuning import datasets
from tuning.adapters import BASES, WEIGHTS, location, prepare, read_weights, recipe

LIMIT = 512
BATCH = 2
SEED = 1729
LR = 5e-5


def examples(domain, split):
    if domain == "reasoning":
        from tuning import reason_data
        return reason_data.examples(split)
    from tuning import code_data
    return code_data.examples(domain, split)


def encode_pair(tokenizer, prompt, answer, *, system=None):
    prefix = encode_chat(tokenizer, [{"role": "system", "content": system or reply_guidance(prompt)},
                                     {"role": "user", "content": prompt}])
    # Rendering a completed conversation can inject a thinking block missing
    # from the generation prefix. Use the exact runtime prefix and a single EOS.
    reply = tokenizer.encode(answer, add_special_tokens=False)
    if not reply or set(reply).intersection(tokenizer.all_special_ids) or tokenizer.eos_token_id is None:
        raise ValueError("Expected a plain, nonempty assistant target and a known stop token.")
    tokens = prefix + reply + [tokenizer.eos_token_id]
    if len(tokens) > LIMIT:
        raise ValueError("Training example would be truncated.")
    return tokens, len(prefix)


def assistant_loss(model, batch, lengths):
    from mlx_lm.tuner.trainer import default_loss
    import mlx.core as mx

    # Frozen hybrid blocks precede every trainable weight. They need no
    # backward pass, so use the same recurrent kernel used for inference.
    if model.training:
        for layer in model.layers:
            if hasattr(layer, "linear_attn"):
                layer.linear_attn.eval()
    # MLX-LM 0.32.2 compares 1-based target positions to an inclusive upper
    # bound. The last real target is EOS at length - 1, before batch padding.
    return default_loss(model, batch, lengths - mx.array([0, 1]))


def fit(model, tokenizer, domain, output, steps):
    import mlx.core as mx
    import mlx.optimizers as optim
    import numpy as np
    from mlx_lm.tuner.trainer import TrainingArgs, evaluate, train

    mx.random.seed(SEED)
    np.random.seed(SEED)
    data = {split: [encode_pair(tokenizer, *pair) for pair in examples(domain, split)]
            for split in ("train", "valid")}
    if any(not rows or len(rows) % BATCH for rows in data.values()):
        raise ValueError("Expected complete, nonempty batches.")
    args = TrainingArgs(batch_size=BATCH, iters=steps, max_seq_length=LIMIT,
                        steps_per_report=8, steps_per_save=steps + 1, adapter_file=str(output / WEIGHTS))
    params = prepare(model, domain)

    def validate():
        return evaluate(model, data["valid"], BATCH, -1, max_seq_length=LIMIT, loss=assistant_loss)

    before = validate()
    print(f"{domain}: {args.iters} updates, initial validation loss {before:.5f}", flush=True)
    train(model, optim.Adam(learning_rate=LR), data["train"], args=args, loss=assistant_loss)
    after = validate()
    if not all(map(math.isfinite, (before, after))):
        raise ValueError("Non-finite validation loss. No usable adapter recorded.")
    return dict(steps=args.iters, seed=SEED, batch_size=BATCH, learning_rate=LR,
                trainable_parameters=sum(v.size for v in params.values()),
                train_examples=len(data["train"]), valid_examples=len(data["valid"]),
                validation_before=before, validation_after=after,
                max_length=max(len(tokens) for rows in data.values() for tokens, _ in rows),
                encoded_sha256=hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest(),
                mlx_peak_bytes=mx.get_peak_memory())


def run(run_name, domain, steps=None):
    from importlib.metadata import version

    output = location(run_name, domain)
    if output.exists():
        raise ValueError("This run already contains that domain. Choose a new --run name.")
    epochs = 1 if domain == "reasoning" else 2
    maximum = epochs * len(examples(domain, "train")) // BATCH
    if steps is not None and not 1 <= steps <= maximum:
        raise ValueError(f"Choose 1 to {maximum} steps or omit --steps for the full run.")
    key, path, spec = resolve_model_path(BASES[domain], capability="code")
    if not spec.get("pinned_eval") or not spec.get("revision"):
        raise ValueError("Training needs a verified, pinned base.")
    plan_model(spec["size"], "training", context=BATCH * LIMIT)
    with model_session("training"):
        if domain == "reasoning" and datasets.directory("runs", run_name).exists():
            raise ValueError("This name is reserved by axiom train. Choose a new --run.")
        check_snapshot(path, spec)
        load, release, _ = make_mlx_backend(path)
        start = time.perf_counter()
        try:
            model, tokenizer = load()
            output.mkdir(mode=0o700, parents=True, exist_ok=False)
            record = fit(model, tokenizer, domain, output, steps or maximum)
        finally:
            model = tokenizer = None
            release()
    record.update(domain=domain, base=key, revision=spec["revision"], repository=spec["repo"],
                  mlx=version("mlx"), mlx_lm=version("mlx-lm"),
                  weights_sha256=hashlib.sha256(read_weights(output / WEIGHTS)).hexdigest(),
                  elapsed_s=round(time.perf_counter() - start, 3))
    # The final record is the completion marker. A partial run cannot be selected.
    for name, payload in (("adapter_config.json", recipe(domain)), ("training.json", record)):
        with (output / name).open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(f"Saved {output}\n{json.dumps(record, indent=2)}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="axiom tune", description=__doc__)
    parser.add_argument("domain", choices=BASES)
    parser.add_argument("--run", required=True, help="Local run name below local/adapters")
    parser.add_argument("--steps", type=int, help="Limit optimizer steps for a short smoke test")
    args = parser.parse_args(argv)
    try:
        run(args.run, args.domain, args.steps)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"Axiom tuning: {error}\n")


if __name__ == "__main__":
    main()
