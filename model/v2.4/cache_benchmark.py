"""Compare cached greedy generation with full-prefix recomputation."""
import argparse
import hashlib
import json
import platform
import statistics
import time
from pathlib import Path


class PrefixDecoder:
    """Use the original Generate sampling loop in both modes."""
    def __init__(self, net, cached, mx):
        self.net, self.cached, self.mx = net, cached, mx
        self.prefix = None
        self.calls = 0

    def __call__(self, ids, cache, only_last):
        self.calls += 1
        if self.cached:
            return self.net(ids, cache, only_last=only_last)
        self.prefix = ids if self.prefix is None else self.mx.concatenate(
            [self.prefix, ids], axis=1)
        logits, _ = self.net(self.prefix, None, only_last=only_last)
        return logits, None


class TokenTrace:
    """Capture the emitted IDs before the original tokenizer cleans the answer."""
    def __init__(self, tokenizer):
        self.encode = tokenizer.encode
        self.tokenizer = tokenizer

    def decode(self, tokens):
        self.ids = list(tokens)
        return self.tokenizer.decode(tokens)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--device", required=True, choices=("cpu", "gpu"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--prompt", default="I have ten minutes and a pencil. Suggest a drawing exercise.")
    parser.add_argument("--tokens", type=int, default=32)
    args = parser.parse_args()
    if not 2 <= args.tokens <= 128:
        parser.error("--tokens must be between 2 and 128")
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("choose a new output file in an existing directory")

    from engine import limits, mx
    from generate import Generate
    from unified import decoder

    limits()
    mx.set_default_device(getattr(mx, args.device))
    meta = args.checkpoint / "meta.json"
    metadata = meta.read_bytes()
    net = decoder(args.checkpoint, attach=False)
    generate = Generate(net, tokens=args.tokens, temp=0, seed=171)
    trace = TokenTrace(generate.tok)
    generate.tok = trace
    prompt_tokens = len(generate.prompt(args.prompt))

    def trial(mode):
        # Start each reply empty. Generate materializes logits at every step.
        generate.net = PrefixDecoder(net, mode == "cached", mx)
        mx.reset_peak_memory()
        start = time.perf_counter()
        answer = generate(args.prompt)
        elapsed = time.perf_counter() - start
        return dict(mode=mode, seconds=elapsed, mlx_peak_bytes=mx.get_peak_memory(),
                    calls=generate.net.calls, token_ids=trace.ids, answer=answer)

    modes = ("cached", "recomputed")
    warmup = [trial(mode) for mode in modes]
    samples = [trial(mode) for i in range(6)
               for mode in (modes if i % 2 == 0 else modes[::-1])]
    if metadata != meta.read_bytes():
        raise RuntimeError("Checkpoint metadata changed during the benchmark")
    match = all(row[k] == warmup[0][k] for row in warmup + samples
                for k in ("token_ids", "answer", "calls"))
    medians = {mode: statistics.median(r["seconds"] for r in samples if r["mode"] == mode)
               for mode in modes}
    valid = match and warmup[0]["calls"] > 1
    report = dict(
        device=args.device, platform=platform.platform(), checkpoint_sha256=net.checksum,
        metadata_sha256=hashlib.sha256(metadata).hexdigest(), prompt=args.prompt,
        prompt_tokens=prompt_tokens, max_tokens=args.tokens, temperature=0, seed=171,
        outputs_match=match, generated_tokens=len(warmup[0]["token_ids"]) if match else None,
        warmup=warmup, samples=samples, median_seconds=medians,
        speedup=medians["recomputed"] / medians["cached"] if valid else None,
        notes="Times include prompt encoding, prefill, greedy decoding and text cleanup. "
              "IDs exclude stop markers. Recomputed mode rebuilds attention and recall state. "
              "MLX peaks include resident weights and temporaries in one shared process. "
              "They do not measure isolated KV size or total system memory.")
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(f"Wrote {args.output}")
    if not valid:
        raise SystemExit("No comparable speedup: outputs differed or there was no cached step.")


if __name__ == "__main__":
    main()
