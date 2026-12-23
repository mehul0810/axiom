"""Run fixed, decoder-only prompts and record timing and responses."""
import argparse
import hashlib
import json
import platform
import resource
import time
from pathlib import Path

CASES = (
    ("conversation", "I have ten minutes and a pencil. Suggest a drawing exercise."),
    ("coding", "Write a Python function that returns the largest number in a list."),
    ("revision", "The meeting moved from Monday to Thursday. Write an updated reminder."),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "gpu"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    from engine import limits, mx
    from generate import Generate
    from unified import decoder

    mx.set_default_device(getattr(mx, args.device))
    limits()
    metadata = (args.checkpoint / "meta.json").read_bytes()
    started = time.perf_counter()
    net = decoder(args.checkpoint, attach=False)
    load_seconds = time.perf_counter() - started
    generate = Generate(net, tokens=64, temp=0, seed=171)
    results = []
    for category, prompt in CASES:
        started = time.perf_counter()
        answer = generate(prompt)
        seconds = time.perf_counter() - started
        results.append(dict(category=category, prompt=prompt, answer=answer, seconds=seconds))
    if metadata != (args.checkpoint / "meta.json").read_bytes():
        raise RuntimeError("Checkpoint metadata changed during the benchmark")
    report = dict(
        device=args.device,
        platform=platform.platform(),
        checkpoint_sha256=net.checksum,
        metadata_sha256=hashlib.sha256(metadata).hexdigest(),
        seed=171,
        temperature=0,
        max_tokens=64,
        load_seconds=load_seconds,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        cases=results,
    )
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
