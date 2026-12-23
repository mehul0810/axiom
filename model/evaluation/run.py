"""Record raw decoder replies for the frozen dialogue and coding packet."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import resource

ROOT = Path(__file__).resolve().parent
PINS = {
    "cases.json": "2315a5e840029cf2fc45aa4312d1644373905a6de645440fb21b56238872f1a6",
    "RUBRIC.md": "ec35c0fdf255880930af7a02419c666a7673008d536b0d354293771854e51b12",
}


def packet():
    files = {}
    for name, digest in PINS.items():
        data = (ROOT / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Frozen input changed: {name}")
        files[name] = data
    return json.loads(files["cases.json"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "gpu"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("choose a new output file in an existing directory")
    cases = packet()
    sys.path.insert(0, str(ROOT.parent / "v2.4"))
    from engine import limits, mx
    from generate import Generate
    from unified import decoder

    limits()
    mx.set_default_device(getattr(mx, args.device))
    metadata = args.checkpoint / "meta.json"
    before = metadata.read_bytes()
    started = time.perf_counter()
    net = decoder(args.checkpoint, attach=False)
    load_seconds = time.perf_counter() - started
    generate = Generate(net, tokens=192, temp=0, seed=171)
    results = []
    for row in cases:
        # Never pass criteria, identifiers or other cases to the decoder.
        started = time.perf_counter()
        answer = generate(row["prompt"], history=row["history"])
        results.append({"id": row["id"], "answer": answer,
                        "seconds": time.perf_counter() - started})
    if metadata.read_bytes() != before or packet() != cases:
        raise ValueError("Inputs changed during evaluation")
    report = dict(packet=PINS, device=args.device, temperature=0, seed=171,
                  max_tokens=192, load_seconds=load_seconds,
                  peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  checkpoint_sha256=net.checksum,
                  metadata_sha256=hashlib.sha256(before).hexdigest(), cases=results)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(f"Recorded {len(results)} replies in {args.output}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ImportError, ValueError, RuntimeError, KeyError) as exc:
        sys.exit(str(exc))
