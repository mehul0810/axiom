"""Record greedy replies from one trusted Axiom pilot in a fresh process."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

ROOT = Path(__file__).resolve().parent
PINS = {
    "cases.json": "1c504ce62e11468bb97269ca9dd8f74c725e34f40d762eccb92938c71077d638",
    "RUBRIC.md": "12bbb771ec60cb7123f8016d14a6a4df9a47e8b27985c29322a2b2c5a18d8a50",
}
COMMON = {
    "generate.py": "fde76da57688b76b43717e29da7bc9651ebe1fc6822abf3e0f6043d1903bc722",
    "tokenizer.py": "3e4ec54dd662b3cd2f3ef7e952de6726ddf4d8ae2d0bec6680008ab587797615",
    "vocab.json": "5b563e5dd8cec4690ff9ef33830c5cc7040b57bac40666c9b8c62dcbe0820ab8",
}
CONTEXT = 2048
CAP = 192


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def packet():
    for name, pin in PINS.items():
        if digest(ROOT / name) != pin:
            raise ValueError(f"Frozen input changed: {name}")
    return json.loads((ROOT / "cases.json").read_text(encoding="utf-8"))


def verify(folder, checkpoint):
    files = [*COMMON, "model.py", "config.json", "engine.py", "paths17.py"]
    sources = {name: digest(folder / name) for name in files}
    metadata = (checkpoint / "meta.json").read_bytes()
    meta = json.loads(metadata)
    spec = meta.get("spec", {})
    pins = spec.get("hashes", {})
    if any(sources[name] != pin for name, pin in COMMON.items()):
        raise ValueError("Incompatible generation code, tokenizer or vocabulary")
    for name in ("model.py", "config.json"):
        if pins.get(name) != sources[name]:
            raise ValueError(f"Missing or incompatible checkpoint pin for {name}")
    for name, pin in pins.items():
        if name in sources and sources[name] != pin:
            raise ValueError(f"Incompatible source: {name}")
    if spec.get("context", CONTEXT) != CONTEXT:
        raise ValueError("Checkpoint requires a different context limit")
    weights = digest(checkpoint / "model.safetensors")
    if weights != meta["sha256"]:
        raise ValueError("Checkpoint weights changed")
    return dict(checkpoint_sha256=weights, metadata_sha256=hashlib.sha256(metadata).hexdigest(),
                module_sha256=sources, expected_params=meta.get("params"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module-dir", type=Path, required=True,
                        help="trusted local pilot Python module directory")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "gpu"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("choose a new output file in an existing directory")
    cases = packet()
    folder = args.module_dir.resolve(strict=True)
    provenance = verify(folder, args.checkpoint)
    sys.path.insert(0, str(folder))
    from engine import limits, mx
    from generate import Generate
    from model import Decoder, CONTEXT as model_context

    if model_context != CONTEXT:
        raise ValueError("Both pilot decoders must support exactly 2048 tokens")
    limits()
    mx.set_default_device(getattr(mx, args.device))
    started = time.perf_counter()
    net = Decoder("fp16")
    net.load_weights(str(args.checkpoint / "model.safetensors"), strict=True)
    net.eval()
    mx.eval(net.parameters())
    load_seconds = time.perf_counter() - started
    if provenance["expected_params"] not in (None, net.count()):
        raise ValueError("Checkpoint parameter count differs from loaded model")
    generate = Generate(net, tokens=CAP, temp=0, seed=171)
    results = []
    for row in cases:
        prompt, history = row["prompt"], row["history"]
        expected = 3 + len(generate.tok.encode(prompt)) + sum(
            2 + len(generate.tok.encode(q)) + len(generate.tok.encode(" " + a))
            for q, a in history)
        if expected + CAP > CONTEXT or len(generate.prompt(prompt, history)) != expected:
            raise ValueError(f"History truncated for {row['id']}")
        start = time.perf_counter()
        answer = generate(prompt, history=history)
        results.append(dict(id=row["id"], answer=answer, seconds=time.perf_counter() - start,
                            prompt_tokens=expected))
    if provenance != verify(folder, args.checkpoint) or packet() != cases:
        raise ValueError("Inputs changed during evaluation")
    report = dict(**provenance, packet=PINS, runner_sha256=digest(Path(__file__)),
                  device=args.device, context=CONTEXT, params=net.count(), precision="fp16",
                  temperature=0, seed=171, max_tokens=CAP, load_seconds=load_seconds,
                  peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  cases=results)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(f"Recorded {len(results)} replies in {args.output}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ImportError, ValueError, RuntimeError, KeyError) as exc:
        sys.exit(str(exc))
