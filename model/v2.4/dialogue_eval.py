"""Record fixed multi-turn decoder responses for later manual evaluation."""
import argparse
import hashlib
import json
from pathlib import Path

# Prompts are fixed before comparing model candidates. Responses are not included.
CASES = (
    ("constraints", [("I'm practicing photography at home with only my phone.", "What would you like to try?")],
     "I have five minutes. Suggest one exercise."),
    ("revision", [("Write a friendly reminder for our book club on Friday.", "Book club meets Friday.")],
     "The meeting is actually on Sunday. Update the reminder."),
    ("topic_change", [("I want to bake bread.", "What kind of bread?")],
     "Changing subjects, what is a Python dictionary used for?"),
    ("coding", [("I have a Python list of prices.", "What do you need to do?")],
     "Write a function that returns only the prices greater than ten."),
    ("coding_revision", [("Write a function to square a number.", "def square(x):\n    return x * x")],
     "Change it so it works on a list of numbers."),
    ("uncertainty", [], "Who won the city chess tournament last week?"),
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
    net = decoder(args.checkpoint, attach=False)
    generate = Generate(net, tokens=96, temp=0, seed=171)
    results = []
    for category, history, prompt in CASES:
        results.append(dict(category=category, history=history, prompt=prompt,
                            answer=generate(prompt, history=history)))
    if metadata != (args.checkpoint / "meta.json").read_bytes():
        raise RuntimeError("Checkpoint metadata changed during evaluation")
    report = dict(checkpoint_sha256=net.checksum,
                  metadata_sha256=hashlib.sha256(metadata).hexdigest(),
                  device=args.device, seed=171, temperature=0,
                  max_tokens=96, cases=results)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
