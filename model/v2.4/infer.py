"""Generate a greedy reply with a compatible Axiom decoder checkpoint."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="directory containing meta.json and model.safetensors")
    parser.add_argument("--device", choices=("cpu", "gpu"), required=True)
    parser.add_argument("--tokens", type=int, default=72, help="reply limit, 1 to 256")
    parser.add_argument("prompt")
    args = parser.parse_args()
    if not 1 <= args.tokens <= 256:
        parser.error("--tokens must be between 1 and 256")
    if not args.prompt.strip() or len(args.prompt) > 8192:
        parser.error("provide a non-empty prompt of at most 8192 characters")
    for name in ("meta.json", "model.safetensors"):
        path = args.checkpoint / name
        if not path.is_file():
            parser.error(f"missing checkpoint file {path}")

    try:
        from engine import limits, mx
        from generate import Generate
        from unified import decoder
    except ImportError as exc:
        parser.error(f"install MLX, NumPy and Tokenizers for Python 3.11 on Apple Silicon ({exc})")

    try:
        mx.set_default_device(getattr(mx, args.device))
        limits()
        net = decoder(args.checkpoint, attach=False)
        generate = Generate(net, tokens=args.tokens, temp=0, seed=171)
        print(generate(args.prompt) or "[No generated text]")
    except KeyError as exc:
        parser.error(f"missing checkpoint field {exc}")
    except (ValueError, OSError, RuntimeError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
