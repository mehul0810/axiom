"""Run the local Axiom Nano research checkpoint. No chat backend or tools."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from axiom_resources import model_session
from .data import BASE
from .tokenizer import ASSISTANT, BOS, EOS, USER, Tokenizer

HERE = Path(__file__).parent
EXPORT = BASE / "1.0"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(folder):
    if not (folder/"meta.json").is_file():
        raise ValueError("No complete Nano export. See model/nano/README.md for training instructions.")
    meta = json.loads((folder/"meta.json").read_text())
    if (meta["step"] != meta["spec"]["total"] or meta["params"] != 65389057
            or meta["sha256"] != digest(folder/"model.safetensors")):
        raise ValueError("Invalid Nano checkpoint")
    for name in ("config.json", "model.py", "tokenizer.py", "vocab.json"):
        if meta["spec"]["files"][name] != digest(HERE/name):
            raise ValueError(f"Wrong Nano runtime file {name}")
    return meta


def prompt_ids(tok, prompt, limit):
    if not prompt.strip() or len(prompt) > 65536:
        raise ValueError("Provide a nonempty prompt of at most 65,536 characters.")
    tokens = [BOS, USER, *tok.encode(prompt), ASSISTANT]
    if len(tokens)+limit > 2048:
        raise ValueError("Shorten the prompt to fit the 2,048-token context.")
    return tokens


def generate(mx, net, tok, tokens, limit):
    return generate_counted(mx,net,tok,tokens,limit)[:2]


def generate_counted(mx, net, tok, tokens, limit):
    answer, cache = [], None
    for _ in range(limit):
        logits, cache = net(mx.array([tokens]), cache, only_last=True)
        token = int(mx.argmax(logits[0, 0]).item())
        if token in (BOS, EOS, USER, ASSISTANT):
            return tok.decode(answer), True, len(answer)+1
        answer.append(token)
        tokens = [token]
    return tok.decode(answer), False, limit


def dev_cases(tok):
    from .audit import arrays
    for row in arrays(BASE/"data")["dev"]:
        # Evaluate each packed turn independently, including the first one.
        start = 0
        for i, token in enumerate(row):
            if token == ASSISTANT:
                pos = i
            elif token == EOS:
                yield row[start:pos+1].tolist(), tok.decode(row[pos+1:i])
                start = i+1


def main(argv=None):
    parser = argparse.ArgumentParser(prog="axiom nano", description=__doc__)
    parser.add_argument("--version", choices=("1.0", "1.1", "1.2"), default="1.0",
                        help="select an independent local Nano checkpoint (default 1.0)")
    parser.add_argument("prompt", nargs="?")
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--check", action="store_true", help="verify export and runtime offline")
    parser.add_argument("--dev", action="store_true", help="score the original 1,024 Nano 1.0 development cases")
    args = parser.parse_args(argv)
    if sum((args.check, args.dev, args.prompt is not None)) != 1:
        parser.error("Choose a prompt, --check or --dev.")
    if not 1 <= args.max_tokens <= 384:
        parser.error("--max-tokens must be between 1 and 384.")
    folder = EXPORT if args.version=="1.0" else BASE/args.version
    if args.version=="1.2":
        from model.nano12 import runtime
        meta = runtime.verify(folder)
        decode = runtime.generate
    else:
        meta = verify(folder)
        decode = generate
    if args.check:
        print("Axiom Nano", args.version, meta["params"], meta["sha256"])
        return
    tok = Tokenizer()
    if not args.dev:
        ids = prompt_ids(tok, args.prompt, args.max_tokens)
    with model_session("nano", mode="eco"):
        import mlx.core as mx
        from .model import Decoder
        if args.version=="1.2":
            net = runtime.load(folder,meta)
        else:
            net = Decoder("fp16")
            net.load_weights(str(folder/"model.safetensors"), strict=True)
            net.eval()
            mx.eval(net.parameters())
        if args.dev:
            passed = total = 0
            for ids, expected in dev_cases(tok):
                reply, stopped = decode(mx, net, tok, ids, args.max_tokens)
                total += 1
                passed += int(stopped and reply == expected)
            print(json.dumps(dict(protocol="nano-familiar-dev", passed=passed, total=total,
                                  max_tokens=args.max_tokens, sha256=meta["sha256"])))
        else:
            reply, stopped = decode(mx, net, tok, ids, args.max_tokens)
            print(reply)
            if not stopped:
                print("Generation reached the token limit.", file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        sys.exit(f"Nano error: {exc}")
