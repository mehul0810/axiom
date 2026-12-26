"""Opt-in 2.6 reader with the original integrated answer protections restored."""
import argparse
import json
from pathlib import Path
import sys

from axiom_resources import Planner, model_session
from model.nano import __main__ as nano
from model.nano11.sources import digest
from model.nano24 import preserved
from . import runtime

PIN = Path(__file__).with_suffix(".json")


class Decoder(runtime.Decoder):
    def propose(self, text):
        choice = super().propose(text)
        return None if choice is None else (text, choice)

    @staticmethod
    def apply(tok, before, decision, limit):
        if decision is None or preserved.protect(decision[0], before):
            return before
        return runtime.Decoder.apply(tok, before, decision[1], limit)


def identity():
    runtime.verify()
    return dict(parent=digest(runtime.PIN), source=digest(Path(__file__)),
                guard=digest(Path(preserved.__file__)))


def verify():
    if identity() != json.loads(PIN.read_text()):
        raise ValueError("Changed recovery or original preview")
    return digest(PIN)


def load(parent=None):
    stamp = verify()
    if parent is None:
        parent = runtime.prior.load()
    policy = Decoder(parent, json.loads(runtime.PARAMS.read_text()))
    if verify() != stamp:
        raise ValueError("Recovery changed during load")
    return policy


def main():
    parser = argparse.ArgumentParser(prog="python -m model.nano26.guarded", description=__doc__)
    parser.add_argument("prompt", nargs="?")
    parser.add_argument("--check", action="store_true", help="check the preview and recovery digests")
    parser.add_argument("--max-tokens", type=int, default=384, help="total output budget, 1 to 384 (default 384)")
    args = parser.parse_args()
    if args.check == (args.prompt is not None) or not 1 <= args.max_tokens <= 384:
        parser.error("Choose one prompt or --check and set --max-tokens from 1 to 384.")
    if args.check:
        print("Verified Nano 2.6 guarded preview, manifest SHA-256", verify())
        return
    tok, planner = nano.Tokenizer(), Planner("eco")
    ids = nano.prompt_ids(tok, args.prompt, args.max_tokens)
    with model_session("nano", planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        policy = load()
        if planner(args.max_tokens).check().max_tokens < args.max_tokens:
            raise ValueError("Insufficient output budget")
        answer, stopped, count, route = policy.generate(mx, tok, ids, args.max_tokens)
        print("Nano 2.6 guarded preview", route, count, "tokens", file=sys.stderr)
        print(answer)
        if not stopped:
            print("Generation reached the token limit.", file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        sys.exit(f"Nano error: {exc}")
