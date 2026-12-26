"""Preview the local 2.2 experiment independently of the installed Nano CLI."""
import argparse
import sys

from axiom_resources import Planner, model_session
from model.nano import __main__ as nano
from model.nano21 import runtime
from . import balanced_runtime as experiment
from . import preserved


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--raw", action="store_true", help="use the standalone trial generator")
    modes.add_argument("--trial", action="store_true", help="include the experimental generator with the clause mapping")
    parser.epilog = "By default use the trained clause mapping with the unchanged 2.1 generator."
    parser.add_argument("--max-tokens", type=int, default=384)
    args = parser.parse_args(argv)
    if not 1 <= args.max_tokens <= 384:
        parser.error("Use a limit from 1 to 384 tokens.")
    tok = nano.Tokenizer()
    ids = nano.prompt_ids(tok, args.prompt, args.max_tokens)
    planner = Planner("eco")
    with model_session("nano", planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        net = experiment.load(raw=args.raw) if args.raw or args.trial else preserved.load()
        if planner(args.max_tokens).check().max_tokens < args.max_tokens:
            raise RuntimeError("Insufficient resources for the requested generation budget.")
        answer, stop, _, route = runtime.generate_counted(mx, net, tok, ids, args.max_tokens, raw=args.raw)
        if route == "program" and runtime.Decoder.decide(net, tok.decode(ids[2:-1]))[0] == "header":
            route = "phrases"
        mode = "raw" if args.raw else "trial" if args.trial else "2.1 generator"
        print(f"Experimental Nano 2.2 ({mode}, {route})", file=sys.stderr)
        print(answer)
        if not stop:
            print("Generation reached the token limit.", file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        sys.exit(f"Nano 2.2 preview unavailable. {exc}")
