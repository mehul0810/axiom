"""Run the experimental standalone Nano generator on a local prompt."""
import argparse
import sys

from axiom_resources import Planner,model_session
from model.nano import __main__ as nano
from . import runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt",nargs="?")
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--max-tokens",type=int,default=384)
    args = parser.parse_args()
    if (args.check==(args.prompt is not None) or not 1<=args.max_tokens<=384
            or (args.prompt is not None and not args.prompt.strip())):
        parser.error("Choose a nonempty prompt or --check. The answer limit is 1 to 384 tokens.")
    try:
        if args.check:
            pin = runtime.verify()
            print("Axiom Nano 2.9 standalone",pin["params"],pin["weights"])
            return
        planner,tok = Planner("eco"),nano.Tokenizer()
        ids = nano.prompt_ids(tok,args.prompt,args.max_tokens)
        with model_session("nano",planner=planner):
            import mlx.core as mx
            mx.set_default_device(mx.gpu)
            net = runtime.load()
            if planner(args.max_tokens).check().max_tokens<args.max_tokens:
                raise ValueError("Insufficient output budget")
            answer,stop,_ = nano.generate_counted(mx,net,tok,ids,args.max_tokens)
            print(answer)
            if not stop:
                print("Generation reached the token limit.",file=sys.stderr)
    except (OSError,ValueError) as exc:
        parser.error(f"Cannot run the local preview. {exc}")


if __name__=="__main__":
    main()
