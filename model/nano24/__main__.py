"""Run the opt-in Nano 2.4 preview or its standalone language generator."""
import argparse
import sys

from axiom_resources import Planner, model_session
from model.nano import __main__ as nano
from . import runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt",nargs="?")
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--raw",action="store_true",help="run the updated generator alone")
    parser.add_argument("--max-tokens",type=int,default=384)
    args = parser.parse_args()
    if args.check==(args.prompt is not None) or not 1<=args.max_tokens<=384:
        parser.error("Choose a prompt or --check and set --max-tokens from 1 to 384.")
    if args.check:
        print("Axiom Nano 2.4 preview",runtime.verify()["files"][runtime.WEIGHTS])
        return
    tok = nano.Tokenizer()
    ids = nano.prompt_ids(tok,args.prompt,args.max_tokens)
    planner = Planner("eco")
    with model_session("nano",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        net = runtime.load(raw=args.raw)
        if planner(args.max_tokens).check().max_tokens<args.max_tokens:
            raise RuntimeError("Insufficient generation budget")
        answer,stop,_,route = runtime.generate_counted(mx,net,tok,ids,args.max_tokens,raw=args.raw)
        print("Nano 2.4 preview",route,file=sys.stderr)
        print(answer)
        if not stop:
            print("Generation reached the token limit.",file=sys.stderr)


if __name__=="__main__":
    try:
        main()
    except (KeyError,TypeError,ValueError,OSError,RuntimeError) as exc:
        sys.exit(f"Nano error: {exc}")
