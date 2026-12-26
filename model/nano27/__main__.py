"""Run the experimental 2.7 selectors with retained Nano, or the standalone update."""
import argparse
import sys

from axiom_resources import Planner,model_session
from model.nano import __main__ as nano
from . import runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt",nargs="?")
    parser.add_argument("--check",action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--strict",action="store_true",help="keep all prior numerical answers")
    group.add_argument("--raw",action="store_true",help="use the selected 2.7 generator alone")
    parser.add_argument("--max-tokens",type=int,default=384)
    args = parser.parse_args()
    if args.check==(args.prompt is not None) or not 1<=args.max_tokens<=384:
        parser.error("Choose a prompt or --check and set --max-tokens from 1 to 384.")
    if args.check:
        pin = runtime.verify()
        print("Axiom Nano 2.7 preview",pin["weights"],pin["params"])
        return
    planner,tok = Planner("eco"),nano.Tokenizer()
    ids = nano.prompt_ids(tok,args.prompt,args.max_tokens)
    with model_session("nano",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        net = runtime.load(raw=args.raw,strict=args.strict)
        if planner(args.max_tokens).check().max_tokens<args.max_tokens:
            raise ValueError("Insufficient output budget")
        if args.raw:
            answer,stop,_ = nano.generate_counted(mx,net,tok,ids,args.max_tokens)
            route = "raw"
        else:
            answer,stop,_,route = net.generate(mx,tok,ids,args.max_tokens)
        print("Nano 2.7 preview",route,file=sys.stderr)
        print(answer)
        if not stop:
            print("Generation reached the token limit.",file=sys.stderr)


if __name__=="__main__":
    try:
        main()
    except (KeyError,TypeError,ValueError,OSError,RuntimeError) as exc:
        sys.exit(f"Nano error: {exc}")
