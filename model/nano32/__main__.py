"""Run the standalone Nano 3.2 research checkpoint on this Mac."""
import argparse
from axiom_resources import model_session
from model.nano import __main__ as nano
from . import runtime


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-tokens",type=int,default=96)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--ask")
    args = parser.parse_args(argv)
    if not 1 <= args.max_tokens <= 384:
        parser.error("Choose a limit from 1 through 384.")
    try:
        if args.check:
            record = runtime.verify()
            print("Nano 3.2 experiment",record["counts"]["total"],record["weights"])
            return
        tok = nano.Tokenizer()
        ids = nano.prompt_ids(tok,args.ask,args.max_tokens)
        with model_session("nano",mode="eco"):
            import mlx.core as mx
            mx.set_default_device(mx.gpu)
            answer,stop = nano.generate(mx,runtime.load(),tok,ids,args.max_tokens)
        print(answer or "[empty answer]")
        if not stop:
            print("[token limit reached]")
    except FileNotFoundError:
        parser.error("Missing local Nano files. See model/nano32/README.md.")
    except ValueError as error:
        parser.error(str(error))


if __name__=="__main__":
    main()
