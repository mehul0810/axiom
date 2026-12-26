"""Select an installed standalone Nano model. Original versions use their pinned CLI."""
import argparse
import json
import sys

from axiom_resources import model_session
from model.nano import __main__ as original
from model.nano12.runtime import generate
from . import runtime


def main(argv=None):
    parser = argparse.ArgumentParser(prog="axiom nano",description=__doc__)
    parser.add_argument("--version",choices=("1.0","1.1","1.2","1.3","1.4","1.5"),default="1.0")
    parser.add_argument("prompt",nargs="?")
    parser.add_argument("--check",action="store_true",help="verify the installed checkpoint")
    parser.add_argument("--max-tokens",type=int,default=96)
    parser.add_argument("--dev",action="store_true",help="use the original Nano 1.0 development set")
    args = parser.parse_args(argv)
    if args.version!="1.5":
        from model.nano14 import __main__ as previous
        return previous.main(argv)
    if sum((args.check,args.dev,args.prompt is not None))!=1 or not 1<=args.max_tokens<=384:
        parser.error("Choose a prompt, --check or --dev, and set --max-tokens from 1 to 384.")
    if not (runtime.EXPORT/"meta.json").is_file():
        raise ValueError("Nano 1.5 is not installed. See model/nano15/README.md or select an installed version.")
    meta = runtime.verify()
    pin = json.loads((runtime.HERE/"candidate.json").read_text())
    if (meta["sha256"],meta["params"],meta["spec"])!=(pin["weights"],pin["params"],pin["spec"]):
        raise ValueError("Installed model differs from the frozen Nano 1.5 checkpoint")
    if args.check:
        print("Axiom Nano",args.version,meta["params"],meta["sha256"])
        return
    tok = original.Tokenizer()
    if args.prompt is not None:
        ids = original.prompt_ids(tok,args.prompt,args.max_tokens)
    with model_session("nano",mode="eco"):
        import mlx.core as mx
        net = runtime.load(runtime.EXPORT,meta)
        if args.dev:
            passed = total = 0
            for ids,expected in original.dev_cases(tok):
                answer,stop = generate(mx,net,tok,ids,args.max_tokens)
                passed += int(stop and answer==expected)
                total += 1
            print(json.dumps(dict(protocol="nano-familiar-dev",passed=passed,total=total,
                                  max_tokens=args.max_tokens,sha256=meta["sha256"])))
        else:
            answer,stop = generate(mx,net,tok,ids,args.max_tokens)
            print(answer)
            if not stop:
                print("Generation reached the token limit.",file=sys.stderr)


if __name__=="__main__":
    try:
        main()
    except (KeyError,TypeError,ValueError,OSError,RuntimeError) as exc:
        sys.exit(f"Nano error: {exc}")
