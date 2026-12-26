"""Optional compatibility policy on top of frozen 1.8. The unguarded trial stays available."""
import argparse
import json
from pathlib import Path
import sys

from axiom_resources import model_session
from model.nano import __main__ as nano
from model.nano11.sources import digest
from . import runtime

VERSION = "1.8-guarded"
PIN = runtime.HERE/"guard.json"


def protect(text,route):
    # The expression decoder supports ONE function. Code with several
    # declarations can be a reading question or a multi-function project.
    # Let the old model handle it unless the reader identified a name.
    return route in ("programs","language") and len(runtime.lookup.DECL.findall(text))>1


class Decoder:
    def __init__(self,trial):
        self.trial = trial
        self.parent = trial.parent
        self.language = trial.language

    def decide(self,text):
        route,value = self.trial.decide(text)
        if protect(text,route):
            return "parent",None
        return route,value


def verify():
    candidate = runtime.verify()
    if json.loads(PIN.read_text())!=dict(source=digest(Path(__file__)),trial=digest(runtime.PIN)):
        raise ValueError("Changed compatibility policy")
    return candidate


def main(argv=None):
    parser = argparse.ArgumentParser(prog="axiom nano",add_help=False,allow_abbrev=False)
    parser.add_argument("--version")
    options,rest = parser.parse_known_args(argv)
    if options.version!=VERSION:
        from . import __main__ as trial
        if "--help" in rest or "-h" in rest:
            print("Additional version: 1.8-guarded (preserve multi-function reading).")
        return trial.main(argv)
    parser = argparse.ArgumentParser(prog="axiom nano --version "+VERSION,description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("prompt",nargs="?")
    group.add_argument("--check",action="store_true")
    group.add_argument("--dev",action="store_true")
    parser.add_argument("--max-tokens",type=int,default=96)
    args = parser.parse_args(rest)
    if not 1<=args.max_tokens<=384:
        parser.error("Set --max-tokens from 1 to 384.")
    pin = verify()
    if args.check:
        print("Axiom Nano",VERSION,pin["package"]["weights"],"policy",digest(PIN))
        return
    tok = nano.Tokenizer()
    if not args.dev:
        ids = nano.prompt_ids(tok,args.prompt,args.max_tokens)
    with model_session("nano",mode="eco"):
        import mlx.core as mx
        net = Decoder(runtime.load())
        if args.dev:
            passed = total = 0
            for ids,expected in nano.dev_cases(tok):
                answer,stop,_,_ = runtime.generate_counted(mx,net,tok,ids,args.max_tokens)
                passed+=int(stop and answer==expected)
                total+=1
            print(json.dumps(dict(protocol="nano-familiar-dev",version=VERSION,passed=passed,
                                  total=total,max_tokens=args.max_tokens,sha256=pin["package"]["weights"])))
        else:
            answer,stop,_,_ = runtime.generate_counted(mx,net,tok,ids,args.max_tokens)
            print(answer)
            if not stop:
                print("Generation reached the token limit.",file=sys.stderr)


if __name__=="__main__":
    try:
        main()
    except (KeyError,TypeError,ValueError,OSError,RuntimeError) as exc:
        sys.exit(f"Nano error: {exc}")
