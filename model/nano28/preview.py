"""Opt-in 2.8 reader with additional format protections. Keeps trial weights unchanged."""
import argparse
import json
from pathlib import Path
import re
import sys

from axiom_resources import Planner,model_session
from model.nano import __main__ as nano
from model.nano11.sources import digest
from . import bounded,numeric,runtime

PIN = Path(__file__).with_suffix(".json")
_DIRECTIVE = re.compile(
    r"(?:^|[.!?;\n|:])\s*(?:please\s+)?(?:do not|don.t|never|also|include|write|add|show|"
    r"give|answer|respond|return|reply|output|report|provide|use|enter|state|type|send|"
    r"avoid|attach|keep|put|list|print|append|exclude|omit|format|label|name)\b",re.I)
_CODE = re.compile(
    r"^\s*\x60\x60\x60[^\n]*\n\s*(?:def\s+\w+\s*\(|class\s+\w+[:(]|function\s+\w+\s*\(|"
    r"(?:from|import)\s+\w+|(?:const|var|let)\s+\w+\s*=)")


def conflicts(text):
    # Ignore the standalone numeric output directive. Any second imperative
    # can change the required format, so keep the previous reader's response.
    stripped = numeric._REQUEST.sub(". ",text)
    stripped = bounded._EXTRA.sub(". ",stripped)
    return bool(_DIRECTIVE.search(stripped) or re.search(
        r"\b(?:both numbers|item name|do not|don.t|no digits|no numbers|instead of)\b",text,re.I))


class Decoder(bounded.Decoder):
    def propose(self,text):
        proposal = super().propose(text)
        if proposal and not conflicts(text):
            return proposal

    @staticmethod
    def apply(tok,before,choice,cap):
        text = before[0]
        # Absence from the expression grammar cannot disprove an answer.
        # Preserve every completed integer, even outside the reachable set.
        if text.strip().isnumeric() or re.fullmatch(r"[-+−]\s*\d+",text.strip()):
            return before
        if text.lstrip().startswith("\x60\x60\x60") and not _CODE.match(text):
            return before
        return bounded.Decoder.apply(tok,before,choice,cap)


def identity():
    return dict(parent=bounded.verify(),source=digest(Path(__file__)))


def verify():
    if identity()!=json.loads(PIN.read_text()):
        raise ValueError("Changed preview")
    return digest(PIN)


def load():
    stamp = verify()
    trial = runtime.load()
    if stamp!=verify():
        raise ValueError("Changed model during load")
    return Decoder(trial.parent,trial.params)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt",nargs="?")
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--max-tokens",type=int,default=384)
    args = parser.parse_args()
    if args.check==(args.prompt is not None) or not 1<=args.max_tokens<=384:
        parser.error("Choose a prompt or --check and set --max-tokens from 1 to 384.")
    if args.check:
        print("Nano 2.8 numerical preview",verify())
        return
    planner,tok = Planner("eco"),nano.Tokenizer()
    ids = nano.prompt_ids(tok,args.prompt,args.max_tokens)
    with model_session("nano",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        model = load()
        if planner(args.max_tokens).check().max_tokens<args.max_tokens:
            raise ValueError("Insufficient output budget")
        answer,stop,_,route = model.generate(mx,tok,ids,args.max_tokens)
        print("Nano 2.8 numerical preview",route,file=sys.stderr)
        print(answer)
        if not stop:
            print("Generation reached the token limit.",file=sys.stderr)


if __name__=="__main__":
    try:
        main()
    except (KeyError,TypeError,ValueError,OSError,RuntimeError) as exc:
        sys.exit(f"Nano error: {exc}")
