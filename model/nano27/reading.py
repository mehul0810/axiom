"""Conservative reading follow-up. The earlier literal trial remains frozen for replay."""
import argparse
import json
from pathlib import Path
import re
import sys

from axiom_resources import Planner, model_session
from model.nano import __main__ as nano
from model.nano11.sources import normal, digest
from . import literal, runtime, selector

PIN = Path(__file__).with_suffix(".json")
_DIRECTIVE = re.compile(
    r"(?:^|[.!?\n:;]\s*)(?:please\s+)?(?:copy|extract|quote|"
    r"(?:return|give|use|provide|write|answer|reply|respond|output|report|repeat|say)\b"
    r"[^.?!\n]{0,90}\b(?:from the|verbatim|exact(?:ly)?|as (?:written|stated)|unknown|wording)|"
    r"if\b[^.?!\n]{0,80}\bunknown)\b",re.I)
_QUANTITY = re.compile(r"\b(?:how many|how much|how long|how often|how far|number of|count|"
                       r"sum|total|calculate|compute|difference|altogether)\b",re.I)


class Decoder(literal.Decoder):
    @staticmethod
    def apply(tok,before,proposal,limit,*,strict=False):
        trial = literal.Decoder.apply(tok,before,proposal,limit,strict=strict)
        if trial==before or trial[3]!="literal":
            return trial
        previous = normal(before[0]).strip(" \t\n.,!?:'\"")
        text = proposal.text
        parts = selector.reader._split(text)
        if (not parts or _QUANTITY.search(parts[1]) or not _DIRECTIVE.search(text)
                or previous in ("yes","no","true","false","none","unknown")
                or literal.supported(normal(text),previous)):
            return before
        return trial


def identity():
    return dict(trial=literal.verify(),source=digest(Path(__file__)))


def verify():
    if identity()!=json.loads(PIN.read_text()):
        raise ValueError("Reading guard changed")
    return digest(PIN)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt",nargs="?")
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--max-tokens",type=int,default=384)
    args = parser.parse_args()
    if args.check==(args.prompt is not None) or not 1<=args.max_tokens<=384:
        parser.error("Choose a prompt or --check and set --max-tokens from 1 to 384.")
    stamp = verify()
    if args.check:
        print("Nano 2.7 reading follow-up",stamp)
        return
    planner,tok = Planner("eco"),nano.Tokenizer()
    ids = nano.prompt_ids(tok,args.prompt,args.max_tokens)
    with model_session("nano",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        net = runtime.load()
        if verify()!=stamp or planner(args.max_tokens).check().max_tokens<args.max_tokens:
            raise ValueError("Changed model or insufficient budget")
        answer,stop,_,route = Decoder(net.parent,net.params).generate(mx,tok,ids,args.max_tokens)
        print("Nano 2.7 reading follow-up",route,file=sys.stderr)
        print(answer)
        if not stop:
            print("Generation reached the token limit.",file=sys.stderr)


if __name__=="__main__":
    try:
        main()
    except (KeyError,TypeError,ValueError,OSError,RuntimeError) as exc:
        sys.exit(f"Nano error: {exc}")
