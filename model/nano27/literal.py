"""Post-trial literal-response check for Nano 2.7. Never used by the first run."""
import argparse
from pathlib import Path
import re
import sys

from axiom_resources import Planner, model_session
from model.nano import __main__ as nano
from model.nano11.sources import digest
from . import runtime, selector

PIN = Path(__file__).with_suffix(".json")
_COPY = re.compile(r"\b(?:copy|verbatim|quote|exact|exactly|extract|as (?:written|stated)|"
                   r"from the (?:text|passage|note|story)|wording|unknown)\b", re.I)


def supported(text, value):
    return bool(value and re.search(r"(?<!\w)"+re.escape(value)+r"(?!\w)",text,re.I))


class Decoder(runtime.Decoder):
    @staticmethod
    def apply(tok,before,proposal,limit,*,strict=False):
        first = selector.apply(tok,before,proposal,limit,strict=strict)
        previous,stop,used,route = before
        if (first!=before or strict or not proposal or proposal.kind!="language"
                or route!="fallback" or not stop or used>=limit):
            return first
        text,answer = proposal.text,proposal.answer
        parts = selector.reader._split(text)
        if (not parts or not _COPY.search(text) or re.search(r"\d",text) or answer=="unknown"
                or not supported(parts[0],answer) or previous.strip().lower()=="unknown"
                or supported(text,previous.strip(" \t\n.,!?:'\""))):
            return first
        value,ended,cost,_ = selector.completion(tok,answer,"literal",limit-used)
        if ended and value==answer:
            return answer,True,used+cost,"literal"
        return first


def identity():
    runtime.verify()
    return dict(candidate=digest(runtime.PIN),source=digest(Path(__file__)),
                plan=digest(runtime.HERE/"LITERAL.md"))


def verify():
    import json
    if identity()!=json.loads(PIN.read_text()):
        raise ValueError("Changed follow-up")
    return digest(PIN)


def load():
    stamp = verify()
    parent = runtime.load()
    if stamp!=verify():
        raise ValueError("Model changed during load")
    return Decoder(parent.parent,parent.params)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt",nargs="?")
    parser.add_argument("--max-tokens",type=int,default=384)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    if args.check==(args.prompt is not None) or not 1<=args.max_tokens<=384:
        parser.error("Choose a prompt or --check and set --max-tokens from 1 to 384.")
    if args.check:
        print("Nano 2.7 literal follow-up",verify())
        return
    tok,planner = nano.Tokenizer(),Planner("eco")
    ids = nano.prompt_ids(tok,args.prompt,args.max_tokens)
    with model_session("nano",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        policy = load()
        if planner(args.max_tokens).check().max_tokens<args.max_tokens:
            raise ValueError("Insufficient output budget")
        answer,stopped,_,route = policy.generate(mx,tok,ids,args.max_tokens)
        print("Nano 2.7 literal follow-up",route,file=sys.stderr)
        print(answer)
        if not stopped:
            print("Generation reached the token limit.",file=sys.stderr)


if __name__=="__main__":
    try:
        main()
    except (KeyError,TypeError,ValueError,OSError,RuntimeError) as exc:
        sys.exit(f"Nano error: {exc}")
