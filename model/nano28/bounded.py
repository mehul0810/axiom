"""Conservative follow-up to the first 2.8 trial. No additional training."""
import argparse
import json
from pathlib import Path
import re
import sys

from axiom_resources import Planner,model_session
from model.nano import __main__ as nano
from model.nano11.sources import digest
from . import numeric,runtime

PIN = Path(__file__).with_suffix(".json")
_CONFLICT = re.compile(
    r"\b(?:unit[s]?|explanations?|reasons?|working|steps?|sentence|justify|rationale|"
    r"proof|suffix|prefix|spell|spelled|equation|roman|fraction|percent|currency|"
    r"reasoning|expressions?|append|explain|commentary|describe|letters|hexadecimal)\b",re.I)
_EXTRA = re.compile(
    r"(?:^|[.!?;\n|:])\s*(?:please )?(?:(?:give|answer|respond|return|reply|write|"
    r"output|report|provide|use|enter|state|type|send) )?"
    r"(?:(?:the|your|a|an|as|in|with|answer|result|final|whole|single|one|only|just) ){0,7}"
    r"(?:digits|integer|numeral|number|numeric answer)(?: only| alone| in digits)?"
    r"(?:,? (?:please|nothing else|no other text))?\s*(?=[.!;\n|]|$)",re.I)
_PROGRAM = re.compile(r"(?m)^\s*(?:\x60\x60\x60|def [a-zA-Z_]\w*\(|function \w+\(|class \w+[:(])")


def identity():
    runtime.verify()
    return dict(candidate=digest(runtime.PIN),plan=digest(runtime.HERE/"FOLLOWUP.md"),
                source=digest(Path(__file__)))


def verify():
    if identity()!=json.loads(PIN.read_text()):
        raise ValueError("Changed follow-up")
    return digest(PIN)


def eligible(text):
    if not isinstance(text,str) or not 12<=len(text)<=1536 or _CONFLICT.search(text):
        return
    parts = numeric.parse(text)
    if parts:
        return parts
    # Normalize only complete, explicitly constrained answer directives.
    for match in _EXTRA.finditer(text):
        cue = match.group().casefold()
        if not re.search(r"\b(?:only|just|single|one|alone|nothing else|no other text)\b",cue):
            continue
        prefix = text[:match.start()].rstrip()
        if prefix and prefix[-1] not in ".!?;":
            prefix+=match.group()[0]
        normalized = prefix+" Respond with digits only"+text[match.end():]
        return numeric.parse(normalized)


class Decoder(runtime.Decoder):
    def propose(self,text):
        parts = eligible(text)
        result = numeric.score(self.params,parts) if parts else None
        if result and result[1]>=self.params["margin"]:
            return result[0]

    @staticmethod
    def apply(tok,before,choice,cap):
        previous,stopped,used,route = before
        if choice and stopped and used<cap and route in ("fallback","grounded","evidence"):
            number = previous.strip()
            outside = (re.fullmatch(r"(?:0|[1-9][0-9]{0,6})",number)
                       and int(number) not in numeric.arithmetic.plausible(choice.facts))
            if outside or route=="fallback" and _PROGRAM.match(previous):
                # A generated program is not a quantity. Digits in its body
                # are not proposed answers. Keep the full charge for the draft.
                replacement = numeric.apply(tok,("",True,used,route),choice,cap)
                return replacement if replacement[2]>used else before
        return numeric.apply(tok,before,choice,cap)


def midpoint(mx):
    """Materialize one standalone 65M model in memory, with no extra weight file."""
    from model.nano.model import Decoder as Language
    a,b = (mx.load(str(p)) for p in (runtime.prior.MODEL,runtime.MODEL))
    if a.keys()!=b.keys():
        raise ValueError("Incompatible generators")
    net = Language("fp16")
    net.load_weights([(k,(x+b[k])*.5) for k,x in a.items()],strict=True)
    net.eval()
    mx.eval(net.parameters())
    if net.count()!=65_389_057:
        raise ValueError("Unexpected generator size")
    return net


def load(mx,raw=False):
    stamp = verify()
    if raw:
        model = midpoint(mx)
    else:
        trial = runtime.load()
        model = Decoder(trial.parent,trial.params)
    if verify()!=stamp:
        raise ValueError("Changed candidate during load")
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt",nargs="?")
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--raw",action="store_true",help="run the standalone midpoint")
    parser.add_argument("--max-tokens",type=int,default=384)
    args = parser.parse_args()
    if args.check==(args.prompt is not None) or not 1<=args.max_tokens<=384:
        parser.error("Choose a prompt or --check and set --max-tokens from 1 to 384.")
    if args.check:
        print("Nano 2.8 bounded preview",verify())
        return
    planner,tok = Planner("eco"),nano.Tokenizer()
    ids = nano.prompt_ids(tok,args.prompt,args.max_tokens)
    with model_session("nano",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        model = load(mx,args.raw)
        if planner(args.max_tokens).check().max_tokens<args.max_tokens:
            raise ValueError("Insufficient output budget")
        if args.raw:
            answer,stop,_ = nano.generate_counted(mx,model,tok,ids,args.max_tokens)
            route = "midpoint"
        else:
            answer,stop,_,route = model.generate(mx,tok,ids,args.max_tokens)
        print("Nano 2.8 bounded preview",route,file=sys.stderr)
        print(answer)
        if not stop:
            print("Generation reached the token limit.",file=sys.stderr)


if __name__=="__main__":
    try:
        main()
    except (KeyError,TypeError,ValueError,OSError,RuntimeError) as exc:
        sys.exit(f"Nano error: {exc}")
