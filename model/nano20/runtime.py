"""Run Nano 2.0 with direct generation or conservative, prompt-only routing."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import re

from model.nano import __main__ as nano
from model.nano11.sources import digest
from model.nano18 import programs as primitives
from model.nano18.lookup import DECL
from model.nano19 import runtime as prior
from . import grounding,programs

HERE = Path(__file__).parent
PIN = HERE/"candidate.json"
EXPORT = prior.EXPORT.with_name("2.0")
WEIGHTS = "model.safetensors"
FILES = (WEIGHTS,"programs.json")
ROUTES = ("fallback","language","program","instruction")
QUESTION = re.compile(r"\b(?:what|when|where|which|who|whose)\b",re.I)
CONTEXT = re.compile(r"\b(?:passage|excerpt|paragraph|note|message|meeting|shipment|collected)\b",re.I)


def identity(folder):
    prior.verify()
    code = {k:digest(HERE/k) for k in ("__init__.py","__main__.py","runtime.py","programs.py","grounding.py")}
    code["nano13/values.py"] = digest(HERE.parent/"nano13"/"values.py")
    files = {k:digest(folder/k) for k in FILES}
    return dict(files=files,code=code,parent=digest(prior.PIN),
                weights=sha256(json.dumps(files,sort_keys=True).encode()).hexdigest())


def verify(folder=EXPORT):
    pin = json.loads(PIN.read_text())
    if pin["package"]!=identity(folder):
        raise ValueError("Changed Nano 2.0 runtime, weights or dependency")
    return pin


def by_examples(text,name,params):
    """Use a unique trusted operation only on multiple independent visible checks."""
    if (len(text)>2048 or len(set(params))!=len(params)
            or not all(primitives.valid(p) for p in (name,*params))):
        return
    try:
        probes = prior.examples.probes(text,name)
    except (SyntaxError,ValueError,RecursionError,OverflowError):
        return
    if (len(probes)<3 or len(probes)!=len(re.findall(r">>>|\bassert\b",text))
            or len({repr(x) for x,_ in probes})<3 or len({repr(y) for _,y in probes})<2):
        return
    arity = len(probes[0][0])
    if arity!=len(params) or any(len(x)!=arity for x,_ in probes):
        return
    answers = []
    for label,form in primitives.forms().items():
        if len(form.args.args)!=arity or not prior.examples.consistent(label,probes):
            continue
        source = primitives.render(label,name,params)
        if source:
            answers.append(source)
            if len(answers)>1:
                return
    if answers:
        return answers[0]


def program(weights,text):
    """The fitted grammar only supports complete definitions and sequential results."""
    if len(text)>2048 or "(" not in text:
        return
    if re.search(r"\b(?:body|original|unmodified|initial|instead|ignore|except|unless)\b",text,re.I):
        return
    # Do not allow Markdown cleanup to alter a literal example. A standalone
    # closing docstring delimiter or code fence is safe to discard.
    marker = programs._EXAMPLE.search(text)
    if marker:
        for line in text[marker.start():].splitlines():
            if line.strip() in ('"""',"'''","```"):
                continue
            if any(mark in line for mark in ("`",'"""',"'''")):
                return
            # The grammar accepts a call followed by an arrow. Reject
            # arrows inside string literals before normalizing examples.
            sep = re.search(r"\)\s*(?:->|=>)",line)
            if sep:
                try:
                    call = ast.parse(line[:sep.start()+1].strip(),mode="eval").body
                except (ValueError,SyntaxError,RecursionError,OverflowError):
                    return
                if not isinstance(call,ast.Call):
                    return
    if re.search(r"(?:[.,;]|\b(?:then|next|before|after|followed by|and)\b)[^()]*\b(?:input|supplied)\b",text,re.I):
        return
    result = programs.predict(weights,text)
    if result or not marker:
        return result
    # A recognized specification which conflicts with an example must
    # abstain. Only infer behavior when the request is explicitly inductive.
    intro = text[:marker.start()].strip()
    header = re.fullmatch(r"(?:please )?(?:implement|write|define|create) (?:a python function )?"
                          r"([a-z_]\w*)\(([a-z_]\w*(?:, *[a-z_]\w*){0,2})\) (?:from |to match |to pass )"
                          r"(?:the |these )?(?:examples|tests)[.:]?",intro,re.I|re.ASCII)
    if header:
        lines = text[marker.start():].strip().splitlines()
        if all(line.strip().startswith("assert ") and "#" not in line for line in lines):
            return by_examples(text,header[1],[p.strip() for p in header[2].split(",")])


class Decoder:
    def __init__(self,previous,language,weights):
        self.previous = previous
        self.language = language
        self.weights = weights
        self.tok = nano.Tokenizer()

    def prefer_language(self,text):
        # Only switch from uncertain free generation to confident grounded
        # text. Preserve every prior span selected by the earlier readers.
        old = self.previous.previous
        if old.decide(text)[0]!="parent" or old.parent.span(text) is not None:
            return False
        import mlx.core as mx
        ids = mx.array([nano.prompt_ids(self.tok,text,1)])
        def confidence(model):
            logits,_ = model(ids,None,only_last=True)
            scores = mx.softmax(logits[0,0].astype(mx.float32))
            return scores.max().item(),self.tok.decode([scores.argmax().item()]).strip()
        certainty,piece = confidence(self.language)
        return bool(piece and piece.casefold() in text.casefold() and certainty>=.7
                    and confidence(old.parent.language)[0]<.5)

    def decide(self,text):
        answer = grounding.predict(text)
        if answer is not None:
            return "instruction",answer
        if "(" in text and len(DECL.findall(text))<2:
            result = program(self.weights,text)
            if result:
                return "program",result
        if self.previous.decide(text)[0]=="language":
            return "language",None
        if (text.count("?")==1 and 20<=len(text.split())<=150 and QUESTION.search(text)
                and CONTEXT.search(text) and "(" not in text and self.prefer_language(text)):
            return "language",None
        return "fallback",None


def generate_counted(mx,net,tok,ids,limit,*,raw=False):
    route,value = ("language",None) if raw else net.decide(tok.decode(ids[2:-1]))
    if route=="fallback":
        return prior.generate_counted(mx,net.previous,tok,ids,limit)[:3]+(route,)
    if route=="language":
        return nano.generate_counted(mx,net.language,tok,ids,limit)+(route,)
    encoded = tok.encode(value)
    return tok.decode(encoded[:limit]),len(encoded)<limit,min(len(encoded)+1,limit),route


def load(folder=EXPORT):
    import mlx.core as mx
    from model.nano.model import Decoder as Language
    pin = verify(folder)
    previous = prior.load()
    language = Language("fp16")
    language.load_weights(str(folder/WEIGHTS),strict=True)
    language.eval()
    mx.eval(language.parameters())
    if language.count()!=65389057 or verify(folder)!=pin:
        raise ValueError("Unexpected or changed model")
    return Decoder(previous,language,json.loads((folder/"programs.json").read_text()))
