"""Prompt-only preview. A rejected span leaves the full original budget intact."""
import json
from pathlib import Path
import re

from model.nano import __main__ as nano
from model.nano11.sources import digest
from model.nano21 import apple
from model.nano23 import runtime as previous

HERE = Path(__file__).parent
FIT = nano.BASE/"experiment24"/"joint"
SELECTED = FIT.with_name("selected")
SELECTION = HERE/"selection.json"
WEIGHTS, READER = "model.safetensors","boundaries.safetensors"
FIT_PIN = HERE/"fit.json"
PIN = HERE/"candidate.json"
INHERIT = previous.INHERIT
ASK = re.compile(r"\b(?:who|which|what|when|whose|where|whom|copy|extract|look up|tell me|give me)\b",re.I)
OTHER = re.compile(r"[{}<>]|(?:\b(?:python|def|function|implement|javascript|json|xml|"
                   r"explain|justify|summarize|translate|calculate|multiply|sum|average|"
                   r"how many|how much|sort|uppercase|lowercase|reverse|initials|alphabetically|"
                   r"true or false|yes or no|write a|rewrite|rephrase|draft|bullet points?)\b)",re.I)


def eligible(text):
    return (isinstance(text,str) and 16<=len(text)<=1536 and 8<=len(text.split())<=200
            and text.count("?")<=1 and text.replace("\n"," ").replace("\t"," ").isprintable()
            and ASK.search(text) is not None and not OTHER.search(text))


def identity():
    fit = json.loads(FIT_PIN.read_text())
    parent = previous.verify()
    selection = json.loads(SELECTION.read_text())
    files = {WEIGHTS:digest(SELECTED/WEIGHTS),READER:digest(FIT/READER)}
    code = {name:digest(HERE/name) for name in ("runtime.py","network.py","__main__.py","__init__.py")}
    if (selection["identity"]["fit"]!=digest(FIT_PIN) or files[WEIGHTS]!=selection["weights"]
            or files[READER]!=fit["files"][READER] or fit["identity"]["parent"]!=parent["identity"]["parent"]
            or fit["identity"]["mlx"]!=parent["identity"]["mlx"]
            or fit["identity"]["sources"]["model/nano24/network.py"]!=code["network.py"]
            or fit["identity"]["sources"]["model/nano23/candidate.json"]!=digest(previous.PIN)):
        raise ValueError("Incompatible reader, generator or parent")
    return dict(files=files,code=code,fit=digest(FIT_PIN),selection=digest(SELECTION),parent=digest(previous.PIN))


def verify():
    pin = json.loads(PIN.read_text())
    if identity()!=pin:
        raise ValueError("Changed Nano 2.4 runtime or model")
    return pin


def extract(text,tok,ids,bounds,confidence):
    start,end = bounds
    if (not 2<=start<=end<len(ids)-1 or end-start>=24
            or not all(0.55<=p<=1 for p in confidence)):
        return
    # Reject fragments of words and any answer not present in the input verbatim.
    fragment = tok.decode(ids[start:end+1])
    answer = fragment.strip()
    if not answer or answer not in text or len(answer)>80 or len(answer.split())>5:
        return
    left = tok.decode(ids[2:start])
    right = tok.decode(ids[end+1:-1])
    if (left+fragment+right!=text
            or fragment[0].isalnum() and re.search(r"\w[./:'’-]?$",left)
            or fragment[-1].isalnum() and re.match(r"[./:'’-]?\w",right)
            or fragment[0].isdigit() and re.search(r"[+$£€\-−]$|\d,$",left)
            or fragment[-1].isdigit() and re.match(r"%|,\d",right)):
        return
    return answer


def prior_language(parent,text):
    """Follow the original top-level and nested policies down to free generation."""
    if parent.propose(text)!=INHERIT or parent.parent.decide(text)[0]!="fallback":
        return
    old = parent.parent.previous
    for _ in range(2):
        route,_ = old.decide(text)
        if route=="language":
            return old.language
        if route!="fallback":
            return
        old = old.previous
    route,_ = old.decide(text)
    if route=="language":
        return old.language
    if route=="parent" and old.parent.span(text) is None:
        return old.parent.language


class Decoder:
    def __init__(self,language,reader,parent):
        self.language,self.reader,self.parent = language,reader,parent
        self.tok = nano.Tokenizer()

    def suggest(self,text,ids):
        import mlx.core as mx
        states,_ = self.language.hidden(mx.array([ids]))
        probs = mx.softmax(self.reader(states,mx.array([len(ids)-1]))[0],axis=-1)
        return extract(text,self.tok,ids,probs.argmax(axis=1).tolist(),probs.max(axis=1).tolist())

    def propose(self,text):
        if not eligible(text):
            return INHERIT
        try:
            ids = nano.prompt_ids(self.tok,text,384)
        except ValueError:
            return INHERIT
        if len(ids)>384:
            return INHERIT
        answer = self.suggest(text,ids)
        if not answer:
            return INHERIT
        old = prior_language(self.parent,text)
        if old is None:
            return INHERIT
        # Preserve confident prior continuations and likely existing copies.
        # This is a single prefill. Do not sample a second response.
        import mlx.core as mx
        logits,_ = old(mx.array([ids]),only_last=True)
        probs = mx.softmax(logits[0,0].astype(mx.float32))
        piece = self.tok.decode([probs.argmax().item()]).strip()
        confidence = probs.max().item()
        if confidence>=0.90 or (piece and (len(piece)>=2 or confidence>=0.35)
                                and any(w.startswith(piece) for w in text.split())):
            return INHERIT
        return "span",answer


def load(*,raw=False):
    import mlx.core as mx
    from .network import Boundaries
    pin = verify()
    net = apple.language(SELECTED/WEIGHTS,pin["files"][WEIGHTS])
    reader = parent = None
    if not raw:
        reader = Boundaries()
        reader.load_weights(str(FIT/READER),strict=True)
        reader.eval()
        mx.eval(reader.parameters())
        parent = previous.load()
    if pin!=verify():
        raise ValueError("Changed weights during load")
    return Decoder(net,reader,parent)


def generate_counted(mx,net,tok,ids,limit,*,raw=False):
    if raw:
        return (*nano.generate_counted(mx,net.language,tok,ids,limit),"language")
    route,answer = net.propose(tok.decode(ids[2:-1]))
    if route=="inherit":
        return previous.generate_counted(mx,net.parent,tok,ids,limit)
    return previous.completion(tok,answer,route,limit)
