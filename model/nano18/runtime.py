"""Decode with a verified specialist or one language path, chosen before generation."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import re

from model.nano import __main__ as nano
from model.nano11.sources import digest
from model.nano12.runtime import generate_counted as fallback
from model.nano17_bridge import runtime as previous
from . import calls,lookup,programs

HERE = Path(__file__).parent
PIN = HERE/"candidate.json"
EXPORT = previous.EXPORT.with_name("1.8")
HEAD = "tail.safetensors"
READERS = ("calls","programs","lookup")
IMPLEMENT = re.compile(r"\b(?:write|create|define|implement|complete|finish|build|provide|return|generate)"
                       r"\b[^\n.]{0,60}\b(?:function|implementation|method|python code)\b",re.I)
CALL = re.compile(r"\b(?:call|invoke|invocation|keyword arguments|use)\b",re.I)
CONSTRAINT = re.compile(r"\b(?:bullet points?|double quot(?:es|ation marks)|alphabetical order)\b",re.I)


def identity(folder):
    parent = previous.verify()
    code = {k:digest(HERE/k) for k in
            ("runtime.py","__main__.py","__init__.py","calls.py","programs.py","lookup.py")}
    files = dict(parent["package"]["files"])
    for name in [HEAD,*(r+".json" for r in READERS)]:
        files["1.8/"+name] = digest(folder/name)
    return dict(code=code,files=files,parent=digest(previous.PIN),
                weights=sha256(json.dumps(files,sort_keys=True).encode()).hexdigest())


def verify(folder=EXPORT):
    pin = json.loads(PIN.read_text())
    if pin["package"]!=identity(folder):
        raise ValueError("Changed Nano 1.8 package or dependencies")
    return pin


def lookup_prompt(text):
    """Accept the question on either side of a code block.

    Expose operator names for short arithmetic expressions. Only parse syntax,
    without running or importing user code.
    """
    prefix,sep,last = text.rstrip().rpartition("\n")
    if sep and re.match(r"\s*(?:which|identify|name|what)\b.*\b(?:function|method)\b",last,re.I):
        text = last+"\n"+prefix
    match = lookup.DECL.search(text)
    if not match or not re.search(r"\b(?:add|subtract|multipl|divid|modulo|power)",text[:match.start()],re.I):
        return text
    ops = {ast.Add:"add",ast.Sub:"subtract",ast.Mult:"multiply",ast.Div:"divide",
           ast.FloorDiv:"divide",ast.Pow:"power",ast.Mod:"modulo"}
    try:
        tree = ast.parse(text[match.start():])
    except (SyntaxError,ValueError,RecursionError,OverflowError):
        return text
    lines = text[match.start():].splitlines()
    for node in ast.walk(tree):
        if isinstance(node,ast.BinOp) and type(node.op) in ops:
            lines[node.lineno-1]+=" # "+ops[type(node.op)]
    return text[:match.start()]+"\n".join(lines)


class Decoder:
    def __init__(self,parent,language,readers):
        self.parent = parent
        self.language = language
        self.readers = readers
        self.tok = nano.Tokenizer()

    def confident_definition(self,text):
        # One token only. Keep the old decoder when it already strongly
        # recognizes a function-writing request in its own distribution.
        import mlx.core as mx
        ids = nano.prompt_ids(self.tok,text,1)
        logits,_ = self.parent.language(mx.array([ids]),None,only_last=True)
        scores = mx.softmax(logits[0,0].astype(mx.float32))
        return scores.max().item()>=.99 and self.tok.decode([scores.argmax().item()]).strip()=="def"

    def decide(self,text):
        # Defer when the earlier reader already selected a declared name.
        # Neither the input source nor any grading metadata enters this decision.
        if lookup.DECL.search(text):
            guess = lookup.predict(self.readers["lookup"],lookup_prompt(text))
            if guess:
                if self.parent.span(text) in lookup.DECL.findall(text):
                    return "parent",None
                return "lookup",guess
        if (":" in text and "(" in text and CALL.search(text)
                and not re.search(r"\b(?:do not|don't|never|without|no)\s+(?:\w+\s+){0,3}(?:call|invoke|use)\b",text,re.I)
                and (not lookup.DECL.search(text) or re.search(r"\b(?:call|invocation|invoke)\b",text,re.I))
                and not re.search(r"\b(?:json|implement|implementation|explain|define)\b",text,re.I)
                and (not IMPLEMENT.search(text) or re.search(r"\b(?:call|invocation)\b",text,re.I))):
            call = calls.predict(self.readers["calls"],text)
            if call:
                return "calls",call
        if (IMPLEMENT.search(text) or re.search(r"\bimplement\b[^\n]{0,50}\b\w+\s*\(",text,re.I)):
            if programs.request(text) and not self.confident_definition(text):
                program = programs.predict(self.readers["programs"],text)
                return ("programs",program) if program else ("language",None)
        if (CONSTRAINT.search(text) and re.search(r"\b(?:chose|selected|assigned|picked)\b",text,re.I)
                and self.parent.span(text) is None):
            return "language",None
        return "parent",None


def generate_counted(mx,net,tok,ids,limit,*,raw=False,changes=False):
    route,text = ("language",None) if raw else net.decide(tok.decode(ids[2:-1]))
    if route=="parent":
        if changes:
            return None
        return (*fallback(mx,net.parent,tok,ids,limit),route)
    if route=="language":
        return (*nano.generate_counted(mx,net.language,tok,ids,limit),route)
    tokens = tok.encode(text)
    return tok.decode(tokens[:limit]),len(tokens)<limit,min(limit,len(tokens)+1),route


def load(folder=EXPORT):
    import mlx.core as mx
    import mlx.nn as nn
    from model.nano.model import Decoder as Language
    pin = verify(folder)
    parent = previous.load()
    # Share immutable arrays only. Updating a separate module leaves the entire
    # original decoder, including the previous attention cache path, intact.
    adapted = Language("fp16")
    adapted.update(parent.language.parameters())
    tail = nn.Module()
    tail.layers = adapted.layers[-2:]
    tail.norm = adapted.norm
    tail.load_weights(str(folder/HEAD),strict=True)
    adapted.eval()
    mx.eval(adapted.parameters())
    readers = {k:json.loads((folder/(k+".json")).read_text()) for k in READERS}
    if verify(folder)!=pin:
        raise ValueError("Changed Nano 1.8 package while loading")
    return Decoder(parent,adapted,readers)
