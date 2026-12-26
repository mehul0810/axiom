"""Route supported requests once. Every deferral uses the exact guarded 1.8 path."""
from hashlib import sha256
import json
from pathlib import Path
import re

from model.nano import __main__ as nano
from model.nano11.sources import digest
from model.nano18 import guard,runtime as prior
from . import examples,requests,trace

HERE = Path(__file__).parent
PIN = HERE/"candidate.json"
EXPORT = prior.EXPORT.with_name("1.9")
WEIGHTS = "model.safetensors"
FILES = (WEIGHTS,"composer.json","trace.json")
ROUTES = ("fallback","language","sequence","trace","execution","composition","example")
WRITE = re.compile(r"\b(?:implement|write|create|complete|define|finish|provide)\b",re.I)
CALL = re.compile(r"\b(?:invoke|invocation|call|keyword arguments)\b",re.I)


def identity(folder):
    guard.verify()
    code = {f:digest(HERE/f) for f in ("runtime.py","__init__.py","__main__.py","constraints.py",
                                      "composer.py","examples.py","sequences.py","trace.py","requests.py")}
    files = {f:digest(folder/f) for f in FILES}
    return dict(code=code,files=files,parent=digest(guard.PIN),
                weights=sha256(json.dumps(files,sort_keys=True).encode()).hexdigest())


def verify(folder=EXPORT):
    pin = json.loads(PIN.read_text())
    if identity(folder)!=pin["package"]:
        raise ValueError("Changed Nano 1.9 weights, runtime or dependencies")
    return pin


def reading(weights,text):
    # The symbolic reader substitutes variables. Preserve Python's eager
    # assignment semantics by rejecting assignments before a conditional.
    for body in re.split(r"\bdef\s+\w+\s*\(",text)[1:]:
        assignments = list(re.finditer(r"(?m)(?:^|[;:])\s*(\w+)\s*=(?!=)",body))
        if len({m[1] for m in assignments})!=len(assignments):
            return
        if assignments and re.search(r"[;\n][^\n;]*\bif\b",body[assignments[0].end():]):
            return
    # Removing function words can reverse noncommutative operations.
    if re.search(r"\b(?:subtract\w*|minus)\b[^.?!]*\bfrom\s+(?:-?\d+|zero|one|two|three|four|"
                 r"five|six|seven|eight|nine|ten)\b",text,re.I):
        return
    return trace.predict(weights,text)


class Decoder:
    def __init__(self,previous,language,composer,reader):
        self.previous = previous
        self.language = language
        self.composer = composer
        self.reader = reader

    def decide(self,text):
        declarations = prior.lookup.DECL.findall(text)
        if len(declarations)>=2:
            if len(declarations)==2:
                answer = requests.nested(text)
                if answer is not None:
                    return "execution",answer
                answer = reading(self.reader,text)
                if answer is not None:
                    return "trace",answer
            return "fallback",None
        chain = requests.arithmetic(text)
        if chain:
            return "sequence",chain
        if declarations and re.search(r"\b(?:no code|do not|don't|explain|explanation|javascript|java|"
                                      r"php|ruby|rust|typescript|swift)\b",text.split("def ",1)[0],re.I):
            return "fallback",None
        if ("(" in text and (WRITE.search(text) or declarations)) or prior.IMPLEMENT.search(text):
            if re.search(r"\b(?:then|next|after that)\b",text,re.I):
                from . import constraints
                program = constraints.predict(self.composer,requests.function_text(text))
                if program:
                    return "composition",program
            route,original = self.previous.decide(text)
            if route in ("programs","language"):
                weights = self.previous.trial.readers["programs"]
                conflict,replacement = examples.select(weights,text,original)
                if replacement:
                    return "example",replacement
                if conflict or route=="language":
                    return "language",None
        if ("(" in text and ":" in text and CALL.search(text)
                and not re.search(r"\b(?:not|don't|never|no|without|explain|json|implement|define)\b",text,re.I)
                and prior.calls._schema(text) and self.previous.decide(text)[0]=="parent"):
            return "language",None
        return "fallback",None


def generate_counted(mx,net,tok,ids,limit,*,raw=False,changes=False):
    route,value = ("language",None) if raw else net.decide(tok.decode(ids[2:-1]))
    if route=="fallback":
        if changes:
            return None
        return prior.generate_counted(mx,net.previous,tok,ids,limit)[:3]+(route,)
    if route=="language":
        return nano.generate_counted(mx,net.language,tok,ids,limit)+(route,)
    encoded = tok.encode(value)
    return tok.decode(encoded[:limit]),len(encoded)<limit,min(len(encoded)+1,limit),route


def load(folder=EXPORT):
    import mlx.core as mx
    from model.nano.model import Decoder as Language
    pin = verify(folder)
    previous = guard.Decoder(prior.load())
    language = Language("fp16")
    language.load_weights(str(folder/WEIGHTS),strict=True)
    language.eval()
    mx.eval(language.parameters())
    if language.count()!=pin["training"]["training"]["parameters"]:
        raise ValueError("Unexpected parameter count")
    result = Decoder(previous,language,json.loads((folder/"composer.json").read_text()),
                     json.loads((folder/"trace.json").read_text()))
    if verify(folder)!=pin:
        raise ValueError("Nano 1.9 changed while loading")
    return result
