"""Guard an additional frozen extractive head with the current structured readers."""
from hashlib import sha256
import json
from pathlib import Path
import re

from model.nano import __main__ as nano
from model.nano11.sources import digest
from model.nano14 import features,runtime as old
from model.nano17 import runtime as trial

HERE = Path(__file__).parent
PIN = HERE/"candidate.json"
EXPORT = trial.EXPORT.with_name("1.7-bridge")
HEAD = "span.safetensors"
WH = re.compile(r"\b(?:where|who|what|which|whose|whom)\b",re.I)
DENY = re.compile(r"\d|[{}<>@=+/\\*]|(?:\b(?:explain|json|xml|code|function|output format|"
                  r"uppercase|lowercase|letter|initials|spell|sort|reverse|true|false|yes|no)\b)",re.I)


def identity(folder):
    base = trial.verify()
    code = {k:digest(HERE/k) for k in ("runtime.py","__main__.py","path.py","__init__.py")}
    files = {**base["package"]["files"],HEAD:digest(folder/HEAD)}
    old_pin = json.loads((old.HERE/"candidate.json").read_text())
    if old_pin["spec"]["files"]!=old.files():
        raise ValueError("Changed 1.4 inference dependencies")
    return dict(code=code,files=files,parent=digest(trial.PIN),source=old_pin["weights"],
                weights=sha256(json.dumps(files,sort_keys=True).encode()).hexdigest())


def verify(folder=EXPORT):
    pin = json.loads(PIN.read_text())
    if pin["package"]!=identity(folder) or pin["selected"]!=trial.verify()["selected"]:
        raise ValueError("Changed 1.7 recovery model")
    return pin


class Actions:
    def __init__(self,previous,head,tok):
        self.previous = previous
        self.head = head
        self.tok = tok

    def span(self,text):
        import mlx.core as mx
        from model.nano14.head import choice,select
        data = features.encode(self.tok,text)
        if data is None:
            return None
        logits = self.head(self.previous.language,*map(mx.array,features.inputs([data])))
        if choice(logits[0][0],.96)!=features.SPAN:
            return None
        return select(text,data[0][0],logits,None)

    def protected(self,text):
        import mlx.core as mx
        # One frozen next-token decision. Preserve likely verbatim
        # completions, or any very confident continuation. Never sample
        # a full answer or inspect any test label to make this choice.
        tokens = nano.prompt_ids(self.tok,text,384)
        logits,_ = self.previous.language(mx.array([tokens]),None,only_last=True)
        scores = mx.softmax(logits[0,0].astype(mx.float32))
        first = scores.argmax().item()
        piece = self.tok.decode([first]).strip()
        return scores.max().item()>=.90 or (bool(piece) and
               any(word.startswith(piece) for word in re.findall(r"[\w'-]+",text)))

    def propose(self,text,mode):
        from . import path
        before = self.previous
        before.mode = mode
        if (len(text.encode())>1536 or text.count("?")!=1 or not WH.search(text)
                or DENY.search(text) or len(text.split())>150):
            return None
        if before.span(text) is not None:
            return None
        guess = path.predict(before.actions.reader,text) or self.span(text)
        if not guess or len(guess)>80 or self.protected(text):
            return None
        return guess


def load(folder=EXPORT,*,mode=None):
    from model.nano14.head import Head
    pin = verify(folder)
    previous = trial.load(mode=mode)
    head = Head()
    head.load_weights(str(folder/HEAD),strict=True)
    head.eval()
    if verify(folder)!=pin:
        raise ValueError("Changed package while loading")
    return trial.parent.Decoder(previous,Actions(previous,head,nano.Tokenizer()),previous.mode)
