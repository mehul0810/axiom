"""Conservative inference boundary for the frozen 4.4 experiment."""
import ast
import re
from .binding import resolve
from .train import FIT,PIN,read,digest,Candidate,p


def guarded(text,original,weights):
    if len(text)>4096 or len(original)>4096:
        return original
    if re.search(r"\b(?:if|unless|except|million|billion|thousand|hundred|dozen|percent|times|double|twice|half)\b|\d\s*(?:%|[km]\b)",text,re.I):
        return original
    try:
        node = ast.parse(original.strip(),mode="eval").body
    except (SyntaxError,ValueError,RecursionError):
        node = None
    if isinstance(node,ast.Call) and not node.args and node.keywords:
        # Preserve exact keyword calls when the value representation is uncertain.
        from .binding import parse
        parsed = parse(text)
        if parsed and ast.unparse(node.func)==parsed[0] and {k.arg for k in node.keywords}==set(parsed[1]):
            return original
    return resolve(text,original,weights)


class Study:
    def __init__(self):
        from evals.nano40 import worker
        parent = Candidate()
        fit,seal = read(FIT),read(PIN)
        if (fit["seal"]!=digest(PIN) or seal["identity"]["parent"]!=parent.verify()
                or any(digest(p.ROOT/k)!=v for k,v in seal["identity"]["files"].items())):
            raise ValueError("Study identity changed")
        self.weights = fit["weights"]
        self.net = parent.load()
        self.nano = worker.nano

    def answer(self,text,cap=96):
        import mlx.core as mx
        ids = self.nano.prompt_ids(self.net.tok,text,cap)
        original = self.nano.generate_counted(mx,self.net,self.net.tok,ids,cap)[0]
        return guarded(text,original,self.weights)
