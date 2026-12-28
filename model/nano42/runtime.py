"""Single-turn greedy inference. Pin one decoder for the whole completion."""
import re
from model.nano.tokenizer import BOS, USER, ASSISTANT
from model.nano41.train import read,digest
from evals.nano41 import Pilot
from evals.nano40 import Arm
from .train import FIT,ROOT,WEIGHTS,p


def requested(text):
    return bool(re.search(r"\b(?:call|invoke|invocation)\b",text,re.I)
                and re.search(r"\b(?:python|keywords?|arguments?)\b",text,re.I)
                and re.search(r"\b\w+\(\s*\w+\s*:\s*int(?:\s*,\s*\w+\s*:\s*int)*\s*\)",text)
                and not re.search(r"\b(?:do not|don't|never|without|explain|define|implement)\b",text,re.I))


class Decoder:
    def __init__(self,net,adapted):
        self.net,self.adapted,self.tok = net,adapted,net.tok

    def __call__(self,ids,cache=None,only_last=False):
        if cache is None:
            if ids.shape[0]!=1:
                raise ValueError("One request per cache")
            seq = ids[0].tolist()
            use = (seq[:2]==[BOS,USER] and seq[-1]==ASSISTANT
                   and requested(self.tok.decode(seq[2:-1])))
            state = None
        else:
            use,state = cache
        logits,state = (self.adapted if use else self.net)(ids,state,only_last=only_last)
        return logits,(use,state)


class Candidate(Arm):
    def __init__(self):
        self.fit,self.folder,self.weights,self.size = FIT,ROOT,WEIGHTS,"75"

    def verify(self):
        fit = read(FIT)
        if (fit["parent"]!=Pilot().verify() or digest(WEIGHTS)!=fit["weights"]
                or any(digest(p.ROOT/k)!=v for k,v in fit["files"].items())):
            raise ValueError("Changed adapter or baseline")
        return dict(parent=fit["parent"]["weights"],weights=fit["weights"],runtime=digest(p.ROOT/"model/nano42/runtime.py"))

    def load(self):
        from .network import attach
        self.verify()
        return Decoder(Pilot().load(),attach(Pilot().load()).restore(WEIGHTS))
