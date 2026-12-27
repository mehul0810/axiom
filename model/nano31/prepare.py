"""Freeze admission separately from the training-only access path."""
from collections import Counter
from pathlib import Path
import json

from evals import public, reading_cases as reading
from evals.nano12_controls import save
from model.nano.data import BASE, ROOT
from model.nano.tokenizer import ASSISTANT, Tokenizer
from model.nano11.sources import normal
from model.nano21.prepare import Filter
from model.nano26.prepare import files
from model.nano30 import prepare as prior
from model.nano_lab.encoding import encode_pairs
from . import coding, lessons

SEED = 3101
HERE = Path(__file__).parent
RUN = BASE / "experiment31"
PIN, PLAN = HERE / "data.json", HERE / "PLAN.md"


def sources():
    return files([PLAN, prior.PIN, Path(__file__), Path(prior.__file__), Path(coding.__file__),
                  Path(lessons.__file__), Path(reading.__file__), ROOT/"evals/nano31_blind.py",
                  ROOT/"model/nano20/verify_code.py", ROOT/"model/nano_lab/encoding.py",
                  ROOT/"model/nano/tokenizer.py", ROOT/"model/nano/vocab.json"])


def rows():
    new = lessons.training()+coding.training()
    practice = [("replay",q,a) for _,q,a in prior.training()]
    turns = new + practice
    if (Counter(k for k,_,_ in turns) != dict(evidence=1536,numbers=1536,code=768,replay=2048)
            or len({normal(q) for _,q,_ in turns}) != len(turns)):
        raise ValueError("Missing or repeated training material")
    return turns


def encoded(turns):
    sequences = list(encode_pairs(Tokenizer(), ((q,a) for _,q,a in turns)))
    examples = []
    for (kind,_,_), seq in zip(turns, sequences, strict=True):
        offset = list(seq).index(ASSISTANT)
        if len(seq)>512 or len(seq)-offset<3:
            raise ValueError("Incomplete turn")
        start = lessons.span(seq, offset) if kind=="evidence" else -1
        examples.append((seq, start, int(kind!="replay")))
    return examples


def evaluation():
    from evals import nano31_blind
    blind = [r for pair in nano31_blind.pairs() for r in reading.pair(pair)]
    structured, math = lessons.held()
    tasks = coding.held()+math
    if (Counter((r["skill"],r["change"]) for r in blind)
            != {(s,c):10 for s in reading.SKILLS for c in ("question","facts")}
            or Counter((r["skill"],r["position"]) for r in blind)
            != {(s,i):5 for s in reading.SKILLS for i in range(4)}
            or len(structured)!=48 or len({r["prompt"] for r in blind+structured})!=128
            or len({r["id"] for r in tasks})!=48 or len({r["prompt"] for r in tasks})!=48
            or Counter(r["suite"] for r in tasks)!=dict(code=24,one=12,two=12)):
        raise ValueError("Incomplete independent transfer packet")
    return blind, structured, tasks


def check_split(turns, packet):
    blind, structured, tasks = packet
    # Ignore the fixed response instruction when searching for repeated content.
    def content(q):
        return q.split("\n"+reading.INSTRUCTION)[0]
    old_words, old_tasks = prior.held()
    old = [r["prompt"] for r in old_words+old_tasks]
    old.extend(r["passage"] for r in old_words)
    old.extend(r["expected"] for r in old_tasks if r["suite"]=="code")
    blocked = Filter({normal(content(s)) for s in old})
    if (any(blocked.matches(content(q)) for _,q,_ in turns)
            or any(blocked.matches(content(r["prompt"])) for r in blind+structured+tasks)
            or any(blocked.matches(r["passage"]) for r in blind+structured)
            or any(blocked.matches(a) for k,_,a in turns if k=="code")):
        raise ValueError("Overlaps 3.0 controls")
    # Reuse all historic prompt, protected benchmark and held-out reference checks.
    checks = prior.screen(turns, blind+structured, tasks)
    return dict(previous=checks, protected30=public.digest(sorted(blocked.exact)))


def training():
    pin = json.loads(PIN.read_text())
    turns = rows()
    if pin["train"]!=public.digest(turns) or pin["sources"]!=sources():
        raise ValueError("Changed admission record or curriculum")
    return encoded(turns)


def held():
    pin = json.loads(PIN.read_text())
    packet = evaluation()
    if pin["held"]!=public.digest(packet) or pin["sources"]!=sources():
        raise ValueError("Changed held-out data")
    return packet


def freeze():
    stamp = sources()
    turns, dev, packet = rows(), prior.development(), evaluation()
    sealed = json.loads(prior.PIN.read_text())
    if (public.digest(dev)!=sealed["development"] or public.digest(prior.held())!=sealed["held"]):
        raise ValueError("Changed 3.0 controls")
    examples = encoded(turns)
    print("Admitting",len(examples),"complete turns",flush=True)
    checks = check_split(turns, packet)
    verified = coding.verify()
    if verified["checks"]!=7920 or verified["functions"]!=792 or stamp!=sources():
        raise ValueError("Incomplete reference validation")
    record = dict(sources=stamp,train=public.digest(turns),development=public.digest(dev),
                  held=public.digest(packet),groups=dict(Counter(k for k,_,_ in turns)),
                  screens=checks, checks=verified)
    if not PIN.exists():
        save(PIN,record)
    if json.loads(PIN.read_text())!=record:
        raise ValueError("Changed split")
    print(record["groups"],verified)


if __name__ == "__main__":
    freeze()
