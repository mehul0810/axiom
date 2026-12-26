"""Rebuild a private, screened curriculum. The optimizer only reads the approved split."""
from collections import Counter
import json
from pathlib import Path
from random import Random

from evals import nano29_controls as controls, public, public_worker
from evals.nano12_controls import save
from model.nano.data import BASE, ROOT
from model.nano.tokenizer import Tokenizer
from model.nano11.sources import digest, normal
from model.nano21.prepare import Filter
from model.nano28 import prepare as prior
from model.nano_lab import budget, corpus
from . import books, programs

HERE,RUN = books.HERE,books.RUN
PIN = HERE/"data.json"
FILE = RUN/"curriculum.json"
OPS = ("+","-","*","//")


def identity():
    paths = [Path(m.__file__) for m in (books,programs,corpus,prior,budget,controls)]
    return prior.prior.old.files(paths+[Path(__file__),books.PIN,prior.PIN,controls.PIN,
                                        ROOT/"test_nano29_programs.py",controls.refs.PLAN])


def labels(e,kind):
    """Source indices of the first actual binary operation, including nested programs."""
    if kind=="extract":
        return [e["index"],-1,-1]
    expr = e["expression"]
    i = next(j for j,x in enumerate(expr) if type(x) is str)
    left,right = expr[i-2:i]
    if i<2 or not all(type(v) is int and 0<=v<len(e["facts"])<=4 for v in (left,right)):
        raise ValueError("Invalid first operation")
    return [left,right,OPS.index(expr[i])]


def code_split(rows):
    families = sorted({r["family"] for r in rows})
    if len(families)!=48:
        raise ValueError("Unreviewed algorithms")
    Random(2902).shuffle(families)
    repairs = {r["family"] for r in rows if r["kind"]=="repair"}
    held = set([k for k in families if k in repairs][:2]+[k for k in families if k not in repairs][:6])
    return [[(r["kind"],r["prompt"],r["answer"]) for r in rows
             if (r["family"] in held)==dev] for dev in (True,False)]


def build():
    _,samples = controls.verify()
    pool,_,test,numbers = prior.read()
    previous,selected = prior.prior.read()
    diverse = prior.prior.old.read()["diverse"]
    held = prior.prior.controls.reserve()
    held.update(normal(c["prompt"]) for c in prior.controls.past()+controls.extra.transfer()+samples)
    for name in prior.controls.SAMPLES:
        held.update(normal(c["prompt"]) for c in prior.controls.cases(name))
    held.update(normal(q) for _,q,_ in prior.diagnostics.examples())
    held.update(map(normal,test))
    held.update(normal(q) for group in ("dev","guard") for _,q,_ in pool[group])
    blocked = Filter(held)
    dev,code = code_split(programs.examples())
    dev = [r for r in dev if not any(blocked.matches(s) for s in r[1:])]
    held.update(normal(q) for _,q,_ in dev)
    sources = {k:books.load(k) for k in books.TITLES}
    split = {k:"test" if k in books.TEST else "dev" if k in books.DEV else "train" for k in sources}
    tok = Tokenizer()
    indices = corpus.documents(sources,split,tok,Filter(held))
    data = dict(guard=pool["guard"],dev=pool["dev"],code_dev=dev)
    for key,part in (("prose","train"),("text_dev","dev"),("text_test","test")):
        data[key] = [sources[t][i] for t in sorted(indices) if split[t]==part for i in indices[t]]
        Random(2903).shuffle(data[key])
        if part!="train":
            held.update(map(normal,data[key]))
    blocked = Filter(held)
    seen = set()

    def accept(rows):
        keys = {normal(q) for _,q,_ in rows}
        if (len(keys)!=len(rows) or not seen.isdisjoint(keys)
                or any(blocked.matches(text) for row in rows for text in row[1:])):
            return False
        seen.update(keys)
        return True

    data["train_code"] = [row for row in code if accept([row])]
    language = diverse+[r for r in pool["train"] if r[0]=="language"]
    for i,e in enumerate(selected["language"]):
        language.extend(prior.prior.render(e,i,"language"))
    data["train_language"] = [r for i in range(0,len(language),2)
                              if accept(language[i:i+2]) for r in language[i:i+2]]
    data["replay"] = [r for r in previous["replay"] if accept([r])]
    math,aux = [],[]
    for i,e in enumerate(numbers):
        pair = list(prior.numeric(e,i))
        if accept(pair):
            math.extend(pair)
            aux.extend(labels(e,k) for k,_,_ in pair)
    data["arithmetic"],data["aux"] = math,aux
    data["drills"] = [r for r in pool["train"] if r[0]=="fact" and accept([r])]
    audit = dict(books={k:len(v) for k,v in indices.items()},indices=public.digest(indices),
                 algorithms=programs.verify(),counts={k:len(v) for k,v in data.items()},
                 code=Counter(r[0] for r in data["train_code"]))
    for key in ("prose","text_dev","text_test"):
        audit[key] = sum(len(r)-1 for r in prior.encode_prose(data[key],tok))
    turns = [r for k in ("train_code","train_language","replay","arithmetic","drills") for r in data[k]]
    audit["supervised"] = budget.profile(turns,batch=32,epochs=1,seed=2904)["targets"]
    print(audit["counts"],audit["code"],audit["prose"],audit["supervised"],flush=True)
    if (len(math)<8000 or len(data["train_language"])<4000 or len(data["train_code"])<1000
            or len(dev)<200 or len(data["replay"])<2700 or audit["prose"]<200000
            or set(audit["code"])!={"implement","repair","trace"}):
        raise ValueError("Insufficient screened curriculum")
    return data,audit


def read():
    record = json.loads(PIN.read_text())
    if record["identity"]!=identity():
        raise ValueError("Changed data sources")
    return json.loads(public_worker.verified(FILE,record["sha"]))


if __name__=="__main__":
    stamp = identity()
    data,audit = build()
    if stamp!=identity():
        raise ValueError("Changed during screening")
    if not FILE.exists():
        save(FILE,data)
    if public.digest(json.loads(FILE.read_text()))!=public.digest(data):
        raise ValueError("Changed curriculum")
    record = dict(identity=stamp,sha=digest(FILE),audit=audit)
    if not PIN.exists():
        save(PIN,record)
    if json.loads(PIN.read_text())!=record:
        raise ValueError("Different training record")
    read()
