"""Recheck a known 2.0 development failure. These prompts informed design."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from axiom_resources import Planner, model_session
from evals.nano12_controls import save
from evals.nano21_worker import checked
from evals.public import digest as identity
from model.nano import __main__ as nano
from model.nano11.sources import digest
from model.nano20 import prepare, runtime as old
from model.nano21 import reserve, runtime

OUTPUT = Path(__file__).with_name("nano21_rephrase.json")
CAP = 160


def pairs(data):
    result = []
    for kind,q,answer in data:
        if kind!="program" or not q.startswith("Define "):
            continue
        changed = q.replace("Define ","I need a Python implementation of ",1)
        if not reserve.reviewed(q) or not reserve.reviewed(changed):
            raise ValueError("Not a reserved review prompt")
        result.append((q,changed,answer))
    if len(result)!=29 or len({q for left,right,_ in result for q in (left,right)})!=58:
        raise ValueError("Unexpected review packet")
    return result


def run(mx,planner,net,tok,examples):
    hits = []
    routes = Counter()
    outputs = []
    for left,right,expected in examples:
        pair = []
        for q in (left,right):
            if planner(CAP).check().max_tokens<CAP:
                raise RuntimeError("Insufficient budget")
            ids = nano.prompt_ids(tok,q,CAP)
            a = old.generate_counted(mx,net.previous,tok,ids,CAP)
            b = runtime.generate_counted(mx,net,tok,ids,CAP)
            if b[-1]=="fallback" and a[:3]!=b[:3]:
                raise ValueError("Changed fallback")
            routes[b[-1]] += 1
            raw = [nano.generate_counted(mx,model,tok,ids,CAP)
                   for model in (net.previous.language,net.language)]
            responses = [a,b,*raw]
            outputs.append(responses)
            pair.append([r[1] and r[0]==expected for r in responses])
        hits.append(pair)
    result = {}
    for i,key in enumerate(("2.0","2.1","2.0-lm","2.1-lm")):
        result[key] = dict(original=sum(p[i] for p,_ in hits),changed=sum(p[i] for _,p in hits),
                           both=sum(a[i] and b[i] for a,b in hits))
    for i,label in enumerate(("integrated","language")):
        a = 2*i
        result[label] = {name:dict(gains=sum(not p[j][a] and p[j][a+1] for p in hits),
                                   losses=sum(p[j][a] and not p[j][a+1] for p in hits))
                         for j,name in enumerate(("original","changed"))}
    return dict(scores=result,routes=dict(routes),output_digest=identity(outputs))


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    pin = checked()
    file = prepare.DATA/"dev.json"
    data = file.read_bytes()
    sha = sha256(data).hexdigest()
    if sha!=runtime.apple.verify_previous()["training"]["lessons"]["files"][file.name]:
        raise ValueError("Different 2.0 development set")
    examples = pairs(json.loads(data))
    planner = Planner("eco")
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        results = run(mx,planner,runtime.load(),nano.Tokenizer(),examples)
    if checked()!=pin or sha!=digest(file):
        raise ValueError("Model or development prompts changed")
    save(OUTPUT,dict(source=digest(Path(__file__)),candidate=digest(runtime.PIN),packet=identity(examples),
                     dev=sha,pairs=len(examples),max_tokens=CAP,**results))


if __name__=="__main__":
    main()
