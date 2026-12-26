"""Language-only familiar answer diagnostic, including every expected EOS token."""
import json
from pathlib import Path

from axiom_resources import Planner,model_session
from evals import nano20_worker as worker
from evals.nano12_controls import save
from model.nano.tokenizer import Tokenizer
from model.nano15 import protection
from model.nano16 import language
from model.nano20 import corpus,prepare,runtime,train

REPORT = Path(__file__).with_name("nano20_language.json")


def measure(mx,net,rows,planner):
    correct = set()
    for i in range(0,len(rows),16):
        if i%128==0:
            planner.before_load()
        block = rows[i:i+16]
        matches = protection.agrees(mx,net,block)
        correct.update(row[0] for row,ok in zip(block,matches,strict=True) if ok)
    return correct


def main():
    pin = worker.checked()
    tok = Tokenizer()
    data = language.familiar(tok)
    _,dev,_ = prepare.load()
    _,prose,_ = corpus.load()
    planner = Planner("eco")
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        import mlx.nn as nn
        model = runtime.load()
        baseline = train.validate(mx,nn,model.previous.language,dev,prose,tok)
        current = train.validate(mx,nn,model.language,dev,prose,tok)
        fit = pin["training"]["fit"]
        selected = fit["epochs"][fit["selected"]-1]
        if (abs(baseline["prose"]["loss"]-pin["training"]["prose"]["fit"]["before"]["loss"])>1e-5
                or abs(current["loss"]-selected["dev"]["loss"])>1e-5):
            raise ValueError("Cannot reproduce language validation")
        a = measure(mx,model.previous.language,data,planner)
        b = measure(mx,model.language,data,planner)
    if worker.checked()!=pin:
        raise ValueError("Model changed")
    counts = {}
    for kind in sorted({r[1] for r in data}):
        indices = {r[0] for r in data if r[1]==kind}
        counts[kind] = dict(total=len(indices),**language.delta(indices&a,indices&b))
    report = dict(weights=pin["package"]["weights"],counts=counts,total=len(data),**language.delta(a,b),
                  development=dict(previous=baseline,current=current))
    if not REPORT.exists():
        save(REPORT,report)
    if json.loads(REPORT.read_text())!=report:
        raise ValueError("Familiar diagnostic changed")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
