"""Language-only familiar answer diagnostic, including every expected EOS token."""
import json
from pathlib import Path

from axiom_resources import Planner,model_session
from evals import nano19_worker as worker
from evals.nano12_controls import save
from model.nano.tokenizer import Tokenizer
from model.nano15 import protection
from model.nano16 import language
from model.nano18 import runtime as previous
from model.nano19 import runtime

REPORT = Path(__file__).with_name("nano19_language.json")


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
    data = language.familiar(Tokenizer())
    planner = Planner("eco")
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        model = runtime.load()
        a = measure(mx,model.previous.language,data,planner)
        b = measure(mx,model.language,data,planner)
    if worker.checked()!=pin or previous.verify()["package"]!=runtime.guard.verify()["package"]:
        raise ValueError("Model changed")
    counts = {}
    for kind in sorted({r[1] for r in data}):
        indices = {r[0] for r in data if r[1]==kind}
        counts[kind] = dict(total=len(indices),**language.delta(indices&a,indices&b))
    report = dict(weights=pin["package"]["weights"],counts=counts,total=len(data),**language.delta(a,b))
    if not REPORT.exists():
        save(REPORT,report)
    if json.loads(REPORT.read_text())!=report:
        raise ValueError("Familiar diagnostic changed")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
