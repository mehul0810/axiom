"""Probe learned arithmetic and reader decisions separately on development data."""
from collections import Counter,defaultdict
import json
import numpy as np

from axiom_resources import Planner,model_session
from evals import nano15_worker as worker
from model.nano11.sources import digest
from model.nano14 import digits
from model.nano14.prepare import OPS as arithmetic_ops
from model.nano15 import batches,development,features,runtime


def arithmetic(table):
    values = np.asarray(table)
    if digest(batches.CACHE/"index.json")!=worker.checked()["spec"]["cache"]:
        raise ValueError("Wrong cache")
    seen = set()
    correct = total = 0
    for *_,cells in batches.stream(0):
        labels = cells[cells[:,:,3]==1]
        total += len(labels)
        seen.update(labels[:,0].tolist())
        correct += int(np.all(values[labels[:,0]]==labels[:,1:3],axis=1).sum())
    if {i for i,row in enumerate(table) if row[0]>=0}!=seen:
        raise ValueError("Inconsistent learned states")
    supplied = {}
    for op in digits.OPERATIONS:
        counts = supplied[op] = Counter()
        for x in range(100):
            for y in (range(100) if op in ("+","-") else range(1,21)):
                result = arithmetic_ops[op](x,y)
                if 0<=result<=999:
                    pred = digits.predict(table,[x,y],[op])
                    counts["defer" if pred is None else "correct" if pred==str(result) else "wrong"]+=1
    return dict(training_steps=total,matching=correct,states=len(seen),supplied=supplied)


def decisions(mx,net,table):
    from model.nano15 import head
    scores = defaultdict(Counter)
    for kind,q,key in development.cases():
        counts = scores[kind]
        counts["total"]+=1
        old = net.parent.span(q)
        if old is not None:
            counts["parent_action"]+=1
            counts["parent_correct"]+=int(old==key)
            continue
        data = features.encode(q)
        args = tuple(map(mx.array,features.inputs([data])))
        choices = []
        for j,reader in enumerate(net.head.readers):
            probs = [mx.softmax(t[0],axis=-1).tolist() for t in reader(*args)]
            plan = head.interpret(data,probs)
            choices.append(plan)
            if plan is not None:
                counts[f"reader{j}_proposed"]+=1
                counts[f"reader{j}_correct"]+=int(head.answer(data,plan,table)==key)
        a,b = choices
        if a!=b:
            counts["disagree"]+=1
        elif a is None:
            counts["both_defer"]+=1
        else:
            value = head.answer(data,a,table)
            if value is None:
                counts["unsupported"]+=1
            else:
                counts["right" if value==key else "wrong"]+=1
    return scores


def main():
    pin = worker.checked()
    with model_session("benchmark",planner=Planner("eco")):
        import mlx.core as mx
        net = runtime.load(runtime.EXPORT,runtime.verify())
        table = net.head.transitions()
        summary = decisions(mx,net,table)
    if sum(c["total"] for c in summary.values())!=200:
        raise ValueError("Incomplete development check")
    print(json.dumps(dict(weights=pin["weights"],decisions=summary,arithmetic=arithmetic(table))))


if __name__=="__main__":
    main()
