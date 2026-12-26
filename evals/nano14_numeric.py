"""Post-training diagnostics. Keep these separate from the frozen test packets."""
from collections import Counter
import json

import numpy as np

from axiom_resources import model_session
from evals import nano14_worker as worker
from model.nano11.sources import digest,normal
from model.nano14 import batches,digits,features,prepare,runtime


def couriers():
    for x,y in [(29,6),(31,4),(46,7),(38,5)]:
        yield ("+",),f"A courier collected {x} letters before lunch and {y} more afterward. How many letters did the courier collect?",x+y
        yield ("-",),f"A courier collected {x} letters and delivered {y} of them. How many still need delivery?",x-y
        yield ("*",),f"A courier carries {x} bundles with {y} letters in each bundle. Count the letters.",x*y
        prefix = f"A courier ties {x} letters into bundles of {y} letters. "
        yield ("//",),prefix+"How many full bundles can be made?",x//y
        yield ("%",),prefix+"How many letters remain loose?",x%y
        yield ("+","-"),f"A courier collected {x} letters, picked up {y} more and delivered 8. How many still need delivery?",x+y-8


def operations(net,mx):
    from model.nano14 import head
    results = {}
    n = len(digits.OPERATIONS)
    for target,q,expected in couriers():
        data = features.encode(net._tok,q)
        outputs = net.head(net.language,*map(mx.array,features.inputs([data])))
        logits = outputs[-1][0]
        first,second = logits[:n].argmax().item(),logits[n:].argmax().item()
        codes = tuple(digits.OPERATIONS[i] for i in (first,second) if i!=n)
        counts = results.setdefault(" ".join(target),Counter())
        counts["prompts"] += 1
        counts["first"] += int(codes[0]==target[0])
        counts["operators"] += int(codes==target)
        counts["numeric_mode"] += int(head.choice(outputs[0][0],.96)==features.NUMBER)
        counts["parent"] += int(net.parent.span(q) is not None)
        answer = net.span(q)
        counts["acted"] += int(answer is not None)
        counts["correct"] += int(answer==str(expected))
    return results


def transitions(table):
    matrix = np.asarray(table)
    seen = set()
    total = 0
    for row in batches.stream(0):
        cells = row[-1]
        targets = cells[cells[:,:,3]==1]
        if not np.array_equal(matrix[targets[:,0]],targets[:,1:3]):
            raise ValueError("Learned transitions differ from training labels")
        seen.update(targets[:,0].tolist())
        total += len(targets)
    if {i for i,v in enumerate(table) if v[0]>=0}!=seen:
        raise ValueError("Unexpected supported states")
    return dict(labels=total,states=len(seen))


def supplied_inputs(table):
    results = {}
    for op in digits.OPERATIONS:
        counts = results[op] = Counter()
        for x in range(100):
            for y in (range(100) if op in ("+","-") else range(1,21)):
                value = prepare.OPS[op](x,y)
                if 0<=value<=999:
                    pred = digits.predict(table,[x,y],[op])
                    counts["defer" if pred is None else "correct" if pred==str(value) else "wrong"] += 1
    return results


def main():
    pin = worker.checked()
    screen = prepare.Screen([normal(q) for _,q,_ in couriers()])
    if len(screen.exact)!=24 or any(screen.matches(normal(r[2])) for r in prepare.load()):
        raise ValueError("Overlapping courier diagnostic")
    if digest(batches.CACHE/"index.json")!=pin["spec"]["cache"]:
        raise ValueError("Unexpected training cache")
    with model_session("benchmark",mode="eco"):
        import mlx.core as mx
        net = runtime.load(runtime.EXPORT,runtime.verify())
        table = net.head.transitions()
        probes = operations(net,mx)
    print(json.dumps(dict(weights=pin["weights"],training=transitions(table),
                          supplied=supplied_inputs(table),couriers=probes)))


if __name__=="__main__":
    main()
