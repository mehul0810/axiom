"""Verified, shuffled contrasts for learning declaration relevance."""
import ast
import json
from random import Random

import numpy as np

from model.nano16.train import fingerprint
from . import lookup

# Operation, description fragments, expected endpoints on the same test vector.
OPS = {
    "strip":("trim surrounding whitespace", "abcd"),
    "upper":("convert text to uppercase", " ABCD "),
    "lower":("convert text to lowercase", " abcd "),
    "capitalize":("capitalize the first character", " abcd "),
    "title":("convert the text to title case", " Abcd "),
}
SECOND = {"strip":"aBCd test","upper":"ABCD TEST","lower":"abcd test",
          "capitalize":"Abcd test","title":"Abcd Test"}
FIELDS = ("vendor","region","manager","player","airport","harbor","model","product",
          "client","parent","source","office","project","access","topic","branch","origin",
          "author","channel","ledger","survey","city","market","carrier","station","sponsor")


def check(code,expected,field,op):
    funcs = ast.parse(code).body
    valid = []
    for node in funcs:
        if not isinstance(node,ast.FunctionDef) or not isinstance(node.body[-1],ast.Return):
            raise ValueError("Invalid declaration")
        result = node.body[-1].value
        if not isinstance(result,ast.Call) or result.args or result.keywords:
            raise ValueError("Invalid transformation")
        method = result.func.attr
        key = result.func.value.slice.value
        if (method not in OPS or key not in FIELDS or
                ast.unparse(result.func.value)!=f"row['{key}']" or
                getattr(str,method)(" abcd ")!=OPS[method][1] or
                getattr(str,method)("aBCd test")!=SECOND[method]):
            raise ValueError("Untested operation")
        if key==field and method==op:
            valid.append(node.name)
    if valid!=[expected]:
        raise ValueError("Ambiguous query")


def samples(rng,held,seen,count,dev):
    rows = []
    for _ in range(count*10):
        key,other,third = rng.sample(FIELDS,3)
        op,second,last = rng.sample(list(OPS),3)
        tasks = [(key,op),(key,second),(other,op),(third,last)]
        names = []
        snippets = []
        for i,(field,action) in enumerate(tasks):
            prefix = rng.choice(("format","read","get","extract","convert","parse"))
            suffix = rng.choice((field,"entry","label"))
            name = f"{prefix}_{suffix}_{action}" if rng.random()<.6 else f"helper_{rng.randrange(9000)}"
            names.append(name)
            comment = f'    """{OPS[action][0].capitalize()} for the {field}."""\n' if rng.random()<.65 else ""
            snippets.append(f"def {name}(row):\n{comment}    return row['{field}'].{action}()")
        if len(set(names))!=4:
            continue
        rng.shuffle(snippets)
        code = "\n\n".join(snippets)
        request = (f"Which method processes the {key} field to {OPS[op][0]}? Give its identifier." if dev else
                   rng.choice((f"Name the Python function that will {OPS[op][0]} for the {key} field.",
                               f"Return the function name only. On {key}, {OPS[op][0]}.",
                               f"Find the function that applies {op} to {key}. Give its name.")))
        prompt = request+"\n\n"+code
        if prompt in seen or held.matches(prompt):
            continue
        check(code,names[0],key,op)
        seen.add(prompt)
        rows.append((prompt,names[0]))
        if len(rows)==count:
            return rows
    raise ValueError("Not enough independent declarations")


def train(held,folder):
    rng = Random(1823)
    seen = set()
    dev = samples(rng,held,seen,96,True)
    rows = samples(rng,held,seen,1024,False)
    x,y = [],[]
    for q,a in rows:
        names,features = lookup.candidates(q)
        y.append(names.index(a))
        x.append(features)
    x = np.array(x)
    scale = np.maximum(x.std(axis=(0,1)),.05)
    x = x/scale
    w = np.zeros(x.shape[-1])
    labels = np.eye(4)[y]
    for _ in range(160):
        logits = x@w
        p = np.exp(logits-logits.max(axis=1,keepdims=True))
        grad = np.einsum("ijk,ij->k",x,p/p.sum(axis=1,keepdims=True)-labels)/len(rows)
        w = np.maximum(0,w-.12*(grad+.005*w))
    weights = (w/scale).round(8).tolist()
    (folder/"lookup.json").write_text(json.dumps(weights))
    correct = sum(lookup.predict(weights,q)==a for q,a in dev)
    return dict(rows=len(rows),sha256=fingerprint(rows),dev=len(dev),correct=correct),rows,dev
