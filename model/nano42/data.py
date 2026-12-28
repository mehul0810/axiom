"""Locally generated Python call requests with independently checked bindings."""
import ast
import inspect
import random
from model.nano38 import prepare as p


def correct(answer,name,values):
    try:
        call = ast.parse(answer.strip(),mode="eval").body
        if not isinstance(call,ast.Call) or ast.unparse(call.func)!=name or call.args:
            return False
        sig = inspect.Signature([inspect.Parameter(k,inspect.Parameter.KEYWORD_ONLY) for k in values])
        actual = sig.bind(**{k.arg:ast.literal_eval(k.value) for k in call.keywords}).arguments
        return (len(call.keywords)==len(values) and actual==values
                and all(type(v) is int for v in actual.values()))
    except (SyntaxError,ValueError,TypeError,RecursionError):
        return False


def examples(test=False):
    rng = random.Random(842 if test else 420)
    verbs = "audit trace compare pack count estimate list build arrange draw map find place".split()
    objects = "frames parts samples boxes tickets tiles books pages points circles".split()
    keys = "size number x y a b width height radius count limit offset rows columns depth length steps".split()
    if test:
        verbs,objects,keys = ["render","measure"],["widgets","panels"],"scale margin zoom angle".split()
    while True:
        name = rng.choice(verbs)+"_"+rng.choice(objects)
        if rng.random()<.2:
            name = ("canvas." if test else rng.choice(["tools.","app.","data."]))+name
        n = rng.choice([1,2,2,2,3,4])
        values = dict(zip(rng.sample(keys,n),rng.sample(range(1,rng.choice([11,51,501])),n)))
        pairs = list(values.items())
        if rng.random()<.25:
            rng.shuffle(pairs)
        facts = " and ".join(rng.choice([f"{k} of {v}",f"{k} = {v}",f"{k} set to {v}"]) for k,v in pairs)
        types = ": int" if rng.random()<.85 else ""
        sig = name+"("+", ".join(k+types for k in values)+")"
        request = rng.choice(["Return just the Python call with named arguments.",
                              "Write a keyword argument call in Python.",
                              "Invoke the function with keywords. Output the call alone.",
                              "Give only the Python invocation using keyword arguments."])
        q = rng.choice([f"Use {facts}.\nFunction: {sig}. {request}",
                        f"{request}\nSignature: {sig}\nInputs: {facts}.",
                        f"Can you use {name} with {facts}?\n{sig}. {request}"])
        if test:
            q = f"For this request choose {facts}.\nAPI: {sig}\nProvide a Python call with keywords only."
        answer = name+"("+", ".join(f"{k}={v}" for k,v in values.items())+")"
        if not correct(answer,name,values):
            raise ValueError("Invalid target")
        yield q,answer,name,values


def rows():
    screen = p.Filter(p.reserved(p.material.read(),p.natural.load()["articles"]))
    seen = set()
    for q,a,_,_ in examples():
        if q in seen or screen.matches(q) or screen.matches(a):
            continue
        seen.add(q)
        yield q," "+a
        if len(seen)==8192:
            return
