"""Only original, verified labels. Never consult the scores or outputs of any model."""
from collections import Counter
from pathlib import Path
from random import Random
import ast
import re
import tempfile

from model.nano.tokenizer import ASSISTANT
from model.nano11 import lessons
from model.nano11.sources import digest,normal
from model.nano16.train import fingerprint
from model.nano17.prepare import Exclusions
from model.nano18 import call_data,prepare as earlier,program_data,programs
from model.nano_lab.encoding import encode_pairs
from . import sequential_data as seq

HERE = Path(__file__).parent
RUN = earlier.RUN.with_name("experiment19")
SEED = 1919


def screen():
    from evals import guard18_cases,unseen19
    protected = earlier.screen()
    raw = {r["prompt"] for source in (guard18_cases,unseen19) for r in source.cases()}
    new = {normal(q) for q in raw}
    # One old counterfactual changes only the expected capitalization.
    if len(raw)!=72 or len(new)!=71 or new.intersection(protected.exact):
        raise ValueError("Overlapping or short reserve")
    return Exclusions(protected.exact|new)


def calls(held,rng,dev,count):
    """Learn binding under both orders, with a complete, typed declaration."""
    names = ("time_window plot.resize tag_export crop_batch define_range" if dev else
             "canvas.fit box.resize schedule_slot record_trial map.move resize_panel set_window "
             "place_order blend batch.allocate update_count fill_grid reframe shift_view").split()
    fields = (("depth height","stop start","minutes hours","begin end","size offset") if dev else
              ("left right","width height","start end","low high","pages copies","rows columns",
               "x y","days hours","count limit","minimum maximum","first second","length width"))
    rows = []
    seen = set()
    for _ in range(count*4):
        func = rng.choice(names)
        keys = rng.choice(fields).split()
        rng.shuffle(keys)
        signature = func+"("+", ".join(k+": int" for k in keys)+")"
        a,b = rng.sample(range(1,151),2)
        i,j = rng.sample(keys,2)
        for x,y in ((a,b),(b,a)):
            if dev:
                q = f"Use the interface {signature} with {i} set to {x} and {j} set to {y}. Show only the call."
            else:
                q = rng.choice((
                    f"Use {signature}. Set {i} to {x} and {j} to {y}. Write just the keyword call.",
                    f"Set {i} to {x} and {j} to {y}. Give the Python call for {signature}.",
                    f"I need {x} for {i} and {y} for {j}. Invoke {signature} using named arguments.",
                    f"Call {signature} using {x} for {i} and {y} for {j}.",
                    f"Function {signature}. The {i} is {x} and the {j} is {y}. Return only a keyword call.",
                ))
            if normal(q) in seen or held.matches(q):
                continue
            given = {i:x,j:y}
            answer = func+"("+", ".join(f"{k}={given[k]}" for k in keys)+")"
            node = ast.parse(answer,mode="eval").body
            printed = {k:int(v) for k,v in re.findall(r"\b(\w+) (?:is |to |set to )(\d+)\b",q)}
            if not printed:
                printed = {k:int(v) for v,k in re.findall(r"(\d+) for (\w+)",q)}
            if (ast.unparse(node.func)!=func or [d.arg for d in node.keywords]!=keys or
                    {d.arg:ast.literal_eval(d.value) for d in node.keywords}!=printed):
                raise ValueError("Incorrect typed call")
            rows.append((q,answer))
            seen.add(normal(q))
            if len(rows)==count:
                return rows
    raise ValueError("Insufficient typed calls")


def primitives(held,rng):
    """Practice signatures with fresh bindings, doctests and known boundary cases."""
    for label,inputs,outputs,descriptions,_ in program_data.lessons():
        operation = getattr(programs.Forms,label)
        for args,expected in zip(inputs,outputs,strict=True):
            actual = operation(*args)
            if type(actual)!=type(expected) or actual!=expected:
                raise ValueError("Wrong Python behavior")
        for i in range(8):
            # Retain original parameters where a description refers to them explicitly.
            params = [p.arg for p in programs.forms()[label].args.args]
            name = rng.choice(("apply","compute","solve","convert","evaluate","transform","find"))+"_"+label
            description = descriptions[i%2]
            example = name+"("+", ".join(map(repr,inputs[i%len(inputs)]))+")"
            expected = repr(outputs[i%len(outputs)])
            header = f"def {name}({', '.join(params)}):"
            q = (f'Complete this Python function.\n{header}\n    """{description.capitalize()}.\n'
                 f'    >>> {example}\n    {expected}\n    """' if i<4 else
                 f"Write a Python function to {description}. Example: assert {example} == {expected}")
            if held.matches(q):
                continue
            answer = programs.render(label,name,params)
            tree = ast.parse(answer).body[0]
            if (tree.name!=name or [p.arg for p in tree.args.args]!=params or
                    ast.dump(tree.body[-1].value)!=ast.dump(programs.forms()[label].body)):
                raise ValueError("Changed implementation")
            yield q,answer


def replay(held,rng):
    yield from earlier.rehearsal(held)
    for factory in (lessons.arithmetic,lessons.instructions):
        for _ in range(400):
            q,a = factory(rng)
            if not held.matches(q):
                yield q,a
    with tempfile.TemporaryDirectory() as tmp:
        _,pairs,_ = call_data.train(held,Path(tmp))
        yield from rng.sample(pairs,512)


def collect(folder,tok):
    from . import code_data,trace_data
    held = screen()
    rng = Random(SEED)
    training,dev = [],[]
    stats = {}
    for name,module in (("compose",code_data),("reading",trace_data)):
        meta,rows,validation = module.train(held,folder)
        if len(rows)<2000 or len(validation)<128:
            raise ValueError("Short composition curriculum")
        stats[name] = meta
        training.extend((name,q,a) for q,a in rows)
        dev.extend((name,q,a) for q,a in validation)
    for name,factory,count in (("sequence",seq.arithmetic,2048),("links",seq.links,1536)):
        for is_dev,n,sink in ((False,count,training),(True,128,dev)):
            batch = seq.pairs(factory,held,rng.randrange(2**32),n,is_dev)
            sink.extend((name,q,a) for q,a in batch)
    for is_dev,n,sink in ((False,1536,training),(True,128,dev)):
        sink.extend(("call",q,a) for q,a in calls(held,rng,is_dev,n))
    seen = set()
    for kind,q,a in dev+training:
        if normal(q) in seen or held.matches(q) or not a.strip():
            raise ValueError(f"Duplicate, protected or empty row in {kind}")
        seen.add(normal(q))
    for name,extra in (("primitive",primitives(held,rng)),("replay",replay(held,rng))):
        for q,a in extra:
            if normal(q) in seen:
                continue
            if held.matches(q):
                raise ValueError("Reserved prompt in replay")
            training.append((name,q,a))
            seen.add(normal(q))
    # Shuffle before length bucketing, preserving distinct supervision on tied lengths.
    rng.shuffle(training)
    turns = list(encode_pairs(tok,((q,a) for _,q,a in training)))
    targets = [len(row)-row.tolist().index(ASSISTANT)-1 for row in turns]
    if max(map(len,turns))>384 or max(targets)>160 or min(targets)<2:
        raise ValueError("Unexpected training length")
    report = dict(protected=len(held.exact),sources=stats,groups=dict(Counter(r[0] for r in training)),
                  tokens=sum(map(len,turns)),targets=sum(targets),sha256=fingerprint(training),
                  dev_sha256=fingerprint(dev),dev=dict(Counter(r[0] for r in dev)),
                  files={p.name:digest(p) for p in folder.glob("*.json")})
    return turns,dev,report
