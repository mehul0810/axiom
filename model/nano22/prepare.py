"""Construct two whole-pair curricula at fixed target counts, without model labels."""
import ast
from collections import Counter
import json
from pathlib import Path
from random import Random
import tempfile

from model.nano.data import BASE, ROOT
from model.nano.tokenizer import Tokenizer
from model.nano11.sources import digest, normal
from model.nano16.prepare import shape
from model.nano20 import corpus, verify_code
from model.nano21 import prepare as previous, runtime, train as earlier
from model.nano_lab.encoding import encode_pairs
from . import instructions, programs

HERE = Path(__file__).parent
RUN = BASE/"experiment22"
DATA = RUN/"data"
ARMS = ("repeat","diverse")
BUDGET = dict(instruction=32768,program=73728,earlier=49152)
REVIEW = (
    "Write a polite message to Mira asking her to review the budget by Friday at noon. Keep it to one sentence.",
    "Write a Python function clean_tags(tags) that strips whitespace from each tag and converts each tag to lowercase. Return a list.",
    "I promised a client a demo tomorrow but the login screen still freezes sometimes. What should I tell them today?",
    "Politely ask my teammate to send the revised report by Friday.",
    "Write a Python function clean(s) that strips whitespace then reverses the string.",
    "Implement adjust(x) in Python. Double x, then add 1.",
)


def sources():
    paths = [Path(m.__file__) for m in (instructions,programs,verify_code,previous,earlier)]
    paths.extend([Path(__file__),runtime.PIN,HERE/"PLAN.md",ROOT/"evals/unseen22.py",ROOT/"evals/nano22_controls.py"])
    return {str(f.relative_to(ROOT)):digest(f) for f in paths}


def parent_data():
    records,meta = previous.read()
    pin = json.loads(runtime.PIN.read_text())
    if meta!=pin["lessons"] or digest(previous.DATA/"manifest.json")!=pin["arms"]["revised"]["data"]:
        raise ValueError("Changed 2.1 material")
    return records


def reserve(records):
    from evals.nano22_controls import packet
    fresh = {normal(r["prompt"]) for r in packet()}
    known = corpus.screen().exact | earlier.reserve().exact | {normal(q) for q in REVIEW}
    known.update(normal(q) for _,q,_ in records["dev"])
    if fresh & known or len(fresh)!=40:
        raise ValueError("New evaluation overlaps an earlier reserve")
    return previous.Filter(known | fresh)


def exact(units, target, tok, seed):
    """Subset sum over intact units. Stop at the first feasible shuffled prefix."""
    ordered = list(units)
    Random(seed).shuffle(ordered)
    reachable = 1
    mask = (1<<(target+1))-1
    trace = []
    for group in ordered:
        size = sum(len(tok.encode(row[2]))+1 for row in group)
        trace.append((reachable,size,group))
        reachable |= (reachable<<size)&mask
        if reachable>>target:
            break
    if not reachable>>target:
        raise ValueError("Insufficient intact material for this budget")
    remaining = target
    chosen = []
    for before,size,group in reversed(trace):
        if (before>>remaining)&1:
            continue
        remaining -= size
        chosen.extend(group)
    if remaining:
        raise ValueError("Incomplete target selection")
    return chosen


def structure(answer):
    tree = ast.parse(answer)
    for node in ast.walk(tree):
        if isinstance(node,ast.FunctionDef):
            node.name = "fn"
        elif isinstance(node,ast.arg):
            node.arg = "arg"
        elif isinstance(node,ast.Name):
            node.id = "name"
        elif isinstance(node,ast.Constant):
            node.value = type(node.value).__name__
    return ast.dump(tree)


def summarize(groups,tok):
    counts = {}
    for kind,rows in groups.items():
        answers = [a for family,q,a in rows]
        count = sum(len(tok.encode(a))+1 for a in answers)
        if count!=BUDGET[kind]:
            raise ValueError("Mismatched prediction budget")
        info = dict(turns=len(rows),targets=count,prompt_shapes=len({shape(q) for _,q,a in rows}),
                    families=dict(Counter(family for family,q,a in rows)),answers=len(set(answers)))
        if kind=="program":
            info["structures"] = len({structure(a) for a in answers})
            info["names"] = len({ast.parse(a).body[0].name for a in answers})
        counts[kind] = info
    return counts


def eligible(rows,kind,held,blocked):
    groups = previous.units(rows,1 if kind=="earlier" else 2)
    allowed = []
    for group in groups:
        if len(group)==2 and (group[0][0]!=group[1][0] or group[0][2]==group[1][2]):
            raise ValueError("Invalid contrast pair")
        if any(shape(q) in blocked or held.matches(q) or held.matches(a) for _,q,a in group):
            continue
        allowed.append(group)
    return allowed


def validate(groups,dev,tok):
    seen = {normal(row[1]) for rows in dev.values() for row in rows}
    if len(seen)!=sum(map(len,dev.values())):
        raise ValueError("Duplicate development turn")
    turns = [row for kind in BUDGET for row in groups[kind]]
    for _,q,a in turns:
        if normal(q) in seen:
            raise ValueError("Duplicate or withheld request")
        seen.add(normal(q))
    rows = list(encode_pairs(tok,((q,a) for _,q,a in turns)))
    if max(map(len,rows))>384:
        raise ValueError("Training example exceeds pilot window")
    return rows


def build():
    records = parent_data()
    held = reserve(records)
    tok = Tokenizer()
    old = {k:[r for _,rows in records["stages"] for r in rows if r[0]==k] for k in BUDGET}
    language,writing = instructions.build()
    code,coding = programs.build()
    dev = dict(instruction=writing,program=coding)
    fresh = dict(instruction=language,program=[r[:3] for r in code])
    development = [row for group in dev.values() for row in group]
    if any(held.matches(row[1]) for row in development):
        raise ValueError("Development overlaps an existing holdout")
    blocked = {shape(row[1]) for row in development}
    known = {shape(q) for group in old.values() for _,q,_ in group}
    if blocked & known:
        raise ValueError("Previously learned prompt in development")
    for group in dev.values():
        for row in encode_pairs(tok,((r[1],r[2]) for r in group)):
            if len(row)>384:
                raise ValueError("Oversize validation turn")
    def interfaces(rows):
        functions = [ast.parse(r[2]).body[0] for r in rows]
        return ({f.name for f in functions},
                {tuple(arg.arg for arg in f.args.args) for f in functions},
                {structure(r[2]) for r in rows})
    if any(a & b for a,b in zip(interfaces(code),interfaces(coding),strict=True)):
        raise ValueError("Development Python interfaces or structures seen in training")
    proof = verify_code.check([(a,t) for _,_,a,t in code+coding])
    replay = exact(eligible(old["earlier"],"earlier",held,blocked),BUDGET["earlier"],tok,2200)
    data = {}
    for arm in ARMS:
        groups = dict(earlier=replay)
        for i,kind in enumerate(("instruction","program")):
            new = arm=="diverse"
            units = eligible((fresh if new else old)[kind],kind,held,blocked|known if new else blocked)
            rows = exact(units,BUDGET[kind],tok,2201+i)
            if new and len({r[0] for r in rows})<10:
                raise ValueError("Insufficient coverage")
            groups[kind] = rows
        validate(groups,dev,tok)
        data[arm] = groups
    stats = {arm:summarize(data[arm],tok) for arm in ARMS}
    return dict(arms=data,dev=dev),dict(summary=stats,checks=proof,
        reserved=len(held.exact),development={k:len(v) for k,v in dev.items()})


def read():
    manifest = json.loads((DATA/"manifest.json").read_text())
    if manifest["source"]!=sources() or digest(DATA/"records.json")!=manifest["records"]:
        raise ValueError("Changed pilot source or data")
    data = json.loads((DATA/"records.json").read_text())
    if data["arms"]["repeat"]["earlier"]!=data["arms"]["diverse"]["earlier"]:
        raise ValueError("Unmatched earlier practice")
    return data,manifest


def main():
    RUN.mkdir(exist_ok=True)
    if DATA.exists():
        raise FileExistsError(DATA)
    source = sources()
    data,meta = build()
    if source!=sources():
        raise ValueError("Preparation inputs changed")
    with tempfile.TemporaryDirectory(dir=RUN) as tmp:
        path = Path(tmp)/"prepared"
        path.mkdir()
        file = path/"records.json"
        file.write_text(json.dumps(data,allow_nan=False))
        meta.update(source=source,records=digest(file))
        (path/"manifest.json").write_text(json.dumps(meta,indent=2,sort_keys=True))
        path.rename(DATA)
    print(json.dumps(read()[1]["summary"],indent=2))


if __name__=="__main__":
    main()
