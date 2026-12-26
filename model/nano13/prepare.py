"""Freeze three equally sized sets of span, typed and generation examples."""
from collections import Counter
from itertools import islice
import json
from pathlib import Path
import sys
import tempfile

from model.nano.data import BASE, ROOT
from model.nano.tokenizer import Tokenizer
from model.nano11.prepare import Screen, exclusions
from model.nano11.sources import digest,normal
from model.nano12 import contrast, prepare as earlier, spans, varied
from model.nano_lab.encoding import encode_pairs
from . import bindings, columns, functions, requests, short, structured, values

HERE = Path(__file__).parent
RUN = BASE/"experiment13"
DATA = RUN/"data"
SEED = 1301
COPY = {"record":12288, "note":12288, "code":6144, "short":7680, "function":7680}
TYPED = {"json":11520, "tool":11520, "request":7680, "call":7680, "columns":7680}
DEFER = {"math":3456,"logic":3456,"execution":3456,"implementation":3456,"format":3456,
         "schema":1152,"trace":9216,"ordering":9216,"quantity":9216}
QUOTAS = {**COPY,**TYPED,**DEFER}


def sources():
    files = [HERE/f for f in ("bindings.py","columns.py","functions.py","requests.py","short.py","structured.py",
                              "values.py","prepare.py","development.json")]
    files += [earlier.HERE/f for f in ("curriculum.json","spans.py","contrast.py","varied.py",
                                     "lessons.py","prepare.py","development.json")]
    files += [ROOT/"model/nano_lab/encoding.py",ROOT/"model/nano11/prepare.py"]
    return {str(f.relative_to(ROOT)):digest(f) for f in files}


def reserve():
    sys.path.insert(0,str(ROOT/"src"))
    from evals import blind12, blind13, grounding_cases
    from model.nano_lab.grounding import records
    prompts = exclusions()
    for packet in (grounding_cases,blind12,blind13):
        prompts.extend(normal(c["prompt"]) for c in packet.cases())
    prompts.extend(normal(q) for _,q,_ in islice(records(1902),32768,32832))
    dev = [normal(c["prompt"]) for p in (HERE,earlier.HERE)
           for c in json.loads((p/"development.json").read_text())]
    if len(prompts)!=1110 or len(dev)!=144 or len(set(prompts+dev))!=1254:
        raise ValueError("Missing or overlapping reserved prompts")
    return prompts+dev


def checked(row):
    kind,q,a,*extra = row
    pieces = list(spans.WORD.finditer(q))
    if not 1<=len(pieces)<=spans.LIMIT or not a.strip():
        raise ValueError("Unsupported training example")
    if kind in COPY:
        left,right = spans.target(q,a,pieces)
        if right-left>=values.WIDTH:
            raise ValueError("Overlong source span")
    elif kind in TYPED:
        if len(extra)!=1 or len(extra[0])!=len(pieces) or values.decode(q,pieces,extra[0])!=a:
            raise ValueError("Inconsistent structured target")
    elif kind not in DEFER:
        raise ValueError("Unknown training category")


def needs_generation(row):
    # Preserve keyword calls and arrays. Flat JSON instructions teach TYPED elsewhere.
    if row[0]!="schema":
        return True
    try:
        value = json.loads(row[2])
    except ValueError:
        return True
    return not isinstance(value,dict) or any(isinstance(x,list) for x in value.values())


def assemble(screen,heldout=()):
    seen,rows,counts,rejected = set(heldout),[],Counter(),Counter()

    def add(group):
        keys = {normal(q) for _,q,*_ in group}
        if len(keys)!=len(group) or keys & seen:
            rejected["duplicate"]+=1
            return
        if any(screen.matches(normal(text)) for _,q,a,*_ in group for text in (q,a)):
            rejected["overlap"]+=1
            return
        for row in group:
            checked(row)
        seen.update(keys)
        counts.update(r[0] for r in group)
        rows.extend(group)

    for pool,kinds in ((bindings.records(SEED),("record","note")),
                       (varied.records(SEED),("code",)),
                       (short.records(SEED),("short",)),
                       (functions.records(SEED),("function",)),
                       (requests.records(SEED),("request","call")),
                       (columns.records(SEED),("columns",)),
                       (structured.records(SEED),("tool","json"))):
        for a,b in islice(pool,60_000):
            if a[0] not in kinds:
                continue
            if a[0]!=b[0] or a[2]==b[2]:
                raise ValueError("Broken counterfactual")
            if counts[a[0]]<QUOTAS[a[0]]:
                add((a,b))
            if all(counts[k]==QUOTAS[k] for k in kinds):
                break
    # Rehearse verified earlier skills, including small code traces that
    # resemble source lookups. No answer text is used in the generation loss.
    for pool in (earlier.load(),islice(contrast.records(SEED),60_000)):
        for row in pool:
            k = row[0]
            if k in DEFER and counts[k]<DEFER[k] and needs_generation(row):
                add([row])
            if all(counts[k]==DEFER[k] for k in DEFER):
                break
    if counts!=QUOTAS:
        raise ValueError(f"Incomplete curriculum: {counts}")
    return rows,dict(rejected)


def build():
    if DATA.exists():
        raise FileExistsError(DATA)
    reserved = reserve()
    from model.nano11 import train as old
    tok = Tokenizer()
    arrays = old.checked_data(json.loads((old.HERE/"experiment.json").read_text()))
    dev = [normal(q) for _,q in earlier.earlier_dev(tok,arrays)]
    if len(dev)!=768:
        raise ValueError("Incomplete rehearsal development split")
    rows,rejected = assemble(Screen(reserved),dev)
    sizes = [len(x)-1 for x in encode_pairs(tok,((q,a) for _,q,a,*_ in rows))]
    if len(sizes)!=len(rows) or max(sizes)>2048:
        raise ValueError("Round-trip or context mismatch")
    RUN.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=RUN) as tmp:
        folder = Path(tmp)
        path = folder/"rows.jsonl"
        with path.open("w") as f:
            for row in rows:
                f.write(values.compact(row)+"\n")
        spec = dict(sources=sources(),seed=SEED,counts=QUOTAS,sha256=digest(path),
                    reserved=len(reserved),rehearsal_dev=len(dev),rejected_groups=rejected,turn_tokens=sum(sizes),
                    examples=len(rows))
        (folder/"manifest.json").write_text(json.dumps(spec,indent=2,sort_keys=True)+"\n")
        folder.rename(DATA)
        print(spec["sha256"],len(rows),sum(sizes),rejected)


def load():
    spec = json.loads((HERE/"curriculum.json").read_text())
    if (spec!=json.loads((DATA/"manifest.json").read_text()) or spec["sources"]!=sources()
            or spec["counts"]!=QUOTAS or digest(DATA/"rows.jsonl")!=spec["sha256"]):
        raise ValueError("Unexpected curriculum")
    with (DATA/"rows.jsonl").open() as f:
        for line in f:
            yield json.loads(line)


if __name__=="__main__":
    build()
