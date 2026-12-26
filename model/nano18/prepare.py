"""Verified training-only rows, segregated development, public prompts only for exclusion."""
from collections import Counter
import json
from pathlib import Path
from random import Random
import re

from model.nano.tokenizer import ASSISTANT
from model.nano11.sources import digest,normal
from model.nano13 import prepare as replay
from model.nano16.train import fingerprint
from model.nano17 import prepare as previous
from model.nano_lab.encoding import encode_pairs

HERE = Path(__file__).parent
RUN = previous.RUN.with_name("experiment18")
SEED = 1807


def screen():
    from evals import fresh17,holdout18,holdout18_code
    held,familiar = previous.screen()
    extra = [normal(c["prompt"]) for packet in (fresh17,holdout18,holdout18_code)
             for c in packet.cases()]
    if len(set(extra))!=len(extra) or held.exact.intersection(extra):
        raise ValueError("Overlapping reserved prompt")
    return previous.Exclusions(held.exact | set(extra) | familiar)


def instructions(held,rng,count,dev):
    """Fact extraction under quoting, ordering and list-size constraints."""
    names = ("Rue Lia Jan Jen Teo Wen Ivo Eve Gus Ana".split() if dev else
             "Maya Rio Ezra Lee Dina Ben Rita Joe Kira Amy Lila Oli Rob Min Beau Ali".split())
    colors = "black coral blue pink indigo white orange green brown silver violet red".split()
    seen = set()
    rows = []
    for i in range(12*count):
        n = rng.randint(3,6)
        people,values = rng.sample(names,n),rng.sample(colors,n)
        query = rng.sample(people,rng.randint(2,n))
        facts = " ".join(f"{p} chose {v}." for p,v in zip(people,values,strict=True))
        mode = i%4
        if mode==0:
            q = f"Which color did {query[0]} choose? "+("Enclose the color in double quotes." if dev
                                                        else "Reply with the color in double quotation marks.")
            a = json.dumps(values[people.index(query[0])])
        elif mode==1:
            q = f"Who chose {values[people.index(query[0])]}? "+("Respond only with their name." if dev else "Give only the name.")
            a = query[0]
        elif mode==2:
            q = (("In the order listed, give" if dev else "List")+f" the colors chosen by {', '.join(query)}, "
                 f"in that order. Use {len(query)} bullet points starting with a dash.")
            a = "\n".join("- "+values[people.index(p)] for p in query)
        else:
            q = ("List the names" if dev else "Give the names of everyone")+" in alphabetical order, separated by commas."
            a = ", ".join(sorted(people))
        text = f"{q}\n{facts}" if rng.random()<.5 else f"{facts}\n{q}"
        if text in seen or held.matches(text):
            continue
        # Re-derive the reference from the printed facts, including requested order.
        choices = dict(re.findall(r"([A-Z][a-z]+) chose ([a-z]+)\.",facts))
        if len(choices)!=n or len(set(choices.values()))!=n:
            raise ValueError("Invalid printed record")
        if mode==0:
            ok = json.loads(a)==choices[q.split()[3]]
        elif mode==1:
            ok = choices[a]==q.split("?")[0].split()[-1]
        elif mode==2:
            actors = q.split("chosen by ")[1].partition(", in that order")[0].split(", ")
            ok = a.splitlines()==["- "+choices[p] for p in actors] and len(actors)==len(query)
        else:
            ok = sorted(choices)==a.split(", ")
        if not ok:
            raise ValueError("Unverified instruction")
        seen.add(text)
        rows.append((text,a))
        if len(rows)==count:
            return rows
    raise ValueError("Short instruction batch")


def rehearsal(held):
    counts = Counter()
    kinds = {"record","note","function","short","json","tool"}
    rows = []
    for row in replay.load():
        kind,q,a = row[:3]
        if kind not in kinds or counts[kind]>=128 or held.matches(q):
            continue
        replay.checked(row)
        counts[kind]+=1
        rows.append((q,a))
        if len(rows)==128*len(kinds):
            return rows
    raise ValueError("Insufficient checked replay")


def collect(folder,tok):
    from . import program_data,call_data,lookup_data
    held = screen()
    rng = Random(SEED)
    report = dict(protected=len(held.exact),sources={},dev={},groups={})
    training,dev = [],[]
    for name,module in (("programs",program_data),("calls",call_data),("lookup",lookup_data)):
        stats,train,validation = module.train(held,folder)
        report["sources"][name] = stats
        training.extend((name,q,a) for q,a in train)
        dev.extend((name,q,a) for q,a in rng.sample(validation,min(48,len(validation))))
    training.extend(("instruction",q,a) for q,a in instructions(held,rng,1024,False))
    dev.extend(("instruction",q,a) for q,a in instructions(held,rng,48,True))
    training.extend(("replay",q,a) for q,a in rehearsal(held))
    seen = set()
    for kind,q,a in dev+training:
        if normal(q) in seen or held.matches(q) or not a.strip():
            raise ValueError(f"Duplicate or protected example in {kind}")
        seen.add(normal(q))
    turns = list(encode_pairs(tok,((q,a) for _,q,a in training)))
    targets = [len(row)-row.tolist().index(ASSISTANT)-1 for row in turns]
    if max(map(len,turns))>2048 or max(targets)>384:
        raise ValueError("Overlong example")
    report.update(groups=dict(Counter(r[0] for r in training)),sha256=fingerprint(training),
                  tokens=sum(len(t) for t in turns),targets=sum(targets),dev_sha256=fingerprint(dev),
                  dev=dict(Counter(r[0] for r in dev)),files={p.name:digest(p) for p in folder.glob("*.json")})
    return turns,dev,report
