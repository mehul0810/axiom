"""Admit paired reading examples before displaying any development scores."""
from collections import Counter
import json
from pathlib import Path
import re

from evals import nano29_transfer as prior,public
from evals.nano12_controls import save
from model.nano11.sources import digest,normal
from model.nano21.prepare import Filter
from model.nano29 import prepare,separate

HERE = Path(__file__).parent
PLAN = HERE.parent/"model/nano_lab/READING_PLAN.md"
PIN = HERE/"reading_samples.json"
RUN = prepare.RUN/"reading"
SIZES = {"dev":40,"blind":60}
SKILLS = ("literal","relation","temporal","inference")
INSTRUCTION = "Reply with just one word copied from the passage."


def prompt(text,question):
    return f"{text}\n\n{question}\n{INSTRUCTION}\nAnswer:".lstrip()


def pair(entry):
    skill,p,q,a,r,s,b,words = entry
    if (skill not in SKILLS or (p==r)==(q==s) or a==b or len(words)!=4
            or len(set(map(normal,words)))!=4 or not all(re.fullmatch("[a-zA-Z]+",w) for w in words)):
        raise ValueError("Invalid reading pair")
    if q==s:
        swap = {a:b,b:a}
        changed = re.sub(r"\b(?:"+a+"|"+b+r")\b",lambda m:swap[m[0]],p)
        if changed!=r:
            raise ValueError("Fact change must exchange exactly the two target mentions")
    rows = []
    for text,question,answer in ((p,q,a),(r,s,b)):
        if (answer not in words or not question.endswith("?") or not text.strip()
                or not 20<=len(text.split())<=80 or "\n" in text+question):
            raise ValueError("Invalid question or answer")
        for w in words:
            pattern = r"\b"+w+r"\b"
            if (len(re.findall(pattern,text,re.I))!=1 or not re.search(pattern,text)
                    or re.search(pattern,question,re.I)):
                raise ValueError("Missing, repeated or exposed option")
        choices = sorted(words)
        rows.append(dict(skill=skill,change="question" if p==r else "facts",passage=text,
                         expected=answer,prompt=prompt(text,question),control=prompt("",question),
                         choices=choices,position=sorted(words,key=lambda w:re.search(
                             r"\b"+w+r"\b",text).start()).index(answer)))
    return rows


def material():
    from evals import reading_dev,reading_blind
    groups = {}
    for name,module in (("dev",reading_dev),("blind",reading_blind)):
        items = []
        for i,entry in enumerate(module.pairs()):
            try:
                items += pair(entry)
            except ValueError as exc:
                raise ValueError(f"{name} pair {i+1}: {exc}") from exc
        n = SIZES[name]
        if (Counter(r["skill"] for r in items)!={s:n//2 for s in SKILLS}
                or Counter(r["change"] for r in items)!={"question":n,"facts":n}
                or Counter(r["position"] for r in items)!={k:n//2 for k in range(4)}
                or len({normal(r["passage"]) for r in items})!=n*3//2):
            raise ValueError("Unbalanced or repeated reading scenes in "+name)
        groups[name] = items
    if len({normal(r["prompt"]) for group in groups.values() for r in group})!=sum(SIZES.values())*2:
        raise ValueError("Repeated reading prompt")
    return groups


def screen(groups):
    data = prepare.read()
    held = {normal(c["prompt"]) for c in prior.repeat.original.packets()[1]+prior.cases()}
    for k in ("prose","text_dev","text_test"):
        held.update(map(normal,data[k]))
    for k in ("guard","dev","code_dev","train_language","arithmetic","drills","train_code","replay"):
        held.update(normal(t) for _,q,a in data[k] for t in (q,a))
    for group in ("dev","blind"):
        blocked = Filter(held)
        for i,row in enumerate(groups[group]):
            if any(blocked.matches(row[k]) for k in ("prompt","passage")):
                raise ValueError(f"Overlap in {group} item {i+1}")
        held.update(normal(row["passage"]) for row in groups[group])
    rows = [r for group in groups.values() for r in group]
    earlier = prior.controls.extra.screen(rows,prepare.prior.read())
    return dict(previous=earlier,protected=public.digest(sorted(held)),count=len(held))


def identity(groups):
    paths = [Path(__file__),HERE/"reading_dev.py",HERE/"reading_blind.py",PLAN,prior.PIN,
             prepare.PIN,separate.PIN,separate.runtime.PIN]
    return dict(files=prepare.prior.prior.old.files(paths),tasks=public.digest(groups))


def read(freeze=False):
    groups = material()
    stamp = identity(groups)
    if freeze:
        if PIN.exists():
            raise FileExistsError(PIN)
        checked = screen(groups)
        if stamp!=identity(material()):
            raise ValueError("Changed split during overlap check")
        save(PIN,dict(identity=stamp,screen=checked))
    if json.loads(PIN.read_text())["identity"]!=stamp:
        raise ValueError("Changed reading packet")
    return groups


if __name__=="__main__":
    print({k:len(v) for k,v in read(True).items()})
