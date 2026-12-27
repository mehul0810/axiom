"""Admit whole contrasts, verified program targets and prompt-only preservation examples."""
from collections import Counter
import json
from pathlib import Path
import re

from evals import public
from evals.nano12_controls import save
from model.nano.data import BASE, ROOT
from model.nano.tokenizer import ASSISTANT, Tokenizer
from model.nano11.sources import normal
from model.nano21.prepare import Filter
from model.nano26.prepare import files
from model.nano33 import prepare as prior
from model.nano_lab.encoding import encode_pairs
from . import coding, lessons

HERE = Path(__file__).parent
RUN = BASE/"experiment34"
PIN, PLAN = HERE/"data.json", HERE/"PLAN.md"
SEED = 3401
PRESERVE, READ, WRITE, MISSING = range(4)


def sources():
    return files([Path(__file__),PLAN,Path(lessons.__file__),Path(coding.__file__),
                  Path(coding.programs.__file__),Path(prior.__file__),prior.PIN,
                  ROOT/"model/nano33/lessons.py",ROOT/"model/nano33/narratives.py",
                  ROOT/"model/nano32/language.py",ROOT/"model/nano29/data.json",
                  ROOT/"model/nano20/verify_code.py",ROOT/"model/nano_lab/encoding.py",
                  ROOT/"model/nano/tokenizer.py",ROOT/"model/nano/vocab.json",ROOT/"evals/nano34_blind.py"])


def examples(part):
    groups = list(lessons.groups(part))
    if part=="train":
        groups.extend([[("code",q,a,None)] for q,a in coding.training()])
    return groups


def turns(groups):
    for group in groups:
        for kind,q,a,_ in group:
            yield kind,q,("." if a is None else a if kind in ("code","missing") else " "+a)


def align(groups,screen=False):
    tok = Tokenizer()
    seqs = iter(encode_pairs(tok,((q,a) for _,q,a in turns(groups))))
    result,excluded = [],[]
    for i,group in enumerate(groups):
        complete = []
        for kind,q,a,b in group:
            seq = next(seqs)
            ids = seq.tolist()
            pos = ids.index(ASSISTANT)
            if kind in ("prior","logic","format"):
                if a is not None or b is not None:
                    raise ValueError("Unexpected rehearsal label")
                if pos<256:
                    complete.append((seq[:pos+1],pos,-1,PRESERVE,-1))
            elif len(seq)<=256 and kind in ("code","missing"):
                if (kind=="missing" and a!="unknown") or not a or b is not None:
                    raise ValueError("Bad generation label")
                complete.append((seq,pos,-1,WRITE if kind=="code" else MISSING,-1))
            elif len(seq)<=256:
                if not a or not a.isalpha() or a==b:
                    raise ValueError("Invalid word")
                try:
                    source = prior.span(ids,pos,ids[pos+1:-1])
                    foil = prior.span(ids,pos,tok.encode(" "+b)) if b else -1
                except ValueError:
                    continue
                if len(re.findall(r"\b"+a+r"\b",q,re.I))!=1:
                    continue
                end = source+len(ids)-pos-2
                if source==foil or tok.decode(ids[pos+1:-1])!=" "+a or (
                        end<pos and tok.decode([ids[end]]).isalpha()):
                    continue
                complete.append((seq,pos,source,READ,foil))
        if len(complete)!=len(group):
            if not screen or any(row[0]=="code" for row in group):
                raise ValueError("Incomplete group")
            excluded.append(i)
        else:
            result.extend(complete)
    return result,excluded


def admit(part,groups):
    rows,bad = align(groups,True)
    dropped = set(bad)
    keep = [g for i,g in enumerate(groups) if i not in dropped]
    counts = Counter(k for k,_,_ in turns(keep))
    record = dict(digest=public.digest(keep),counts=dict(counts),groups=len(keep),excluded=bad,
                  targets=sum(len(s)-n-1 for s,n,*_ in rows))
    print(part,dict(counts),"dropped",len(bad),flush=True)
    return keep,record


def load(part="train"):
    if part not in ("train","dev","calibration"):
        raise ValueError("Unknown partition")
    pin = json.loads(PIN.read_text())
    if pin["sources"]!=sources():
        raise ValueError("Changed source")
    groups = examples(part)
    record = pin[part]
    drop = set(record["excluded"])
    keep = [g for i,g in enumerate(groups) if i not in drop]
    if (public.digest(keep)!=record["digest"] or len(keep)!=record["groups"]
            or len(groups)!=len(drop)+len(keep)):
        raise ValueError("Changed curriculum")
    return keep


def training():
    return align(load())[0]


def held():
    from evals import nano34_blind
    rows = nano34_blind.rows()
    pin = json.loads(PIN.read_text())
    if pin["held"]!=public.digest(rows) or pin["sources"]!=sources():
        raise ValueError("Evaluation or admission changed")
    return rows


def screens(parts,packet):
    from evals import nano32_confirm_code
    controls = prior.held()
    reserved = Filter({normal(r[k]) for r in controls for k in ("prompt","passage")})
    programs = Filter({normal(r["expected"]) for r in nano32_confirm_code.held()})
    devcode = [[("code",q,a,None)] for q,a in coding.development()]
    combined = parts["train"]+parts["calibration"]+parts["dev"]+devcode
    prompts = [normal(q) for _,q,_ in turns(combined)]
    if len(set(prompts))!=len(prompts):
        raise ValueError("Duplicate curriculum prompt")
    for k,q,a in turns(combined):
        if reserved.matches(q) or (k=="code" and programs.matches(a)):
            raise ValueError("Prior evaluation overlap in "+k)
    if any(reserved.matches(r[k]) for r in packet for k in ("prompt","passage")):
        raise ValueError("Evaluation reuse")
    # Require no shared full sentence-sized spans between new language splits.
    train = Filter({normal(q) for k,q,_ in turns(parts["train"]) if k!="code"})
    if any(train.matches(q) for k,q,a in turns(parts["calibration"]+parts["dev"])):
        raise ValueError("Language split overlap")
    targets = {a for k,q,a in turns(parts["train"]) if k=="code"}
    if any(a in targets for _,_,a in turns(devcode)):
        raise ValueError("Python development target already trained")
    history = prior.screens(parts["train"],parts["calibration"]+parts["dev"]+devcode,packet)
    return dict(previous=history,controls=public.digest(controls),coding=public.digest(devcode))


def freeze():
    from evals import nano34_blind
    stamp = sources()
    packet = nano34_blind.rows()
    if len(packet)!=160 or len({r["prompt"] for r in packet})!=160:
        raise ValueError("Missing matched assessment")
    parts,record = {},dict(sources=stamp,held=public.digest(packet))
    for part in ("dev","calibration","train"):
        parts[part],record[part] = admit(part,examples(part))
    counts = record["train"]["counts"]
    if (counts["code"]!=7840 or counts["quote"]<1500 or counts["join"]<3000
            or counts["missing"]<1400 or len(parts["calibration"])<200 or len(parts["dev"])<160):
        raise ValueError("Incomplete training or development budget")
    record["screens"] = screens(parts,packet)
    record["execution"] = coding.verify()
    if stamp!=sources():
        raise ValueError("Admission inputs changed")
    if not PIN.exists():
        save(PIN,record)
    if json.loads(PIN.read_text())!=record:
        raise ValueError("Different admission")
    print("Verified",record["train"]["targets"],"targets per epoch")


if __name__=="__main__":
    freeze()
