"""Separate training-only access from evaluation admission and reference execution."""
from collections import Counter
import json
from pathlib import Path
from random import Random
import re

from evals import public, reading_cases as reading
from evals.nano12_controls import save
from model.nano.data import BASE, ROOT
from model.nano.tokenizer import Tokenizer, ASSISTANT
from model.nano11.sources import normal
from model.nano21.prepare import Filter
from model.nano26.prepare import files
from model.nano31 import prepare as prior
from model.nano_lab import reading_pairs
from model.nano_lab.encoding import encode_pairs
from . import coding, language

SEED = 3201
HERE = Path(__file__).parent
RUN = BASE/"experiment32"
PIN, PLAN = HERE/"data.json", HERE/"PLAN.md"


def sources():
    return files([Path(__file__),PLAN,prior.PIN,Path(prior.__file__),Path(language.__file__),
                  Path(coding.__file__),Path(reading_pairs.__file__),Path(reading.__file__),
                  ROOT/"evals/nano32_blind.py",ROOT/"evals/nano32_code_cases.py",
                  ROOT/"model/nano20/verify_code.py",ROOT/"model/nano_lab/encoding.py",
                  ROOT/"model/nano/tokenizer.py",ROOT/"model/nano/vocab.json"])


def passages(turns):
    """Keep verified contrast pairs with one unambiguous text span for each question."""
    tok, seen = Tokenizer(), set()
    for _,items in reading_pairs.contrasts(turns):
        (q,a),(s,b) = items[::2]
        if not a.isalpha() or not b.isalpha():
            continue
        matches = [p for p in q.splitlines() if p in s.splitlines() and a in p and b in p and len(p.split())>=12]
        if len(matches)!=1:
            continue
        text = matches[0]
        questions = [re.findall(r"(?m)^([^\n?]+\?)",prompt) for prompt in (q,s)]
        if any(len(v)!=1 for v in questions) or questions[0]==questions[1]:
            continue
        rows = [("reading",style.format(p=text,q=question), " "+answer)
                for (question,),answer in zip(questions,(a,b)) for style in language.FORMS]
        keys = {normal(v) for _,v,_ in rows}
        if len(keys)!=len(rows) or seen.intersection(keys):
            continue
        for seq in encode_pairs(tok,((v,a) for _,v,a in rows)):
            try:
                prior.lessons.span(seq,list(seq).index(ASSISTANT))
            except ValueError:
                break
        else:
            seen.update(keys)
            yield from rows


def rows():
    old = prior.rows()
    if public.digest(old)!=json.loads(prior.PIN.read_text())["train"]:
        raise ValueError("Changed rehearsal turns")
    data = prior.prior.prior.read()
    new = language.training()+list(passages(data["train_language"]))+coding.training()
    occupied = {normal(q) for _,q,_ in old+new}
    extra = []
    for _,q,a in data["replay"]:
        key = normal(q)
        if key not in occupied:
            extra.append(("extra",q,a))
            occupied.add(key)
    extra = Random(SEED).sample(extra,1024)
    # The 3.1 post-hoc wording diagnostics reuse the 3.1 code instructions.
    # Omit that entire family. Older programming rehearsal is still available.
    result = new+[("prior",q,a) for k,q,a in old if k!="code"]+extra
    counts = Counter(k for k,_,_ in result)
    if (len({normal(q) for _,q,a in result})!=len(result) or counts["reading"]<1024
            or counts["prior"]!=5120 or counts["code"]!=1728):
        raise ValueError("Insufficient or repeated lessons")
    return result


def encoded(turns):
    examples = []
    iterator = encode_pairs(Tokenizer(),((q,a) for _,q,a in turns))
    for (kind,_,_),seq in zip(turns,iterator,strict=True):
        pos = list(seq).index(ASSISTANT)
        if pos>=256 or len(seq)<=pos+2:
            raise ValueError("Invalid prompt or target length")
        # Rehearsal trains only the support score. No prior answer enters the update.
        update = kind not in ("prior","extra")
        source = prior.lessons.span(seq,pos) if kind in ("evidence","reading") else -1
        if not update:
            seq = seq[:pos+1]
        if len(seq)>256:
            raise ValueError("Overlong example")
        examples.append((seq,pos,source,int(update)))
    return examples


def evaluation():
    from evals import nano32_blind, nano32_code_cases
    blind = nano32_blind.rows()
    tasks = nano32_code_cases.held()
    if (len(blind)!=80 or len({r["prompt"] for r in blind})!=80
            or Counter(r["position"] for r in blind)!={i:20 for i in range(4)}
            or sorted(Counter(r["style"] for r in blind).values())!=[40,40]
            or any(a["style"]!=b["style"] for a,b in zip(blind[::2],blind[1::2]))
            or len(tasks)!=48 or len({r["prompt"] for r in tasks})!=48
            or any(a["tests"]!=b["tests"] for a,b in zip(tasks[:24],tasks[24:]))):
        raise ValueError("Invalid comparison")
    return blind,tasks


def screen(turns, packet):
    from evals import nano31_wording
    blind, code = packet
    words, structured, exercises = prior.held()
    previous = words+structured+exercises
    for group in nano31_wording.variants().values():
        previous.extend(group)
    def content(q):
        return q.split("\n"+reading.INSTRUCTION)[0]
    reserved = Filter({normal(content(r[key])) for r in previous for key in ("prompt","passage") if key in r}
                      | {normal(r["expected"]) for r in exercises if r["suite"]=="code"})
    if (any(reserved.matches(content(q)) or k=="code" and reserved.matches(a) for k,q,a in turns)
            or any(reserved.matches(r["prompt"]) for r in blind+code)
            or any(reserved.matches(r["passage"]) for r in blind)):
        raise ValueError("Overlap with prior assessments")
    return dict(earlier=prior.check_split(turns,(blind,[],code)),
                prior31=public.digest(sorted(reserved.exact)))


def training():
    pin = json.loads(PIN.read_text())
    turns = rows()
    if pin["sources"]!=sources() or public.digest(turns)!=pin["train"]:
        raise ValueError("Training inputs changed")
    return encoded(turns)


def held():
    packet = evaluation()
    pin = json.loads(PIN.read_text())
    if public.digest(packet)!=pin["held"] or pin["sources"]!=sources():
        raise ValueError("Changed assessments")
    return packet


def freeze():
    stamp = sources()
    turns, packet = rows(),evaluation()
    groups = dict(Counter(k for k,_,_ in turns))
    print(groups,flush=True)
    encoded(turns)
    screens = screen(turns,packet)
    checked = coding.verify()
    if stamp!=sources() or checked["functions"]!=240 or checked["checks"]!=2400:
        raise ValueError("Changed inputs or unverified code")
    record = dict(sources=stamp,groups=groups,train=public.digest(turns),held=public.digest(packet),
                  screens=screens,checks=checked)
    if not PIN.exists():
        save(PIN,record)
    if json.loads(PIN.read_text())!=record:
        raise ValueError("Changed admission")
    print(checked)


if __name__=="__main__":
    freeze()
