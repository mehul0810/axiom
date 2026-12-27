"""Admit complete story groups. Separate the training loader from protected evaluation data."""
from collections import Counter
import json
from pathlib import Path

from evals import public
from evals.nano12_controls import save
from model.nano.data import BASE,ROOT
from model.nano.tokenizer import ASSISTANT,Tokenizer
from model.nano11.sources import normal
from model.nano21.prepare import Filter
from model.nano26.prepare import files
from model.nano32 import prepare as previous, recovery_data
from model.nano_lab.encoding import encode_pairs
from . import lessons,narratives

HERE = Path(__file__).parent
RUN = BASE/"experiment33"
PIN,PLAN = HERE/"data.json",HERE/"PLAN.md"
SEED = lessons.SEED


def sources():
    return files([Path(__file__),PLAN,Path(lessons.__file__),Path(narratives.__file__),
                  Path(previous.__file__),previous.PIN,recovery_data.PIN,
                  ROOT/"evals/nano33_blind.py",ROOT/"model/nano_lab/encoding.py",
                  ROOT/"model/nano/tokenizer.py",ROOT/"model/nano/vocab.json"])


def examples(dev=False):
    groups = list(lessons.contrasts(dev))
    if not dev:
        groups.extend([[row] for row in lessons.rehearsal()])
    return groups


def span(seq,pos,pattern):
    matches = [i for i in range(2,pos-len(pattern)+1) if seq[i:i+len(pattern)]==pattern]
    if len(matches)!=1:
        raise ValueError("Missing or ambiguous source")
    return matches[0]


def encoded(groups,*,screen=False):
    """Rows carry the gold source position, the paired distractor and no rehearsal labels."""
    tok = Tokenizer()
    turns = [(q," "+a if a else ".") for group in groups for _,q,a,b in group]
    seqs = iter(encode_pairs(tok,turns))
    result,excluded = [],[]
    for index,group in enumerate(groups):
        rows = []
        for kind,q,a,b in group:
            seq = next(seqs)
            ids = seq.tolist()
            pos = ids.index(ASSISTANT)
            if not a:
                if b is not None or kind not in ("prior","logic","format"):
                    raise ValueError("Invalid rehearsal")
                if pos<256:
                    rows.append((seq[:pos+1],pos,-1,-1))
                continue
            if len(seq)>256:
                continue
            try:
                source = span(ids,pos,ids[pos+1:-1])
                foil = span(ids,pos,tok.encode(" "+b))
            except ValueError:
                continue
            if source==foil or tok.decode(ids[pos+1:-1])!=" "+a:
                raise ValueError("Incorrect pointer label")
            rows.append((seq,pos,source,foil))
        if len(rows)!=len(group):
            if not screen:
                raise ValueError("Admitted alignment changed")
            excluded.append(index)
        else:
            result.extend(rows)
    return result,excluded


def digest(groups):
    return public.digest(groups)


def load(dev=False):
    pin = json.loads(PIN.read_text())
    key = "development" if dev else "training"
    if pin["sources"]!=sources():
        raise ValueError("Changed inputs")
    groups = examples(dev)
    excluded = set(pin[key]["excluded"])
    keep = [rows for i,rows in enumerate(groups) if i not in excluded]
    if digest(keep)!=pin[key]["digest"] or len(groups)!=len(keep)+len(excluded):
        raise ValueError("Changed split")
    return keep


def training():
    return encoded(load())[0]


def held():
    from evals import nano33_blind
    rows = nano33_blind.rows()
    pin = json.loads(PIN.read_text())
    if digest(rows)!=pin["held"] or sources()!=pin["sources"]:
        raise ValueError("Changed test packet")
    return rows


def admit(groups):
    data,excluded = encoded(groups,screen=True)
    rejected = set(excluded)
    keep = [g for i,g in enumerate(groups) if i not in rejected]
    tags = Counter(k for g in keep for k,*_ in g)
    record = dict(groups=len(keep),excluded=excluded,counts=dict(tags),digest=digest(keep),
                  targets=sum(len(x)-n-1 for x,n,*_ in data))
    print("Admitted",dict(tags),"dropped groups",len(excluded),flush=True)
    return keep,record


def screens(training,dev,packet):
    from evals import nano32_confirm_blind as prior_reading, nano32_confirm_code, nano32_phrasing
    old = prior_reading.rows()
    controls = [*old,*nano32_confirm_code.held(),*previous.held()[0],*previous.held()[1]]
    protected = {normal(r[key]) for r in controls for key in ("prompt","passage") if key in r}
    protected.update(map(normal,nano32_phrasing.prompts(old)))
    exclusion = Filter(protected)
    turns = [(k,q," "+a if a else ".") for group in training+dev for k,q,a,b in group]
    if len({normal(q) for k,q,a in turns})!=len(turns):
        raise ValueError("Repeated instruction")
    if any(exclusion.matches(q) for k,q,a in turns):
        raise ValueError("Earlier trial overlap")
    if any(exclusion.matches(r[key]) for r in packet for key in ("prompt","passage")):
        raise ValueError("Test overlap")
    train_passages = {normal(p) for p,*_ in [*narratives.training(),*lessons.inherited()]}
    development = {normal(p) for p,*_ in narratives.development()}
    if train_passages & development or any(exclusion.matches(p) for p in train_passages|development):
        raise ValueError("Historical or development passage overlap")
    blocked = Filter(train_passages)
    if any(blocked.matches(p) for p in development):
        raise ValueError("Development passage fragment in training")
    checks = previous.screen(turns,(packet,[]))
    return dict(previous=checks,protected=digest(sorted(protected)))


def freeze():
    from evals import nano33_blind
    stamp = sources()
    packet = nano33_blind.rows()
    if (len(packet)!=160 or len({row["prompt"] for row in packet})!=160
            or any(a["style"]==b["style"] or any(a[k]!=b[k] for k in ("passage","expected","choices"))
                   for a,b in zip(packet[:80],packet[80:],strict=True))):
        raise ValueError("Unmatched crossover")
    training,train_record = admit(examples())
    dev,dev_record = admit(examples(True))
    if (train_record["counts"]["authored"]<17500 or train_record["counts"]["logic"]<1200
            or dev_record["counts"]["dev"]!=384):
        raise ValueError("Insufficient complete contrasts")
    checks = screens(training,dev,packet)
    if stamp!=sources():
        raise ValueError("Changed during admission")
    record = dict(sources=stamp,training=train_record,development=dev_record,held=digest(packet),screens=checks)
    if not PIN.exists():
        save(PIN,record)
    if json.loads(PIN.read_text())!=record:
        raise ValueError("Different admission")
    print("Verified",record["training"]["targets"],"targets per pass")


if __name__=="__main__":
    freeze()
