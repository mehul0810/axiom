"""Family-disjoint training, development and untouched prose with verified derivations."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from random import Random

from evals import nano28_controls as controls, public
from evals.nano12_controls import save
from model.nano.data import BASE
from model.nano.tokenizer import BOS, EOS, Tokenizer
from model.nano11.sources import digest, normal
from model.nano21.prepare import Filter
from model.nano27 import arithmetic, prepare as prior, diagnostics

HERE = Path(__file__).parent
RUN = BASE/"experiment28"
REVIEW, PIN = HERE/"review.json", HERE/"data.json"
INDEX = RUN/"indices.json"
DIGITS = (*prior.DIGITS, "Write only the final number.", "Just the number, please.",
          "Give the result in digits only.", "Answer with a single number.")


def modules():
    from . import lessons, passages
    return {"numbers":lessons,"language":passages}


def identity():
    for name in controls.SAMPLES:
        controls.verify(name)
    paths = [Path(__file__), REVIEW, Path(arithmetic.__file__), Path(prior.__file__), prior.PIN,
             Path(controls.__file__), *(controls.pin(k) for k in controls.SAMPLES)]
    for m in modules().values():
        paths.extend((Path(m.__file__),prior.old.ROOT/("test_nano28_"+Path(m.__file__).name)))
    return prior.old.files(paths)


def reviewed():
    reports = json.loads(REVIEW.read_text())
    rows = {}
    for name,m in modules().items():
        data = m.examples()
        gate = reports[name]
        if (gate["approved"] is not True or gate["source"]!=digest(Path(m.__file__))
                or public.digest(data)!=gate["rendered"] or
                len({normal(e["passage"]) for e in data})!=len(data)):
            raise ValueError("Unreviewed or repeated passages")
        rows[name]=data
    return rows


def proof(e):
    facts,program = e["facts"],e["expression"]
    value = arithmetic.execute(facts,program)
    stack,steps = [],[]
    for t in program:
        if type(t) is int:
            stack.append(facts[t])
        else:
            b,a = stack.pop(),stack.pop()
            c = arithmetic.operation(a,b,t)
            if not {"+":c-a==b, "-":c+b==a, "*":c==a*b, "//":b*c==a}[t]:
                raise ValueError("Inconsistent arithmetic step")
            op = {"*":"×","//":"÷"}.get(t,t)
            steps.append(f"{a} {op} {b} = {c}")
            stack.append(c)
    if stack!=[value] or value<=0:
        raise ValueError("Incorrect final quantity")
    return str(value),". ".join(steps)+"."


def numeric(e,i):
    answer,work = proof(e)
    a,b = prior.numeric(dict(e,explanation=work))
    if answer!=b or not all(e[k].endswith("?") for k in ("extract","compute")):
        raise ValueError("Invalid numerical lesson")
    for k,y in (("extract",a),("compute",b)):
        yield k,prior.combine(e["passage"],e[k],DIGITS[(i//4)%len(DIGITS)],i),y


def examples(kind,e,i):
    if kind=="numbers":
        return list(numeric(e,i))
    return prior.render(e,i,kind)


def split(rows,kind):
    groups = defaultdict(list)
    for i,e in enumerate(rows):
        groups[e["family"]].append(i)
    families = sorted(groups)
    if len(families)<48:
        raise ValueError("Not enough independent scenes")
    rng = Random(2801)
    rng.shuffle(families)
    out = defaultdict(list)
    for j,family in enumerate(families):
        ids = groups[family]
        if kind=="numbers":
            contrasts = list(zip(ids[::2],ids[1::2],strict=True))
            rng.shuffle(contrasts)
            ids = [i for pair in contrasts for i in pair]
        else:
            rng.shuffle(ids)
        if j<12:
            out["dev"].extend(ids[:8 if kind=="numbers" else 4])
        elif kind=="language" and j<22:
            out["test"].extend(ids[:2])
        elif kind=="language":
            out["causal"].extend(ids[:3])
            out["train"].extend(ids[3:])
        else:
            out["train"].extend(ids[:48])
    return out


def choose(rows,previous):
    reserved = prior.controls.reserve()
    reserved.update(normal(r["prompt"]) for r in controls.past())
    reserved.update(normal(r["prompt"]) for name in controls.SAMPLES for r in controls.cases(name))
    reserved.update(normal(q) for _,q,_ in diagnostics.examples())
    test = Filter(reserved)
    if any(test.matches(s) for _,q,a in previous["replay"] for s in (q,a)):
        raise ValueError("Rehearsal overlaps protected prompts")
    held = reserved | {normal(q) for group in previous.values() for _,q,_ in group}
    spec = defaultdict(list)
    rng = Random(2802)
    groups = {k:split(v,k) for k,v in rows.items()}
    seen = set()
    for part in ("test","dev","causal","train"):
        blocked = Filter(held)
        for k,data in rows.items():
            for i in groups[k].get(part,()):
                e = data[i]
                variant = rng.randrange(4*len(DIGITS))
                texts = [e["passage"]]
                if part in ("dev","train"):
                    texts.extend(s for _,q,a in examples(k,e,variant) for s in (q,a))
                if any(blocked.matches(t) for t in texts):
                    continue
                key = normal(e["passage"])
                if key in seen:
                    raise ValueError("Duplicate passage across groups")
                seen.add(key)
                work = False
                if part=="train" and k=="numbers" and rng.randrange(4)==0:
                    derivation = worked(e)
                    work = not any(blocked.matches(s) for s in derivation[1:])
                spec[part].append([k,i,variant,work])
                if part in ("test","dev"):
                    # Reserve passages and prompts. A bare answer such as 7
                    # normalizes to the same numeric shape as every other integer.
                    held.add(key)
                    held.update(normal(t) for t in texts[1::2])
        # If either story is excluded, keep its counterfactual out as well.
        accepted = {i for k,i,_,_ in spec[part] if k=="numbers"}
        spec[part] = [r for r in spec[part] if r[0]!="numbers" or (r[1]^1) in accepted]
    if any(len(spec[part])<.85*sum(len(group.get(part,())) for group in groups.values())
           for part in ("train","dev","causal","test")):
        raise ValueError("Excessive overlap or insufficient eligible rows: "+str(
            {k:dict(Counter(v[0] for v in ids)) for k,ids in spec.items() if k!="drill"}))
    # Additional single operations use exact reversibility as a second check.
    # Screen entire exercises, even when only operand values have changed.
    blocked = Filter(held)
    spec["drill"] = [i for i,(_,q,_) in enumerate(drills()) if not blocked.matches(q)]
    return dict(spec)


def drills():
    rng = Random(2803)
    for op,word in (("+","plus"),("-","minus"),("*","times"),("//","divided by")):
        pairs = [(a,b) for a in range(2,41) for b in range(2,21) if a!=b]
        rng.shuffle(pairs)
        for j,(a,b) in enumerate(pairs[:512]):
            x = {"+":a,"-":a+b,"*":a,"//":a*b}[op]
            y = arithmetic.execute([x,b],[0,1,op])
            inverse = {"+":y-b,"-":y+b,"*":y//b,"//":y*b}[op]
            if inverse!=x:
                raise ValueError("Invalid arithmetic practice")
            cue = DIGITS[rng.randrange(len(DIGITS))]
            sign = {"*":"×","//":"÷"}.get(op,op)
            q = f"What is {x} {word} {b}?" if j%2 else f"Calculate {x} {sign} {b}."
            yield "fact",q+" "+cue,str(y)


def worked(e):
    return "equations",e["passage"]+"\n"+e["compute"]+" Show the equations.",proof(e)[1]


def assemble(rows,spec,previous,selected):
    pool = dict(train=[],dev=[],guard=previous["guard"]+previous["dev"],replay=previous["replay"])
    # Prior verified passages are reused as complete texts. No old test or dev material is fitted.
    counts,prose = Counter(),[]
    for group in selected.values():
        for e in group:
            counts[e["family"]]+=1
            if counts[e["family"]]<=8:
                prose.append(e["passage"])
    test,numbers = [],list(selected["numbers"])
    for part,ids in spec.items():
        if part=="drill":
            practice = list(drills())
            pool["train"].extend(practice[i] for i in ids)
            continue
        for kind,i,variant,extra in ids:
            e = rows[kind][i]
            if part in ("causal","test"):
                (test if part=="test" else prose).append(e["passage"])
            else:
                pool[part].extend(examples(kind,e,variant))
                if kind=="numbers" and part=="train":
                    numbers.append(e)
                    if extra:
                        pool[part].append(worked(e))
    return pool,prose,test,numbers


def encode_prose(texts,tok):
    import numpy as np
    rows = []
    for text in texts:
        ids = tok.encode(text)
        if not text.strip() or tok.decode(ids)!=text or len(ids)>382 or any(256<=i<=259 for i in ids):
            raise ValueError("Invalid causal input")
        rows.append(np.asarray([BOS,*ids,EOS],dtype=np.uint16))
    return rows


def audit(pool,prose,test,numbers):
    inventory = prior.old.prior.inventory(pool)
    tok = Tokenizer()
    if len(set(map(normal,prose+test)))!=len(prose+test) or len(test)<16:
        raise ValueError("Repeated or insufficient prose")
    for name,texts in (("causal",prose),("test",test)):
        inventory[name] = dict(rows=len(texts),targets=sum(len(x)-1 for x in encode_prose(texts,tok)))
    held = {normal(c["prompt"]) for k in controls.SAMPLES for c in controls.cases(k)}
    held.update(normal(c["prompt"]) for c in controls.past())
    held.update(map(normal,test))
    held.update(normal(q) for k in ("guard","dev") for _,q,_ in pool[k])
    blocked = Filter(held)
    if (any(blocked.matches(text) for text in prose)
            or any(blocked.matches(e["passage"]) for e in numbers)
            or any(blocked.matches(s) for k in ("train","replay") for _,q,a in pool[k] for s in (q,a))):
        raise ValueError("Overlap in final training curriculum")
    return dict(inventory=inventory,ranker=len(numbers),operations=dict(Counter(
        "".join(t for t in e["expression"] if type(t) is str) for e in numbers)))


def read():
    record = json.loads(PIN.read_text())
    spec = json.loads(INDEX.read_text())
    if record["identity"]!=identity() or public.digest(spec)!=record["indices"]:
        raise ValueError("Changed split or training procedure")
    data = assemble(reviewed(),spec,*prior.read())
    if public.digest(data)!=record["payload"]:
        raise ValueError("Changed training data")
    return data


def main():
    stamp = identity()
    rows = reviewed()
    previous,selected = prior.read()
    spec = choose(rows,previous)
    data = assemble(rows,spec,previous,selected)
    report = audit(*data)
    if stamp!=identity():
        raise ValueError("Sources changed during screening")
    record = dict(identity=stamp,indices=public.digest(spec),payload=public.digest(data),**report)
    RUN.mkdir(exist_ok=True,mode=0o700)
    for path,item in ((INDEX,spec),(PIN,record)):
        if not path.exists():
            save(path,item)
        if json.loads(path.read_text())!=item:
            raise ValueError("Could not reproduce training material")
    print({k:v["rows"] for k,v in report["inventory"].items()},report["ranker"])


if __name__=="__main__":
    main()
