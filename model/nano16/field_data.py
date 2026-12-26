"""Train averaged perceptrons on source-aligned, type-checked records and replay."""
from collections import Counter,defaultdict
import hashlib
import json
from random import Random

from model.nano11.sources import normal
from model.nano11.prepare import Screen
from model.nano12.spans import WORD
from model.nano13 import prepare as prior,requests,structured,values as v
from . import fields as f,language_data,prepare

SEED = 1619
QUOTAS = {**dict.fromkeys(prior.TYPED,384),**dict.fromkeys(prior.COPY,128),"fresh":1536,"negative":512}


def dev():
    for n in range(8):
        yield "record",f'Encode into JSON only: rack="K{n}", depth={n}, locked=true.',v.compact(
            dict(rack=f"K{n}",depth=n,locked=True))
        yield "object",f'Show one JSON object with field booth set to "0{n}" and field cap set to {n}.',v.compact(
            dict(booth=f"0{n}",cap=n))
        yield "tool",f'Give the JSON name and arguments for route_bus(stop="E{n}", open=false).',v.compact(
            dict(name="route_bus",arguments=dict(stop=f"E{n}",open=False)))
        yield "call",f"Call inspect_box using drawer {n} and sealed true. Show the name and arguments in JSON.",v.compact(
            dict(name="inspect_box",arguments=dict(drawer=n,sealed=True)))


def fresh(rng):
    for i in range(6000):
        count = rng.randint(1,4)
        keys = rng.sample(structured.KEYS,count)
        call = i%2
        tool = rng.choice(structured.VERBS)+"_"+rng.choice(structured.NOUNS) if call else None
        intro = rng.choice(("Construct JSON with ", "Return only one JSON object with ",
                            "Give just the JSON. ", "JSON, no prose. ", "Only JSON: "))
        if call:
            intro = rng.choice(("Return a JSON tool call to @ using name and arguments with ",
                                "Use @. JSON name and arguments only. ",
                                "Call @ in JSON, name and arguments only. ",
                                "In JSON, provide name and arguments for @ using "))
        layout = rng.choice(("@=@","@: @","@ @","@ is @","set @ to @","@ set to @","@ = @",
                             "key @ should be @","@ should be @",'"@": @'))
        sep = rng.choice((", ","; "," and "))
        values = {k:structured.value(rng,k) for k in keys}
        def row():
            _,q,a,tags = requests._render(intro,tool,"",values,layout,sep,'"')
            return "fresh",q,a,tags
        left = row()
        key = rng.choice(keys)
        for _ in range(20):
            x = structured.value(rng,key)
            if v.compact(x)!=v.compact(values[key]):
                values[key] = x
                break
        yield left,row()


def negatives(rng):
    # Identical data formats with a different objective. No JSON or call wanted.
    for _ in range(1024):
        k,other = rng.sample(("days","cost","count","visits","seats","users","total","pages"),2)
        prefix = rng.choice(("No JSON.","Without JSON.","Just a plain number.",
                             "Avoid JSON output.","Do not call tools.","Read the record."))
        x,y,z = rng.sample(range(100,900),3)
        def row(n):
            q = f"{prefix} Give only the value of {k}. {k}={n}, {other}={z}."
            return "negative",q,str(n)
        yield row(x),row(y)


def sample(row):
    kind,q,a,*labels = row
    tokens = list(f._TOKEN.finditer(q))
    if not labels:
        return f.DEFER,tokens,[v.SKIP]*len(tokens)
    words = list(WORD.finditer(q))
    marks = {(words[i].start(),words[i+length].end()):role
             for i,(role,length) in enumerate(labels[0]) if role}
    roles = [marks.get(m.span(2 if m[1] else 0),0) for m in tokens]
    mode = f.CALL if v.TOOL in roles else f.OBJECT
    if f._decode(mode,q,tokens,roles)!=a or v.compact(json.loads(a))!=a:
        return None
    return mode,tokens,roles


def collect(screen):
    development = [normal(q) for _,q,_ in (*dev(),*language_data.development())]
    protected = Screen(development)
    reserved = {prepare.shape(q) for q in development}
    counts,seen,rows = Counter(),set(),[]
    old = (row for row in prior.load() if row[0] in QUOTAS)
    for source,quota in ((zip(old,old,strict=True),prior.COPY|prior.TYPED),
                         (fresh(Random(SEED)),["fresh"]),(negatives(Random(SEED+1)),["negative"])):
        for pair in source:
            kind = pair[0][0]
            if counts[kind]>=QUOTAS[kind]:
                continue
            keys = {normal(row[1]) for row in pair}
            if len(keys)!=2 or keys & seen or pair[0][2]==pair[1][2]:
                continue
            if any(prepare.shape(q) in reserved or protected.matches(normal(q)) or "omit" in normal(q)
                   or screen.matches(normal(q)) or screen.matches(normal(a)) for _,q,a,*_ in pair):
                continue
            for row in pair:
                if row[0]!=kind:
                    raise ValueError("Unmatched field pair")
                if kind in prior.QUOTAS:
                    prior.checked(row)
            if all(map(sample,pair)):
                rows.extend(pair)
                counts[kind]+=2
                seen.update(keys)
            if all(counts[k]==QUOTAS[k] for k in quota):
                break
    if counts!=QUOTAS:
        raise ValueError(f"Incomplete field sample {counts}")
    return rows


def train(rows):
    # Sparse, time-averaged perceptron with one pass per shuffled epoch.
    examples = []
    for row in rows:
        mode,tokens,roles = sample(row)
        inputs = f.features(tokens)
        examples.append((next(inputs),mode,list(zip(inputs,roles,strict=True))))
    positive = Counter(k for query,mode,_ in examples if mode for k in query)
    negative = Counter(k for query,mode,_ in examples if not mode for k in query)
    markers = [k for k,n in positive.items() if k.isalpha() and k!="bias" and n>=.8*positive["bias"]]
    avoid = [k for k,n in negative.items() if n>=12 and k not in positive and k.partition(" ")[2] in markers]
    if not markers:
        raise ValueError("No common output format marker")
    weights,totals = dict(markers=sorted(markers),avoid=sorted(avoid)),{}
    rng = Random(SEED)
    for name,size in (("mode",3),("tokens",v.ROLES)):
        current = defaultdict(lambda:[0]*size)
        total = defaultdict(lambda:[0]*size)
        steps = 0
        for _ in range(3):
            rng.shuffle(examples)
            for query,mode,positions in examples:
                if name=="tokens" and mode==f.DEFER:
                    continue
                for keys,label in ([(query,mode)] if name=="mode" else positions):
                    steps+=1
                    guess,_ = f.decide(current,keys,size)
                    if guess!=label:
                        for key in keys:
                            for idx,change in ((label,1),(guess,-1)):
                                current[key][idx]+=change
                                total[key][idx]+=steps*change
        weights[name] = {k:[round(x-t/steps,4) for x,t in zip(w,total[k])] for k,w in current.items()}
        totals[name] = steps
    weights["training"] = dict(seed=SEED,counts=Counter(row[0] for row in rows),steps=totals,
                               sha256=hashlib.sha256(v.compact(rows).encode()).hexdigest())
    return weights


if __name__=="__main__":
    weights = train(collect(prepare.screen()[0]))
    prepare.RUN.mkdir(exist_ok=True,parents=True)
    with (prepare.RUN/"fields.json").open("x") as out:
        json.dump(weights,out,sort_keys=True,separators=(",",":"))
    print(weights["training"])
