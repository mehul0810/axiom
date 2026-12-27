"""Derive evidence from rendered statements, including facts that must be joined."""
from random import Random
import re

from model.nano29.prepare import read
from model.nano32.language import PEOPLE, COLORS, PLACES as STOPS, DAYS, DOMAINS
from model.nano33 import lessons as earlier

# Each row joins the subject of a statement to an item through a unique key.
# Vary the query target, relation direction and distance independently.
PLACES = STOPS.replace(" Green ", " ")
OBJECTS = "scarf coat bag umbrella radio chair watch clock mirror bicycle lamp basket cup violin hat map"
ANIMALS = "rabbit horse fox dog cat sheep goat pig calf pony duck parrot turtle donkey mouse"
FOOD = "bread cheese rice butter milk coffee tea jam pasta flour honey sugar salt fruit"
PLANTS = "mint sage basil thyme rosemary lavender parsley fennel dill oregano coriander"
WHICH = (
    (PEOPLE,COLORS,OBJECTS,"{a} packed the {b} box.", "The {b} box contained the {c}.",
     "Who packed the box containing the {c}?"),
    (DAYS,PEOPLE,ANIMALS,"On {a} our visitor was {b}.", "{b} brought a pet {c}.",
     "What day did we see the {c}?"),
    (COLORS,PLACES,FOOD,"The {a} van made the only delivery to {b}.", "{b} received the shipment of {c}.",
     "What color was the van carrying {c}?"),
    (PEOPLE,PLACES,OBJECTS,"At {b} we spoke with {a}.","We found the {c} at {b}.",
     "Who did we speak with where the {c} was found?"),
    (PLACES,COLORS,PEOPLE,"The {b} trail ended at {a}.","The walker on the {b} trail was {c}.",
     "Where did {c} end the walk?"),
    (FOOD,DAYS,PEOPLE,"The special delivery was {a} on {b}.","Our driver on {b} was {c}.",
     "Which product did {c} deliver?"),
    (ANIMALS,PEOPLE,COLORS,"The {a} belonged to {b}.","A {c} ribbon went to {b}.",
     "Which animal belonged to the winner of the {c} ribbon?"),
    (PEOPLE,DAYS,COLORS,"The guide on {b} was {a}.","We visited the {c} tower on {b}.",
     "Who guided us on the day of our visit to the {c} tower?"),
)
CALIBRATE = (
    (PLANTS,PEOPLE,COLORS,"Some {a} was planted by {b}.","The {c} apron was worn by {b}.",
     "What herb did the person in the {c} apron plant?"),
    (PEOPLE,COLORS,ANIMALS,"The {b} badge identified {a}.","The {c} was fed by the keeper with the {b} badge.",
     "Who fed the {c}?"),
)
DEVELOP = (
    (PEOPLE,PLANTS,PLACES,"The grower of the {b} was {a}.","The {b} came from {c}.",
     "Who grew the herb from {c}?"),
    (OBJECTS,PEOPLE,DAYS,"The {a} was returned by {b}.","We recorded the return by {b} on {c}.",
     "What was returned on {c}?"),
)

STYLES = (
    "{p}\n{q}\n{i}", "{i}\n{q}\n\n{p}", "Report:\n{p}\n\n{i} {q}",
    "{q}\nConsider the following.\n{p}\n{i}", "{i} Read this.\n{p}\n{q}", "{q}\n{i}\n{p}",
)
OTHER = {
    "calibration": ("{p}\nPlease answer in a single word. {q}", "{q}\n{p}\nOne word is enough."),
    "dev": ("{p}\n\nBased on this account, {q}\nGive a one-word response.",
            "{q}\nUse this information.\n{p}\nWrite the answer and nothing more."),
}


def edge(sentence, left, right):
    words = re.findall("[a-zA-Z]+", sentence)
    keys = [s for s in words if s in left]
    values = [s for s in words if s in right]
    if len(keys)!=1 or len(values)!=1:
        raise ValueError("Ambiguous edge")
    return keys[0], values[0]


def resolve(lines, query, names, keys, objects):
    """Recover links from the text itself. Every identifier has one role."""
    first,second = {},{}
    for line in lines:
        words = set(re.findall("[a-zA-Z]+",line))
        if words.intersection(names):
            key,value = edge(line,keys,names)
            target = first
        else:
            key,value = edge(line,objects,keys)
            target = second
        if key in target:
            raise ValueError("Duplicate binding")
        target[key] = value
    wanted = [s for s in re.findall("[a-zA-Z]+",query) if s in objects]
    if len(wanted)!=1 or len(second)!=4:
        raise ValueError("Invalid question")
    return first.get(second[wanted[0]])


def linked(domain,rng,i):
    pool,links,objects,f,g,q = domain
    a,b,c = [rng.sample(s.split(),4) for s in (pool,links,objects)]
    right = [g.format(b=y,c=z) for y,z in zip(b,c)]
    order = rng.sample(range(8),8)
    idx = i%4
    alt = (idx+1+i//8%3)%4
    swap = bool(i//4%2)
    def example(n,change=False,omit=False):
        names = list(a)
        if change:
            names[idx],names[alt] = names[alt],names[idx]
        facts = [f.format(a=x,b=y) for x,y in zip(names,b)]+right
        lines = [facts[j] for j in order if not (omit and j==n)]
        question = q.format(c=c[n])
        actual = resolve(lines,question,a,b,c)
        if actual!=(None if omit else names[n]):
            raise ValueError("Evidence mismatch")
        return " ".join(lines),question,actual
    first = example(idx)
    other = example(idx,True) if swap else example(alt)
    missing = example(idx,omit=True)
    return first,other,missing


def contrasts(part):
    domains,n,seed = {"train":(WHICH,192,3411),"calibration":(CALIBRATE,64,3412),
                      "dev":(DEVELOP,48,3413)}[part]
    rng = Random(seed)
    for d,domain in enumerate(domains):
        for i in range(n):
            first,other,missing = linked(domain,rng,i)
            if part=="train":
                fmt = rng.choice(STYLES).replace("{i}",rng.choice(earlier.INSTRUCTIONS))
            else:
                fmt = OTHER[part][(d+i//8)%2]
            group = []
            for (p,q,a),(_,_,b) in ((first,other),(other,first)):
                group.append(("join",fmt.format(p=p,q=q),a,b))
            yield group
            if part=="train":
                conditional = rng.choice(STYLES).replace("{i}",
                    "Answer in one word. If the evidence is missing, write unknown.")
                p,q,_ = missing
                absent = conditional.format(p=p,q=q)
                p,q,a = first
                yield [("missing",absent,"unknown",None),
                       ("join",conditional.format(p=p,q=q),a,other[2])]


def associations(part):
    """Randomized literal binding and ordinal reasoning with independently permuted mentions."""
    rng = Random({"train":3421,"calibration":3422,"dev":3423}[part])
    if part=="train":
        domains = DOMAINS
        count = 128
    elif part=="calibration":
        domains = [(PEOPLE,PLANTS,"We divided up the garden chores.",
                    ("{x} watered the {y}.","The {y} was watered by {x}."),
                    ("Who watered the {y}?","Whose job was watering the {y}?"))]
        count = 128
    else:
        domains = [(COLORS,ANIMALS,"I made a note of the toys in the shop.",
                    ("The {y} was painted {x}.","I saw the {x} {y} on display."),
                    ("What color was the {y}?","Which color was used for the {y}?"))]
        count = 96
    for pool,labels,intro,clauses,questions in domains:
        for i in range(count):
            names,topics = [rng.sample(s.split(),4) for s in (pool,labels)]
            slots = rng.choices(clauses,k=4)
            fmt = (rng.choice(STYLES).replace("{i}",rng.choice(earlier.INSTRUCTIONS)) if part=="train"
                   else OTHER[part][i//8%2])
            a,b = i%4,(i%4+1+i//8%3)%4
            template = rng.choice(questions)
            pair = []
            for changed in (False,True):
                items = names.copy()
                if changed and i//4%2:
                    items[a],items[b] = items[b],items[a]
                idx = b if changed and not i//4%2 else a
                facts = [s.format(x=x,y=y) for s,x,y in zip(slots,items,topics,strict=True)]
                query = template.format(y=topics[idx])
                matches = [x for line in facts for k,x in [edge(line,topics,names)] if k==topics[idx]]
                if matches!=[names[b if changed else a]]:
                    raise ValueError("Incorrect direct binding")
                pair.append(("direct",fmt.format(p=" ".join([intro,*facts]),q=query),
                             matches[0],names[a if changed else b]))
            yield pair


def excerpts():
    """Use intact sentences from the screened training books and exact contiguous quotes."""
    rng = Random(3431)
    seen = set()
    for paragraph in read()["prose"]:
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])",paragraph)
        for s in sentences:
            if not 15<=len(s.split())<=54 or s in seen or not re.fullmatch(r"[A-Z][a-zA-Z ,'-]+[.!]",s):
                continue
            keys = list(re.finditer(r"\b([a-z]{3,} [a-z]+ [a-z]{3,}) ([a-z]{4,})\b",s))
            rng.shuffle(keys)
            for match in keys:
                clue,answer = match.groups()
                if (s.count(clue)!=1 or len(re.findall(r"\b"+answer+r"\b",s,re.I))!=1
                        or match.end()<len(s) and s[match.end()] in "'-"):
                    continue
                if s.split(clue+" ",1)[1].split()[0].rstrip(",.!")!=answer:
                    continue
                prompt = rng.choice(STYLES).format(p=s,q=f'Which word follows "{clue}"?',i=rng.choice(earlier.INSTRUCTIONS))
                yield [("quote",prompt,answer,None)]
                seen.add(s)
                break
            if s in seen:
                break


def groups(part):
    yield from contrasts(part)
    yield from associations(part)
    if part!="train":
        return
    yield from excerpts()
    # Reuse two orderings for each previously validated paired relation.
    for i,rows in enumerate(earlier.contrasts()):
        if not i%2:
            yield rows
    for row in earlier.rehearsal():
        yield [row]
