"""Training-only, answer-changing interventions and a second reading of each event."""
from random import Random
import re

from model.nano14.batches import targets
from model.nano15 import contexts, development, problems
from . import story

IN = ("buys","gets","collects","receives","finds","purchases","adds","wins","accepts","acquires")
OUT = ("sells","gives away","loses","uses","donates","distributes","discards","ships","sends","removes")
PEOPLE = ("Hugo","Ari","Leila","Tomas","Zoe","Nico","Maya","Ravi","Sofia","Matteo")
STOCK = ("pens","tiles","ribbons","bottles","stickers","books","pencils","cards","badges","balls")
PACKS = ("boxes","packs","bags","crates","sets")
VERB = re.compile(r"\b(buys|gets|collects|receives|finds|purchases|adds|wins|accepts|acquires|"
                  r"sells|gives away|loses|uses|donates|distributes|discards|ships|sends|removes)\b")


def verify(text, labels, answer):
    """Audit printed inventory in units, independent of the label construction."""
    facts,question = text.rsplit(". ",1)
    if not question.endswith("?") or not any(w in question for w in ("many","total","count")):
        raise ValueError("Missing query")
    inventory = who = item = None
    steps = []
    for event in re.split(r"\. |, then | and then |; ",facts):
        numbers = list(map(int,re.findall(r"\d+",event)))
        if any(w in event.split() for w in ("shelf","aisle","bin","locker","rack")):
            if len(numbers)!=1:
                raise ValueError("Invalid distractor")
            steps.append("ignore")
            continue
        actors = [w for w in event.split() if w in PEOPLE]
        units = [w for w in event.split() if w in STOCK]
        if who is None:
            who, = actors
            item, = units
        if actors!=[who] or units!=[item] or not event.startswith(who+" "):
            raise ValueError("Wrong subject or unit")
        if ("each" in event or "apiece" in event) and len(numbers)==2:
            quantity = sum([numbers[1]]*numbers[0])
        else:
            quantity, = numbers
        if inventory is None:
            inventory = quantity
            steps.append("start")
        else:
            verb, = VERB.findall(event)
            if verb in {"loses","gives away","sells","distributes","donates","discards",
                        "uses","ships","sends","removes"}:
                inventory-=quantity
                sign = "-"
            else:
                inventory+=quantity
                sign = "+"
            steps.append("group"+sign if len(numbers)==2 else sign)
        if len(numbers)==2:
            steps.append("*")
        if not 0<=inventory<=999:
            raise ValueError("Impossible inventory")
    if question not in {f"How many {item} remain?",f"How many {item} does {who} have now?",
                        f"What is the final count of {item}?",f"What is the new total of {item}?"}:
        raise ValueError("Question does not request final inventory")
    if steps!=labels or str(inventory)!=answer:
        raise ValueError("Inconsistent inventory or evidence labels")


def pairs(rng, stage):
    """Use the same quantities for the two sides, with a change in direction."""
    while True:
        who,item = rng.choice(PEOPLE),rng.choice(STOCK)
        pack = rng.choice(PACKS)
        a,b = rng.randint(7,16),rng.randint(7,15)
        initial = rng.choice(("starts with","has","owns","counts","holds","keeps"))
        labels = ["start"]
        if rng.random()<.5:
            start = f"{who} {initial} {a} {pack}"+rng.choice(
                (f" of {b} {item} each",f", each containing {b} {item}",f" containing {b} {item} apiece",
                 f" with {b} {item} in each",f" filled with {b} {item} each"))
            stock = a*b
            labels.append("*")
        else:
            stock = rng.randint(50,180)
            start = f"{who} {initial} {stock} {item}"
        if stage>=2 and rng.random()<.5:
            place = rng.choice(("shelf","aisle","bin","locker","rack"))
            mark = rng.choice(("is marked","is designated","is labelled","has the number","is numbered"))
            start = f"The {place} {mark} {rng.randint(1,99)}. "+start
            labels.insert(0,"ignore")
        grouped = stage>=1 and rng.random()<.45
        amount,factor,extra = rng.randint(2,6),rng.randint(2,5),rng.randint(2,10)
        prep = rng.choice(("of","containing","with","holding","carrying"))
        obj = f"{amount} {pack} {prep} {factor} {item} each" if grouped else f"{amount} {item}"
        delta = amount*factor if grouped else amount
        sign = rng.choice(("+","-"))
        end = rng.choice(IN if sign=="+" else OUT)
        final = f"{who} {end} {extra} {item}"
        join = rng.choice((". ",", then "," and then ","; "))
        second = rng.choice((". ",", then ","; "))
        ask = rng.choice((f"How many {item} remain?",f"How many {item} does {who} have now?",
                          f"What is the final count of {item}?",f"What is the new total of {item}?"))
        single = stage>0 and (len(labels)+int(grouped)>=4 or (len(labels)+int(grouped)>=2 and rng.random()<.35))
        pair = []
        for action,verbs,d in (("+",IN,delta),("-",OUT,-delta)):
            lead = rng.choice(verbs)
            tail = "" if single else second+final
            text = f"{start}{join}{who} {lead} {obj}{tail}. {ask}"
            plan = labels+(["group"+action,"*"] if grouped else [action])+([] if single else [sign])
            answer = str(stock+d+(0 if single else extra if sign=="+" else -extra))
            verify(text,plan,answer)
            pair.append((text,plan,answer))
        yield pair


def replay():
    """A balanced stream from two earlier generators. Verify before replay."""
    for rows in zip(problems.groups("stories",1651),contexts.groups(1652)):
        for group in rows:
            for q,a,positions,ops in group:
                if positions!=sorted(positions):
                    continue
                values = [int(w) for w in re.findall(r"\d+",q)]
                if problems._result(values,ops)!=int(a):
                    raise ValueError("Invalid replay")
                yield q,["start",*ops],a


def encoded(row):
    q,plan,answer = row
    words = story.TOKEN.findall(q.casefold())
    values = [w for w in words if w.isdecimal()]
    if len(plan)!=len(values) or any(len(x)>3 for x in values):
        raise ValueError("Misaligned labels")

    def label(_,op,x,y):
        return targets([int(x),int(y)],[op])[0]
    if story.decode(None,values,plan,reduce=label)!=answer:
        raise ValueError("Rejected training plan")
    return list(story.features(words)),[story.ACTIONS.index(a) for a in plan]


def dev():
    yield from (r for r in development.cases() if r[0]=="stories")
    # Held-out syntax and subjects. Change one event in each matched pair.
    rng = Random(1629)
    for i in range(60):
        a,b,c,d = rng.randint(8,15),rng.randint(8,16),rng.randint(2,6),rng.randint(2,6)
        for verb,sign in (("buys",1),("sells",-1)):
            if i%3==0:
                q = f"Ivy stores {a} trays, each with {b} candles. She {verb} {c} candles and gives away {d}. How many candles remain?"
                value = a*b+sign*c-d
            elif i%3==1:
                q = f"Rex owns {a*b} apples. He {verb} {c} cartons containing {d} apples each. How many does he have left?"
                value = a*b+sign*c*d
            else:
                q = f"Shelf number {d} holds {a*b} jars. Ed {verb} {c} jars and discards {b}. What is the final jar count?"
                value = a*b+sign*c-b
            yield "stories",q,str(value)
