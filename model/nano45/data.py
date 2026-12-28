"""Paired language supervision. No runtime quantity extraction."""
import random
from model.nano38 import prepare as p

WORDS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()


def lessons():
    rng = random.Random(4501)
    held = p.Filter(p.reserved(p.material.read(),p.natural.load()["articles"]))
    seen = set()
    pairs = []
    while len(pairs)<16384:
        kind = rng.randrange(8)
        a,b = rng.sample(range(2,21),2)
        high,low = max(a,b),min(a,b)
        word = rng.random()<.8
        def show(n):
            return WORDS[n] if word else str(n)
        x,y = show(high),show(low)
        place = rng.choice(["north","east","west","south"])
        label = rng.choice(["red","white","green","blue","gold","black","gray"])
        thing = rng.choice(["boxes","balls","bags","cones","crates","shirts","pencils","books"])
        suffix = rng.choice(["Reply with an integer only.","Give only the signed integer.",
                             "Answer with a number only.","Return one integer or UNKNOWN if information is missing."])
        if kind==0:
            prefix = f"The {label} team has {x} points. The {place} team has {y}."
            group = [(prefix+f" How many points does the {k} team have?",v)
                     for k,v in ((label,high),(place,low))]
        elif kind==1:
            group = [(f"At the {place} station the temperature is {x} degrees {k} zero. What is its signed value?",v)
                     for k,v in (("above",high),("below",-high))]
        elif kind==2:
            group = [(f"The {label} truck moves {x} meters {k}. Forward is positive. What is its signed displacement in meters?",v)
                     for k,v in (("backward",-high),("forward",high))]
        elif kind==3:
            group = [(f"The {place} depot has {x} {thing}. It {k} {y} {thing}. How many are left?",v)
                     for k,v in (("receives",high+low),("ships out",high-low))]
        elif kind==4:
            group = [(f"The {label} rectangle measures {n} meters in length. How many centimeters long is it?",v*100)
                     for n,v in ((x,high),(y,low))]
        elif kind==5:
            group = [(f"The {place} shop has {n} pairs of {label} shoes. How many individual shoes is that?",v*2)
                     for n,v in ((x,high),(y,low))]
        elif kind==6:
            group = [(f"We counted {n} {label} {thing}, not {m}. What was the actual count?",v)
                     for n,m,v in ((x,y,high),(y,x,low))]
        else:
            suffix = "Answer with an integer or UNKNOWN when the count cannot be determined."
            group = [(f"There are {x} {label} {thing} and {n} other {thing}. How many {thing} are there altogether?",v)
                     for n,v in ((y,high+low),("an unspecified number of","UNKNOWN"))]
        records = [(q+" "+suffix," "+str(v)) for q,v in group]
        if any(q in seen or held.matches(q) for q,_ in records):
            continue
        if records[0][1]==records[1][1]:
            raise ValueError("Counterfactual targets must differ")
        # Check both the numeric rendering and the inverse operations.
        if (word and (WORDS.index(x),WORDS.index(y))!=(high,low)) or (
                kind==3 and (group[0][1]-low!=high or group[1][1]+low!=high)):
            raise ValueError("Inconsistent quantities")
        seen.update(q for q,_ in records)
        pairs.extend(records)
    return pairs
