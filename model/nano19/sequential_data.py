"""Construct counterfactual operations and multi-hop retrieval with independent readback."""
from random import Random
import re

from model.nano11.lessons import rational
from model.nano11.sources import normal
from . import sequences

PEOPLE = "Mae Kay Lina Devin Rosa Leila Flynn Erin Mara Tara Kit Rei Sasha Luca Neal Cole Maya Ira Jo".split()
PLACES = "attic hall shed lounge porch store lab kitchen library lobby barn depot park pool studio".split()
ITEMS = "map book pen scarf hat ticket bag stone key radio mug tray drum kite ball".split()


def arithmetic(rng,dev):
    x = rng.randint(4,40)
    steps = []
    value = x
    for _ in range(rng.choice([1,2,2,3])):
        symbol = rng.choice(["+","-","*","/"])
        n = rng.randint(2,4) if symbol in "*/" else rng.randint(2,13)
        if symbol=="/" and value%n:
            symbol = "+"
        value = {"+":value+n,"-":value-n,"*":value*n,"/":value//n}[symbol]
        steps.append((symbol,n))
    change = rng.randint(2,12)
    opening = rng.choice(("Begin with","Starting at") if dev else ("Start with","Start at","Begin at"))
    separator = rng.choice((", then ",". ","; "))
    ending = rng.choice(("Report the final value.","What number remains?") if dev else
                        ("What is the final result?", "Give only the number.","Return the integer only."))
    wording = {"+":"increase by","-":"decrease by","*":"multiply by","/":"divide by"} if dev else {
        "+":"add","-":"subtract","*":"multiply by","/":"divide by"}
    fixed = [opening+" "+str(x)]
    for op,n in steps:
        if (op,n) in (("*",2),("*",3),("/",2)) and rng.random()<.6:
            fixed.append({("*",2):"double it",("*",3):"triple the result",("/",2):"halve it"}[op,n])
        else:
            fixed.append(wording[op]+" "+str(n))
    for last in ("+","-"):
        chunks = fixed+[wording[last]+" "+str(change)]
        prompt = separator.join(s.capitalize() if separator==". " else s for s in chunks)+". "+ending
        formula = str(x)
        for symbol,n in steps+[(last,change)]:
            formula = f"({formula} {symbol} {n})"
        result = rational(formula)
        record = sequences.read(prompt)
        if (result.denominator!=1 or record!=(x,steps+[(last,change)],str(result))
                or result!=(value+change if last=="+" else value-change)):
            raise ValueError("Arithmetic label or readback failed")
        yield prompt,str(result)


def links(rng,dev):
    # Two independent permutations. Changing one entity changes the composed answer.
    n = rng.randint(3,5)
    people = rng.sample(PEOPLE[-5:] if dev else PEOPLE[:-5],n)
    places = rng.sample(PLACES,n)
    items = rng.sample(ITEMS,n)
    facts = [f"{p} is in the {room}." for p,room in zip(people,places,strict=True)]
    facts.extend(f"The {r} contains a {thing}." for r,thing in zip(places,items,strict=True))
    rng.shuffle(facts)
    ask = rng.choice((True,False))
    for i in rng.sample(range(n),2):
        if ask:
            q = (f"Find the object in the room occupied by {people[i]}." if dev else
                 f"What object is in the same room as {people[i]}?")
            target = items[i]
        else:
            q = (f"Who is in the room containing the {items[i]}?" if dev else
                 f"Who shares a room with the {items[i]}?")
            target = people[i]
        text = " ".join(facts+[q,"Reply with one word."])
        rooms = dict(re.findall(r"(\w+) is in the (\w+)\.",text))
        contents = dict(re.findall(r"The (\w+) contains a (\w+)\.",text))
        if len(rooms)!=n or len(contents)!=n:
            raise ValueError("Incomplete chain")
        matched = [(p,contents[r]) for p,r in rooms.items()
                   if (p if ask else contents[r]) in q.replace("?", "").rstrip(".").split()]
        if len(matched)!=1 or matched[0][int(ask)]!=target:
            raise ValueError("Ambiguous or incorrect link")
        yield text,target


def pairs(factory,held,seed,count,dev):
    rng = Random(seed)
    seen = set()
    rows = []
    for _ in range(5*count):
        pair = list(factory(rng,dev))
        forms = {normal(q) for q,_ in pair}
        if len(pair)!=2 or len(forms)!=2 or len({a for _,a in pair})!=2:
            raise ValueError("Not an answer-changing pair")
        if forms&seen or any(held.matches(q) for q in forms):
            continue
        seen.update(forms)
        rows.extend(pair)
        if len(rows)==count:
            return rows
    raise ValueError("Not enough complete contrasts")
