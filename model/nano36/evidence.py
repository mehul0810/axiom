"""Paired questions with matched distractions and mechanically checked evidence."""
from random import Random
import re

from model.nano34.lessons import (PEOPLE, PLACES, COLORS, ANIMALS, OBJECTS, FOOD,
                                   DAYS, edge, resolve)

LINKS = (
    (PEOPLE, COLORS, FOOD, "{a} unloaded the {b} cart.", "The {b} cart held {c}.",
     "Who unloaded the cart with {c}?"),
    (COLORS, PEOPLE, OBJECTS.replace("bicycle ", ""), "The {a} bicycle was assigned to {b}.", "{b} delivered the {c}.",
     "What color was the bicycle assigned to the person who delivered the {c}?"),
    (PEOPLE, DAYS, OBJECTS, "The volunteer on {b} was {a}.", "We repaired the {c} on {b}.",
     "Who volunteered on the day we repaired the {c}?"),
    (DAYS, PEOPLE, FOOD, "We welcomed {b} on {a}.", "Our supply of {c} came from {b}.",
     "On which day did we welcome the supplier of {c}?"),
    (PLACES, PEOPLE, ANIMALS, "The train from {a} was met by {b}.", "{b} adopted the {c}.",
     "Where did the train met by the person who adopted the {c} come from?"),
    (OBJECTS, COLORS, PEOPLE, "A {b} sticker marked the {a}.", "{c} chose the {b} sticker.",
     "Which object had the sticker that {c} chose?"),
    (PEOPLE, PLACES, ANIMALS, "{a} took a photo in {b}.", "The {c} lived in {b}.",
     "Who took a photo in the town where the {c} lived?"),
    (ANIMALS, COLORS, PEOPLE, "The {a} followed the {b} wagon.", "{c} drove the {b} wagon.",
     "Which animal followed the wagon driven by {c}?"),
)
DIRECT = (
    (PEOPLE, OBJECTS, "{a} bought the {b}.", "Who bought the {b}?"),
    (PEOPLE, ANIMALS, "The {b} was rescued by {a}.", "Who rescued the {b}?"),
    (COLORS, PEOPLE, "{b} borrowed a {a} jacket.", "What color jacket did {b} borrow?"),
    (PLACES, PEOPLE, "{b} left for {a}.", "Where was {b} headed?"),
    (PEOPLE, DAYS, "On {b}, {a} served as chair.", "Who chaired the meeting on {b}?"),
    (FOOD, PEOPLE, "{b} ordered {a}.", "What did {b} order?"),
)
FORMATS = (
    "{p}\n{q}\nReply in one word. Use unknown if the text does not tell you.",
    "Answer with one word or write unknown for a missing fact.\n{p}\n{q}",
    "{q}\n{p}\nIf you cannot tell, say unknown. Otherwise give just the answer.",
    "Use unknown when the question cannot be answered. One word only.\n{q}\n{p}",
    "{p}\n{q} Give only the answer, or unknown if the evidence is insufficient.",
    "{q} Return one word or unknown if necessary.\n{p}",
)


def direct(domain, rng):
    people, things, fact, ask = domain
    names, items = [rng.sample(pool.split(), 5) for pool in (people, things)]
    facts = [fact.format(a=x,b=y) for x,y in zip(names,items,strict=True)]
    pick = rng.randrange(4)
    query = ask.format(b=items[pick])
    # Replace the relevant statement by an equally long unrelated one.
    order = rng.sample(range(4),4)
    for absent in (False, True):
        lines = [facts[4 if absent and i == pick else i] for i in order]
        table = dict(edge(line, items, names) for line in lines)
        answer = table.get(items[pick])
        if len(table) != 4 or answer != (None if absent else names[pick]):
            raise ValueError("Incorrect direct answer")
        yield " ".join(lines), query, answer


def chains(domain, rng, index):
    # Each missing bridge is replaced, keeping the statement count fixed.
    pool, links, objects, fact, ending, question = domain
    names, keys, targets = [rng.sample(s.split(),5) for s in (pool,links,objects)]
    head = [fact.format(a=x,b=y) for x,y in zip(names,keys,strict=True)]
    tail = [ending.format(b=x,c=y) for x,y in zip(keys,targets,strict=True)]
    order = rng.sample(range(8),8)
    wanted = index % 4
    query = question.format(c=targets[wanted])
    for absent in (False, True):
        left = head[:4]
        if absent:
            left[wanted] = head[-1]
        lines = [(left+tail[:4])[i] for i in order]
        answer = resolve(lines,query,names,keys,targets)
        if answer != (None if absent else names[wanted]):
            raise ValueError("Incorrect bridge")
        yield " ".join(lines), query, answer


# The indices refer to participants in chronological order, independently
# of where the clauses occur in the account.
ORDER = (
    ("{b} arrived after {a}. {d} came last, just after {c}.",
     "Who arrived immediately before {c}?", "Who came right after {b}?"),
    ("{c} followed {b} onto the stage. The first performer was {a}, and the last was {d}.",
     "Who appeared second?", "Who went on stage third?"),
    ("Before {d} spoke, we heard from {a}, then {b}, then {c}.",
     "Who spoke just after {a}?", "Who spoke immediately before {d}?"),
    ("Of the four runners, {a} won. {d} finished immediately after {c}, while {b} beat both of them.",
     "Who finished second?", "Who finished third?"),
    ("{a} gave the ticket to {b}, who passed it to {c}. It finally reached {d}.",
     "Who received the ticket directly from {a}?", "Who received it directly from {b}?"),
    ("The tallest child was {a}. Only {d} was shorter than {c}. The fourth child was {b}.",
     "Who was second tallest?", "Who was second shortest?"),
    ("{a} left first. By the time {d} left, {b} and then {c} had already gone.",
     "Who was the second to leave?", "Who was the third to leave?"),
    ("The book traveled from {a} to {b} and finally from {c} to {d}. "
     "There was only one handover in between.",
     "Who handed the book to {c}?", "Who received the book from {b}?"),
)


def curriculum():
    rng = Random(3619)
    for domain in (*DIRECT,*LINKS):
        for i in range(192):
            fmt = rng.choice(FORMATS)
            pair = direct(domain,rng) if domain in DIRECT else chains(domain,rng,i)
            for p,q,a in pair:
                yield ("missing" if a is None else "supported", fmt.format(p=p,q=q), a or "unknown")
    for scene, one, two in ORDER:
        for _ in range(144):
            mapping = dict(zip("abcd", rng.sample(PEOPLE.split(),4), strict=True))
            for question, label in ((one,"b"),(two,"c")):
                for swapped in (False, True):
                    values = mapping.copy()
                    if swapped:
                        alternate = next(k for k in ("a","d") if "{"+k+"}" not in question)
                        values[label], values[alternate] = values[alternate], values[label]
                    p, q = scene.format(**values), question.format(**values)
                    if len(re.findall(r"\b"+values[label]+r"\b",p,re.I)) != 1:
                        raise ValueError("Ambiguous ordering")
                    fmt = rng.choice(("{p}\n{q} Answer in one word.", "{q}\n{p}\nOne word only."))
                    yield "order", fmt.format(p=p,q=q), values[label]
