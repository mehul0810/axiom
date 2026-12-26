"""Fit supervised lexical role distributions on independently checked scenes."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import permutations
import json
from random import Random
import re

from model.nano11.prepare import Screen
from model.nano11.sources import normal
from model.nano15 import bridges, links
from . import relations

SEED = 1609
QUOTAS = dict(order=4096, state=3072, reading=3072)
# The renderer knows the desired ordering and the verifier sees only printed words.
_SCALES = (
    ("is taller than", "is shorter than", "tallest", "shortest"),
    ("is older than", "is younger than", "oldest", "youngest"),
    ("was born before", "was born after", "oldest", "youngest"),
    ("is heavier than", "is lighter than", "heaviest", "lightest"),
    ("is larger than", "is smaller than", "largest", "smallest"),
    ("is faster than", "is slower than", "fastest", "slowest"),
    ("is richer than", "is poorer than", "richest", "poorest"),
    ("ranks higher than", "ranks lower than", "highest", "lowest"),
    ("scored more than", "scored less than", "most", "least"),
    ("is brighter than", "is dimmer than", "brightest", "dimmest"),
    ("is wider than", "is narrower than", "widest", "narrowest"),
    ("is warmer than", "is colder than", "warmest", "coldest"),
    ("is quicker than", "is slower than", "quickest", "slowest"),
    ("is bigger than", "is smaller than", "biggest", "smallest"),
    ("stands in front of", "stands behind", "front", "back"),
    ("is stronger than", "is weaker than", "strongest", "weakest"),
    ("finished ahead of", "finished behind", "first", "last"),
    ("arrived before", "arrived after", "first", "last"),
    ("arrived earlier than", "arrived later than", "earliest", "latest"),
    ("stands to the left of", "stands to the right of", "leftmost", "rightmost"),
)
_REVERSED = set("shorter younger lighter smaller slower poorer lower weaker behind after later right less dimmer narrower colder".split())
_BOTTOM = set("shortest youngest lightest smallest slowest poorest lowest weakest last latest rightmost least dimmest narrowest coldest back".split())


def _check_order(prompt):
    facts, question = links._split(prompt)
    pairs = []
    scales = set(_SCALES)
    for clause in facts:
        a, *phrase, b = clause.split()
        scales = {scale for scale in scales if " ".join(phrase) in scale[:2]}
        if not scales or a == b or a not in links.PEOPLE or b not in links.PEOPLE:
            raise ValueError("Unsupported order")
        pairs.append((b, a) if _REVERSED.intersection(phrase) else (a, b))
    people = sorted({w for pair in pairs for w in pair})
    if not 3 <= len(people) <= 5 or len(pairs) != len(people)-1:
        raise ValueError("Invalid chain length")
    order, = (p for p in permutations(people) if all(p.index(a) < p.index(b) for a, b in pairs))
    role = "second" if "second" in question.split() else question.split()[-1]
    if role not in ("middle","second","won") and not any(role in scale[2:] for scale in scales):
        raise ValueError("Unknown ranking criterion")
    return order[{"second": 1, "middle": len(order)//2}.get(role, -1 if role in _BOTTOM else 0)]


def _order(rng):
    render = links._layout(rng)
    people = rng.sample(links.PEOPLE, rng.choice([3, 4, 5]))
    high, low, top, bottom = rng.choice(_SCALES)
    axis = {"earliest":"first", "front":"first", "quickest":"fastest",
            "biggest":"largest", "most":"highest"}.get(top, top)
    facts = []
    labels = []
    for a, b in zip(people, people[1:]):
        flip = rng.randrange(2)
        left, phrase, right = (b, low, a) if flip else (a, high, b)
        facts.append(f"{left} {phrase} {right}")
        # Annotate words that distinguish the two edge orientations.
        shared = set(high.split()) & set(low.split())
        word = max((w for w in phrase.split() if w not in shared), key=len)
        # The previous token distinguishes birth order from a race.
        cue = "born " + word if "born" in phrase else word
        labels.append(("edge", cue, axis + ("/low" if flip else "/high")))
    rng.shuffle(facts)
    rank = [("high", top, 0), ("low", bottom, -1)]
    if rng.randrange(2) and top in ("first", "earliest", "highest", "leftmost"):
        rank[rng.randrange(2)] = ("second", "second", 1)
    elif rng.randrange(2) and len(people) % 2:
        rank[rng.randrange(2)] = ("middle", "middle", len(people)//2)
    for role, marker, idx in rank:
        if marker == "middle":
            question = "Who is in the middle"
        elif top == "first" and marker == "first" and "finished" in high and rng.randrange(2):
            question = "Who won"
            marker = "won"
        elif top in ("first", "earliest"):
            question = "Who came " + marker
        elif top == "front":
            question = "Who is at the " + marker
        elif top == "most":
            question = "Who scored the " + marker
        elif top == "highest":
            question = "Who ranks " + marker
        elif marker == "second":
            question = "Who is second from the left"
        else:
            question = "Who is the " + marker
        prompt = render(facts, question)
        if _check_order(prompt) != people[idx]:
            raise ValueError("Invalid order")
        tag = ("*" if role in ("middle","second") else axis) + "/" + role
        yield prompt, people[idx], labels + [("rank", marker, tag)]


_TAKE = ("has", "holds", "carries", "owns", "takes", "gets", "receives", "keeps",
         "starts with", "begins with", "is carrying", "is holding", "had", "held")
_MOVES = ("gives", "passes", "hands", "sends", "gave", "passed", "handed", "sent")
_SWAPS = ("swap", "trade", "exchange", "switch", "swapped", "traded", "exchanged")


def _check_state(prompt):
    facts, question = links._split(prompt)
    owner = {}
    for fact in facts:
        a, word, *rest = fact.split(", ")[-1].split()
        if word == "and":
            b = rest[0]
            if a == b or rest[1] not in _SWAPS or a not in owner.values() or b not in owner.values():
                raise ValueError("Empty exchange")
            owner = {k: {a:b,b:a}.get(v,v) for k,v in owner.items()}
        elif "to" in rest:
            what, _, b = rest[-3:]
            if what in ("it", "item", "object"):
                what, = [obj for obj, person in owner.items() if person == a]
            if word not in _MOVES or owner.get(what) != a or b in owner.values():
                raise ValueError("Impossible handoff")
            owner[what] = b
        else:
            if (" ".join([word, *rest[:-2]]) not in _TAKE or rest[-1] not in links.ITEMS
                    or a in owner.values() or rest[-1] in owner):
                raise ValueError("Invalid inventory")
            owner[rest[-1]] = a
    if question.startswith("Who"):
        return owner[question.split()[-1]]
    item, = [k for k,v in owner.items() if v in question.split()]
    return item


def _state(rng):
    render = links._layout(rng)
    people = rng.sample(links.PEOPLE, 6)
    held = dict(zip(people, rng.sample(links.ITEMS, 3)))
    facts, labels = [], []
    for person, item in held.items():
        verb = rng.choice(_TAKE)
        facts.append(f"{person} {verb} the {item}")
        labels.append(("event", verb.replace("is ", "").split()[0], "take"))
    rng.shuffle(facts)
    a = people[0]
    for i in range(rng.choice([2, 3])):
        if rng.randrange(2):
            b = rng.choice([x for x in held if x != a])
            verb = rng.choice(_SWAPS)
            facts.append(f"{a} and {b} {verb} items")
            held[a], held[b] = held[b], held[a]
            labels.append(("event", verb, "swap"))
        else:
            b = people[3+i]
            verb = rng.choice(_MOVES)
            words = ["the "+held[a], "the item", "the object"]
            if facts[-1].endswith(" to "+a):
                words.append("it")
            obj = rng.choice(words)
            if obj != "the "+held[a]:
                labels.append(("reference", obj.split()[-1], "implicit"))
            facts.append(f"{a} {verb} {obj} to {b}")
            held[b] = held.pop(a)
            labels.append(("event", verb, "pass"))
        a = b
    # Discourse markers are uninformative for role selection.
    for idx in range(3, len(facts)):
        if rng.randrange(2):
            marker = rng.choice(("Then", "Next", "Finally" if idx == len(facts)-1 else "Now"))
            facts[idx] = f"{marker}, {facts[idx]}"
            labels.append(("field", marker, "skip"))
    who = rng.randrange(2)
    for person in (a, rng.choice([x for x in held if x != a])):
        question = f"Who now has the {held[person]}" if who else f"What does {person} hold now"
        prompt = render(facts, question)
        answer = person if who else held[person]
        if _check_state(prompt) != answer:
            raise ValueError("Invalid inventory")
        yield prompt, answer, labels


def _reading(pair, scenes):
    # The existing generators reparse the printed facts and trace the unique
    # path in either direction. Retain field roles instead of only the answer.
    values = {w for fields, _, _ in scenes for vocab in fields for w in vocab}
    for prompt, answer, _ in pair:
        facts, question = links._split(prompt)
        labels = [("query", question.split()[0], "ask")]
        for clause in re.split(", while |[.]", ".".join(facts)):
            words = relations._WORD.findall(clause)
            if sum(w in values for w in words) != 2:
                raise ValueError("Ambiguous field alignment")
            labels.extend(("field", w, "slot" if w in values else "skip") for w in words)
        yield prompt, answer, labels


def dev():
    """Unseen names and paraphrases, never used for fitting."""
    for names in ("Esra Zain Yuki", "Hal Juno Pax", "Olga Emilie Jon", "Dean Ariana Quincy"):
        a,b,c = names.split()
        for kind, facts, left, right in (
            ("order", f"{c} grew shorter than {b}. {a} grew taller than {b}.",
             ("Which child is tallest", a), ("Which child is shortest", c)),
            ("order", f"{a} checked in before {b}. {c} checked in after {b}.",
             ("Who checked in first", a), ("Who checked in last", c)),
            ("state", f"{a} holds a shell. {b} holds a leaf. {a} and {b} trade things. {b} hands the shell to {c}.",
             ("Who holds the shell now", c), ("Which thing does "+a+" hold", "leaf")),
            ("reading", f"{a} joined team Indigo. Team Indigo wears purple. {b} joined team Hazel. Team Hazel wears white.",
             (f"What color does {a} wear", "purple"), (f"Who wears white", b)),
        ):
            for q, answer in (left, right):
                yield kind, facts+" "+q+"? Reply briefly.", answer


def fit(screen, familiar, quotas=QUOTAS):
    banned = Screen(normal(q) for _,q,_ in dev())
    seen = set(familiar)
    rng = Random(SEED)
    tags = defaultdict(lambda: defaultdict(Counter))
    rows, rejected = Counter(), Counter()
    source = sha256()
    readings = [links.groups("reading", SEED+1), bridges.groups(SEED+2)]
    for kind, goal in quotas.items():
        for i in range(goal*3):
            if rows[kind] == goal:
                break
            if kind == "reading":
                pair = _reading(next(readings[i%2]), (links._ROUTES, bridges._SCENES)[i%2])
            else:
                pair = {"order":_order,"state":_state}[kind](rng)
            left, right = pair
            keys = {normal(row[0]) for row in (left,right)}
            if len(keys) != 2 or left[1] == right[1]:
                raise ValueError("Unchanged pair")
            check = keys | {normal(row[1]) for row in (left, right)}
            if keys & seen or any(screen.matches(k) or banned.matches(k) for k in check):
                rejected[kind] += 2
                continue
            seen.update(keys)
            for prompt, answer, labels in (left, right):
                rows[kind] += 1
                source.update(json.dumps([prompt, answer, sorted(labels)]).encode()+b"\n")
                for table, word, role in labels:
                    tags[table][word.casefold()][role] += 1
                # Count counter-evidence from all other printed contexts.
                # "of" in "ahead of" must not turn every "of" into a comparison.
                facts, _ = links._split(prompt)
                for table in (("edge", "event") if kind=="state" else ("edge",)):
                    tagged = {w.split()[-1] for t,w,_ in labels if t == table}
                    for word in set(relations._WORD.findall(" ".join(facts))) - tagged:
                        tags[table][word.casefold()]["skip"] += 1
                for instruction in links.REQUESTS:
                    if instruction and instruction in prompt:
                        for word in relations._WORD.findall(instruction):
                            tags["field"][word.casefold()]["skip"] += 1
    if rows != quotas:
        raise ValueError("Not enough verified scenes")
    weights = {}
    for table, words in tags.items():
        weights[table] = {}
        for word, counts in words.items():
            label, support = max(counts.items(), key=lambda kv:(kv[1],kv[0]))
            if label != "skip" or table == "field":
                weights[table][word] = [label, support, sum(counts.values())]
    weights["training"] = dict(seed=SEED, rows=rows, rejected=rejected, sha256=source.hexdigest())
    return weights


def main():
    from .prepare import RUN, screen
    weights = fit(*screen())
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN/"relations.json").open("x") as stream:
        json.dump(weights, stream, sort_keys=True)
    print(weights["training"])


if __name__ == "__main__":
    main()
