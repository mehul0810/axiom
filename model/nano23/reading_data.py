"""Original paired fact sheets. Re-read every target using a separate oracle."""
import json
from random import Random
import re

_PEOPLE = ("Amal Ava Ada Ash Ben Bo Cleo Cora Dev Dina Dot Ezra Eli Fin Gray Hal "
           "Ian Ivan Jan Jill Jo Jules Kay Kim Leo Luz Marc Max Mimi Nari Neal Noel "
           "Owen Pat Paz Ren Reed Remy Rue Sakai Sam Sid Sky Tia Tim Theo Una Vik Wes Zoe").split()
# Both members apply to the same boundary. Every generated comparison
# includes an observation exactly on the boundary.
_LIMITS = (
    ("at least", "more than"), ("at most", "fewer than"),
    ("no fewer than", "over"), ("no more than", "under"),
    ("or above", "above"), ("or below", "below"),
    ("at most", "less than"), ("or more", "greater than"),
    ("or fewer", "strictly below"), ("or less", "strictly above"),
)
_RANK = (("most", "fewest"), ("highest", "lowest"), ("largest", "smallest"),
         ("second highest", "second lowest"), ("second most", "second fewest"),
         ("greatest", "least"), ("top", "bottom"))
_STATS = (("total", "highest"), ("lowest", "highest"),
          ("combined", "lowest"), ("maximum", "minimum"))
_SORTS = (("by decreasing score","by increasing score"), ("from high to low","from low to high"),
          ("highest first","lowest first"), ("from most to fewest","from fewest to most"))
_UNITS = ("votes", "points", "tickets", "stamps", "badges", "tokens", "cards")
_RELATIONS = (("taller","shorter"), ("older","younger"), ("faster","slower"),
              ("heavier","lighter"), ("higher","lower"), ("longer","shorter"))
_FORMATS = ("as a JSON array", "separated by commas", "one per line", "separated by commas and spaces")
_PREDICATES = {
    "at least": (0,1), "no fewer than": (0,1), "or above": (0,1), "or more": (0,1),
    "at most": (-1,0), "no more than": (-1,0), "or below": (-1,0),
    "or fewer": (-1,0), "or less": (-1,0),
    "more than": (1,), "over": (1,), "above": (1,), "greater than": (1,), "strictly above": (1,),
    "fewer than": (-1,), "under": (-1,), "below": (-1,), "less than": (-1,), "strictly below": (-1,),
}
_HIGH = ("most", "highest", "largest", "greatest", "top")
_LOW = ("fewest", "lowest", "smallest", "least", "bottom")


def _answer(kind, prompt):
    facts, query = prompt.split(". ", 1)
    if kind == "relations":
        # Resolve exactly one source or sink, independent of sentence order.
        links = re.findall(r"(\w+) is (\w+) than (\w+)", facts)
        word = re.fullmatch(r"Who is the (\w+)\? Return only the name\.", query)[1]
        if len(links) != 3:
            raise ValueError("Missing relation")
        order = []
        for a, r, b in links:
            if not any(r in p and word in [v[:-2]+"est" for v in p] for p in _RELATIONS):
                raise ValueError("Unrelated comparisons")
            order.append((a,b) if word == r[:-2]+"est" else (b,a))
        winner, = set(a for a,b in order) - set(b for a,b in order)
        return winner
    parts = re.findall(r"([A-Za-z]+) (?:has|earned|collected) (\d+) ([a-z]+)", facts)
    unit, = {u for _,_,u in parts}
    values = {name:int(v) for name,v,_ in parts}
    if len(values) != 5 or len(set(values.values())) != 5:
        raise ValueError("Ambiguous sheet")
    if kind == "order":
        order, = re.fullmatch(r"List the names (.+?) as a JSON array\.", query).groups()
        if order not in {w for pair in _SORTS for w in pair}:
            raise ValueError("Missing direction")
        reverse = order in {x for x,y in _SORTS}
        return json.dumps(sorted(values,key=values.get,reverse=reverse),separators=(",",":"))
    if kind == "summary":
        label, = re.fullmatch(r"What is the (\w+) "+unit[:-1]+r" count\? Number only\.",query).groups()
        if label in ("minimum","lowest"):
            return str(min(values.values()))
        if label in ("maximum","highest"):
            return str(max(values.values()))
        if label in ("total","combined"):
            return str(sum(values.values()))
        raise ValueError("Missing quantity")
    if kind == "rank":
        token = re.fullmatch(r"Who has the (.+?)\? Name only\.", query)[1]
        suffix = f" {unit}" if token.endswith(f" {unit}") else f" {unit[:-1]} count"
        if not token.endswith(suffix):
            raise ValueError("Wrong subject")
        degree = token.removesuffix(suffix).removeprefix("second ")
        if degree not in _HIGH+_LOW:
            raise ValueError("Unknown rank")
        place = int(token.startswith("second "))
        return sorted(values, key=values.get, reverse=degree in _HIGH)[place]
    clause, style = query.split(" "+unit,1)
    n, = re.findall(r"\d+", clause)
    predicate = re.sub(r"\d+", "", clause.split(" with ")[1]).strip()
    chosen = [k for k,v in values.items() if ((v>int(n))-(v<int(n))) in _PREDICATES[predicate]]
    if not any(v == int(n) for v in values.values()):
        raise ValueError("Missing boundary")
    if kind == "count":
        return str(len(chosen))
    if kind != "filter":
        raise ValueError("Unknown question")
    if "alphabetical" in style:
        chosen.sort()
    if "JSON" in style:
        return json.dumps(chosen,separators=(",",":"))
    return ("\n" if "per line" in style else ", " if "spaces" in style else ",").join(chosen)


def verify(family, q, a):
    try:
        expected = _answer(family, q)
    except (IndexError, TypeError, KeyError) as exc:
        raise ValueError("Unrecognized instruction") from exc
    if expected != a:
        raise ValueError("Incorrect answer")


def _pair(rng, i, kind):
    names = rng.sample(_PEOPLE,5)
    if kind == "relations":
        large, small = _RELATIONS[i%len(_RELATIONS)]
        links = []
        for a,b in zip(names[:3],names[1:4]):
            links.append(f"{a} is {large} than {b}" if rng.randrange(2) else f"{b} is {small} than {a}")
        rng.shuffle(links)
        for adj, answer in ((large,names[0]),(small,names[3])):
            yield "; ".join(links) + f". Who is the {adj[:-2]}est? Return only the name.", answer
        return
    unit = "points" if kind=="order" else rng.choice(_UNITS)
    values = rng.sample(range(2,90),5)
    verb = "has" if unit != "points" else rng.choice(["earned","has"])
    delimiter = rng.choice((", ", "; "))
    facts = delimiter.join(f"{k} {verb} {n} {unit}" for k,n in zip(names,values,strict=True))
    if kind=="order":
        for j,direction in enumerate(_SORTS[i%len(_SORTS)]):
            ranked = [names[values.index(v)] for v in sorted(values,reverse=not j)]
            yield facts+f". List the names {direction} as a JSON array.", json.dumps(ranked).replace(", ",",")
        return
    if kind=="summary":
        ordered = sorted(values)
        for label in _STATS[i%len(_STATS)]:
            answer = 0
            if label in ("total","combined"):
                for n in values:
                    answer += n
            else:
                answer = ordered[-1 if label in ("highest","maximum") else 0]
            yield facts+f". What is the {label} {unit[:-1]} count? Number only.", str(answer)
        return
    if kind == "rank":
        for index,rank in enumerate(_RANK[i%len(_RANK)]):
            use_count = rank.split()[-1] not in ("most","fewest")
            label = unit[:-1]+" count" if use_count else unit
            test = min if index else max
            pool = values.copy()
            if rank.startswith("second "):
                pool.remove(test(pool))
            yield facts+f". Who has the {rank} {label}? Name only.", names[values.index(test(pool))]
        return
    cutoff = sorted(values)[rng.choice((1,2,3))]
    style = rng.choice(_FORMATS)
    alpha = rng.randrange(2)
    order = "in alphabetical order" if alpha else "in the order given"
    for predicate in _LIMITS[i%len(_LIMITS)]:
        test = f"{cutoff} {predicate}" if predicate.startswith("or ") else f"{predicate} {cutoff}"
        prompt = facts+". "+("Count the people" if kind=="count" else "List the names")
        prompt += f" with {test} {unit}"
        def keep(n):
            if predicate.startswith("or "):
                return n >= cutoff if predicate in ("or more","or above") else n <= cutoff
            if predicate in ("no fewer than","at least"):
                return n >= cutoff
            if predicate in ("no more than","at most"):
                return n <= cutoff
            return n > cutoff if predicate in ("more than","over","above","greater than","strictly above") else n < cutoff
        selected = [name for name,value in zip(names,values,strict=True) if keep(value)]
        if kind == "count":
            yield prompt+". Number only.", str(len(selected))
        else:
            if alpha:
                selected = sorted(selected)
            output = (json.dumps(selected).replace(", ",",") if style == _FORMATS[0]
                      else dict(zip(_FORMATS[1:],(",", "\n",", "),strict=True))[style].join(selected))
            yield prompt+f" {order}, {style}.", output


def training():
    rng = Random(23803)
    rows = []
    for kind in ("rank","relations","filter","count","summary","order"):
        for i in range(180):
            pair = list(_pair(rng,i,kind))
            if len(pair)!=2 or pair[0][1] == pair[1][1]:
                raise ValueError("Contrast has no effect")
            for q,a in pair:
                verify(kind,q,a)
                rows.append((kind,q,a))
    return rows
