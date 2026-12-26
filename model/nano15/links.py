"""Counterfactual lessons in transitive order, object tracking and linked facts."""
from collections import defaultdict
from random import Random
import re

from model.nano12.spans import WORD


PEOPLE = """Adil Alva Alba Ana Anya Bela Blake Blaise Bruno Carmen Cara Cora Cyrus
Dani Deepa Devi Devon Elif Ella Elio Emil Esme Eva Fiona Finn Fran Gael Hana Hari
Hugo Imani Ivan Jan Jess Jia Jules Kavi Kian Kira Lara Leo Leon Levi Lina Luca Luis
Luna Maya Milo Mira Mo Mona Nadia Nia Nico Nina Noor Nora Ola Omar Paz Pia Quinn
Raj Remy Rhea Rio Rosa Sam Sara Sasha Seb Suki Tara Theo Uma Vera Vik Zara Zuri""".split()
ITEMS = "book scarf key map pen ring bell hat brush mug torch ball watch coin pin bag badge kite".split()
REQUESTS = ("", "", "Answer only.", "Reply in one word.", "Just the answer.",
            "Return a single word.", "Give only the answer.", "One word, please.")


def _layout(rng):
    instruction = rng.choice(REQUESTS)
    sep = rng.choice([" ", " ", " ", "\n"])
    before = rng.choice([True, False])

    def render(facts, question):
        lines = [fact+"." for fact in facts]+[question+"?"]
        if instruction:
            lines.insert(0 if before else len(lines), instruction)
        return sep.join(lines)

    return render


def _split(prompt):
    text = prompt.replace("\n"," ")
    for rule in REQUESTS:
        if rule and text.startswith(rule+" "):
            text = text[len(rule)+1:]
            break
        if rule and text.endswith(" "+rule):
            text = text[:-len(rule)-1]
            break
    if not text.endswith("?"):
        raise ValueError("Missing question")
    *facts,question = text[:-1].split(". ")
    return facts,question


# Each axis points from the first requested extreme to the second.
_ORDER = (
    (("is taller than","is shorter than"), ("stands taller than","stands shorter than"),
     ("Who is tallest","Who is shortest"), ("Who is the tallest","Who is the shortest")),
    (("is older than","is younger than"), ("was born before","was born after"),
     ("Who is the oldest","Who is the youngest"), ("Who is oldest","Who is youngest")),
    (("finished before","finished after"), ("finished ahead of","finished behind"),
     ("Who finished first","Who finished last"), ("Who won the race","Who came last")),
    (("arrived before","arrived after"), ("came earlier than","came later than"),
     ("Who arrived earliest","Who arrived latest"), ("Who came first","Who came last")),
    (("is faster than","is slower than"), ("runs faster than","runs slower than"),
     ("Who runs fastest","Who runs slowest"), ("Who is the fastest","Who is the slowest")),
    (("scored more than","scored less than"), ("scored higher than","scored lower than"),
     ("Who scored the most","Who scored the least"), ("Who had the highest score","Who had the lowest score")),
    (("is ahead of","is behind"), ("stands in front of","stands behind"),
     ("Who is first in line","Who is last in line"), ("Who is at the front","Who is at the back")),
)


def _order(rng,render):
    axis = rng.choice(_ORDER)
    n = rng.choice([3,3,4,4,5])
    names = rng.sample(PEOPLE,n)
    links = []
    for i in range(n-1):
        reverse = rng.randrange(2)
        links.append((i+reverse,rng.choice(axis[:2])[reverse],i+1-reverse))
    if n==3 and rng.random()<.35:
        rel = rng.choice(axis[:2])
        flip = rng.randrange(2)
        links = [(1,rel[flip],2-2*flip,rel[1-flip],2*flip)]
    rng.shuffle(links)
    questions = rng.choice(axis[2:])
    first = rng.randrange(2)
    for side in (first,1-first):
        facts = []
        for i,rel,j,*extra in links:
            fact = f"{names[i]} {rel} {names[j]}"
            if extra:
                other,k = extra
                fact += f" but {other} {names[k]}"
            facts.append(fact)
        yield render(facts,questions[side]),names[-1 if side else 0]


# Read the words in each clause, then find the unique topological order.
# This does not rely on the chosen axis index, orientation or shuffled edges.
_LOWER = {"shorter","younger","after","behind","later","slower","less","lower"}
_LAST = {"shortest","youngest","last","latest","slowest","least","lowest","back"}


def _solve_order(facts,question):
    axes = [axis for axis in _ORDER if question in axis[2]+axis[3]]
    edges = set()
    for fact in facts:
        name,rest = fact.split(" ",1)
        for clause in rest.split(" but "):
            relation,other = clause.rsplit(" ",1)
            axes = [axis for axis in axes if relation in axis[0]+axis[1]]
            if not axes or name not in PEOPLE or other not in PEOPLE or name==other:
                raise ValueError("Invalid comparison")
            edge = (other,name) if _LOWER.intersection(relation.split()) else (name,other)
            if edge in edges:
                raise ValueError("Repeated edge")
            edges.add(edge)
    nodes = {node for edge in edges for node in edge}
    if len(nodes)<3 or len(edges)!=len(nodes)-1:
        raise ValueError("Incomplete chain")
    ranking = []
    while nodes:
        starts = nodes-{b for a,b in edges if a in nodes}
        if len(starts)!=1:
            raise ValueError("Ambiguous or cyclic order")
        ranking.extend(starts)
        nodes -= starts
    return ranking[-1 if _LAST.intersection(question.split()) else 0]


_HAS = ("has","holds","starts with","is carrying")
_SWAP = ("swap items","trade objects","exchange what they hold","swap what they are carrying")
_PASS = ("passes the item to","hands the object to","gives the item to")
_WHO = ("Who now has the","Who ends up with the","Who is holding the")
_WHAT = ("What does {} have now","What is {} holding at the end","What item does {} end up with")


def _state(rng,render):
    n = rng.choice([2,3,3,4])
    names = rng.sample(PEOPLE,n+2)
    initial = rng.sample(ITEMS,n)
    held = dict(zip(names[:n],initial,strict=True))
    facts = [f"{name} {rng.choice(_HAS)} the {item}" for name,item in held.items()]
    rng.shuffle(facts)
    if rng.random()<.48:
        # Two interleaved transfers, sometimes followed by a third.
        transfers = [(names[0],names[n]), (names[1],names[n+1])]
        if rng.randrange(2):
            transfers.append((names[n+1],names[0]))
        for a,b in transfers:
            facts.append(f"{a} {rng.choice(_PASS)} {b}")
            held[b] = held.pop(a)
    else:
        for a,b in zip(names[:n-1],names[1:n]):
            facts.append(f"{a} and {b} {rng.choice(_SWAP)}")
            held[a],held[b] = held[b],held[a]
    changed = [k for k,v in held.items() if k not in names[:n] or v!=initial[names.index(k)]]
    people = rng.choice([True,False])
    ask = rng.choice(_WHO if people else _WHAT)
    for name in rng.sample(changed,2):
        if people:
            yield render(facts,ask+" "+held[name]),name
        else:
            yield render(facts,ask.format(name)),held[name]


def _solve_state(facts,question):
    # Replay the printed events by item, independently of the renderer's inventory.
    owner = {}
    moved = set()
    for fact in facts:
        actor,rest = fact.split(" ",1)
        if actor not in PEOPLE:
            raise ValueError("Unknown owner")
        if rest.startswith("and "):
            _,other,swap = rest.split(" ",2)
            if swap not in _SWAP or other==actor or {actor,other}-set(owner.values()):
                raise ValueError("Invalid exchange")
            changes = {actor:other,other:actor}
        elif " to " in rest:
            action,other = rest.rsplit(" ",1)
            if (action not in _PASS or other not in PEOPLE or other in owner.values()
                    or actor not in owner.values()):
                raise ValueError("Invalid handoff")
            changes = {actor:other}
        else:
            action,item = rest.rsplit(" the ",1)
            if moved or item in owner or item not in ITEMS or actor in owner.values() or action not in _HAS:
                raise ValueError("Invalid inventory")
            owner[item] = actor
            continue
        for item,person in owner.items():
            if person in changes:
                moved.add(item)
                owner[item] = changes[person]
    for item in moved:
        if question in (prefix+" "+item for prefix in _WHO):
            return owner[item]
        if question in (template.format(owner[item]) for template in _WHAT):
            return item
    raise ValueError("Unknown or unchanged target")


_CITIES = "Pisa Paris Kyoto Oslo Pune Bern Milan Berlin Madrid Dublin Rome York Riga Kochi Vienna Lima Rabat".split()
_COLORS = "teal green gold yellow red white blue black brown silver gray violet pink purple".split()
_CODES = "Cedar Pine Ash Pearl Coral Juniper Ruby Opal Amber Maple Willow Birch Reed Elm Oak Iris".split()

# Each family forms a set of disjoint paths through distinct vocabularies.
_ROUTES = (
    ((PEOPLE,_CODES,_COLORS),
     (("{a} joined team {b}","Team {b} includes {a}","{a} plays for team {b}"),
      ("Team {a} wears {b}","The color of team {a} is {b}","Team {a} has {b} shirts")),
     (("Which color does {} wear","What is the color of {}'s team"),
      ("Who plays for the team wearing {}","Who is on the {} team"))),
    ((PEOPLE,_CITIES,_CODES),
     (("{a} lives in {b}","{a} resides in {b}","{b} is home to {a}"),
      ("The festival in {a} is called {b}","{a} hosts the {b} festival","The {b} festival takes place in {a}")),
     (("Which festival is held where {} lives","Name the festival in {}'s city"),
      ("Who lives in the city hosting the {} festival","Whose city holds the {} festival"))),
    ((PEOPLE,_COLORS,ITEMS),
     (("{a} owns the {b} case","The {b} case belongs to {a}","{a} is the owner of the {b} case"),
      ("The {a} case contains the {b}","The {b} is inside the {a} case","The {a} case holds the {b}")),
     (("What is inside {}'s case","Which item is in the case owned by {}"),
      ("Who owns the case holding the {}","Whose case contains the {}"))),
    ((ITEMS,_CODES,_CITIES),
     (("The {a} is on the {b} train","The {b} train carries the {a}"),
      ("The {a} train goes to {b}","{b} is the destination of the {a} train")),
     (("Which city is the {} traveling to","Where is the train carrying the {} going"),
      ("Which item is bound for {}","What is on the train going to {}"))),
    ((PEOPLE,_CODES,_COLORS,_CITIES),
     (("{a} owns the {b} ship","The {b} ship belongs to {a}"),
      ("The {a} ship flies a {b} flag","The ship named {a} has a {b} flag"),
      ("Ships with {a} flags sail to {b}","The ship with a {a} flag is headed to {b}")),
     (("Where is {}'s ship going","Which city will the ship owned by {} reach"),
      ("Who owns the ship bound for {}","Whose ship sails to {}"))),
)


def _reading(rng,render):
    fields,links,queries = rng.choice(_ROUTES)
    n = rng.choice([2,2,3])
    paths = list(zip(*(rng.sample(field,n) for field in fields),strict=True))
    facts = [rng.choice(options).format(a=row[i],b=row[i+1])
             for row in paths for i,options in enumerate(links)]
    rng.shuffle(facts)
    direction = rng.randrange(2)
    template = rng.choice(queries[direction])
    for row in rng.sample(paths,2):
        source,target = (row[-1],row[0]) if direction else (row[0],row[-1])
        yield render(facts,template.format(source)),target


def _solve_reading(facts,question):
    for fields,links,queries in _ROUTES:
        for reverse,templates in enumerate(queries):
            column = -1 if reverse else 0
            for template in templates:
                match = re.fullmatch(template.replace("{}",r"(\w+)"),question)
                if match and match[1] in fields[column]:
                    return _trace(fields,links,facts,match[1],-1 if reverse else 1)
    raise ValueError("Unknown query")


def _trace(fields,links,facts,source,step):
    graph = defaultdict(set)
    column = {word:i for i,field in enumerate(fields) for word in field}
    for fact in facts:
        values = [w for w in fact.split() if w in column]
        if len(values)!=2:
            raise ValueError("Unrecognized link")
        a,b = sorted(values,key=column.get)
        i = column[a]
        if column[b]!=i+1 or not any(fact==t.format(a=a,b=b) for t in links[i]):
            raise ValueError("Invalid field relationship")
        if b in graph[a]:
            raise ValueError("Repeated fact")
        graph[a].add(b)
        graph[b].add(a)
    for node,edges in graph.items():
        i = column[node]
        if sorted(column[w] for w in edges)!=[j for j in (i-1,i+1) if 0<=j<len(fields)]:
            raise ValueError("Broken or ambiguous path")
    if source not in graph:
        raise ValueError("Missing source")
    value = source
    for _ in links:
        value, = [w for w in graph[value] if column[w]==column[value]+step]
    return value


_TASKS = {"order":(_order,_solve_order), "state":(_state,_solve_state), "reading":(_reading,_solve_reading)}


def solve(kind,prompt):
    return _TASKS[kind][1](*_split(prompt))


def groups(kind,seed):
    rng = Random(seed)
    builder,_ = _TASKS[kind]
    while True:
        pair = []
        for prompt,answer in builder(rng,_layout(rng)):
            if solve(kind,prompt)!=answer:
                raise ValueError("Rendered evidence does not support target")
            index = next(i for i,word in enumerate(WORD.findall(prompt)) if word==answer)
            pair.append((prompt,answer,index))
        if len(pair)!=2 or pair[0][1]==pair[1][1]:
            raise ValueError("Counterfactual failed to change the answer")
        yield tuple(pair)
