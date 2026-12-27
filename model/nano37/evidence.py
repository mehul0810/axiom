"""Supported and unsupported questions and reversible joins checked from text."""
from random import Random
import re

from model.nano11.sources import normal
from model.nano34.lessons import PEOPLE, COLORS, DAYS, OBJECTS, FOOD, PLANTS, edge
from model.nano35 import corpus
from model.nano36.features import parse

FORMATS = (
    "{p}\n{q}\nGive a single word. If there is no evidence, say unknown.",
    "{q}\n\n{p}\nUse one word or unknown if the account does not say.",
    "Reply with one word or unknown if the details are missing.\n{p}\n{q}",
    "{q}\nRead the selection below.\n{p}\nAnswer briefly, using unknown for missing information.",
)


def article_pairs(admitted, conflicts):
    """Use only earlier screened training paragraphs with both types of human annotation."""
    rng = Random(3701)
    passages, seen = set(admitted), set()
    for part, _, p, annotations in corpus.articles():
        if part != "train" or p not in passages:
            continue
        questions = [normal(qa["question"]) for qa in annotations]
        if len(set(questions)) != len(questions):
            conflicts.add(p)
            continue
        fmt = rng.choice(FORMATS)
        options = {}
        for qa in annotations:
            absent = qa["is_impossible"]
            if absent and qa["answers"]:
                raise ValueError("Contradictory annotations")
            # A distractor must be a real unique span. It is never the target.
            spans = qa.get("plausible_answers",[]) if absent else qa["answers"]
            pair = corpus.aligned(p,dict(qa,is_impossible=False,answers=spans))
            if not pair:
                continue
            question, word = pair
            prompt = fmt.format(p=p,q=question)
            if normal(question) in seen:
                continue
            parsed = parse(prompt,{})
            if not parsed:
                continue
            raw, _, shape = parsed
            if raw.count(word)==1 and shape[raw.index(word)+1,0]:
                options[absent] = question,prompt,word
        if len(options) != 2:
            continue
        (q,x,a),(other,y,_) = options[False],options[True]
        if normal(q) == normal(other):
            raise ValueError("Indistinguishable questions")
        seen.update(map(normal,(q,other)))
        passages.remove(p)
        yield "article_pair",x,a
        yield "missing",y,"unknown"


TOWNS = "Elgin Leigh Durham Camden Concord Albany Bath Bolton Lincoln Denver Austin Dover Bristol Oxford"
TREES = "birch ash cedar pine fir elm maple oak beech willow walnut spruce"
PORTS = "Lima Oslo Bergen Tokyo Genoa Boston Perth Lisbon Sydney Havana Athens Melbourne"
INSTRUMENTS = "flute drum cello piano harp guitar trumpet violin clarinet oboe banjo"
# The two directions ask for different roles. Shuffle individual sentences
# so their order and the order in which names occur carry no label signal.
DOMAINS = (
    ((PEOPLE,COLORS,TOWNS,DAYS),
     ("{a} drove the {b} van.", "The van painted {b} went to {c}.", "The delivery in {c} arrived on {d}."),
     ("Who drove to {c}?", "Which town did {a} visit?"),
     ("Whose delivery arrived on {d}?", "On which day did the delivery by {a} arrive?")),
    ((FOOD, PEOPLE, COLORS, DAYS),
     ("The {a} was donated by {b}.","{b} wore the {c} badge.","The guest wearing {c} spoke on {d}."),
     ("What did the guest with the {c} badge donate?", "What colour badge did the donor of the {a} wear?"),
     ("What did the guest who spoke on {d} donate?", "When did the donor of the {a} speak?")),
    ((PEOPLE,INSTRUMENTS,PORTS,DAYS),
     ("{a} played the {b}.","The {b} performance took place in {c}.","The concert in {c} was on {d}."),
     ("Who performed in {c}?", "Where did {a} perform?"),
     ("Who performed on {d}?", "What day was the concert featuring {a}?")),
    ((TREES,PEOPLE,TOWNS,COLORS),
     ("The {a} was planted by {b}.","{b} lives in {c}.","The gardener from {c} carried a flag coloured {d}."),
     ("Which tree did the resident of {c} plant?", "Where does the gardener who planted the {a} live?"),
     ("Which tree did the gardener with the {d} flag plant?", "What colour flag did the person who planted the {a} carry?")),
    ((PEOPLE,PLANTS,COLORS,TOWNS),
     ("{a} ordered the {b}.","The {b} came in the {c} crate.","The crate painted {c} was shipped from {d}."),
     ("Who ordered the contents of the {c} crate?", "What colour was the crate for {a}?"),
     ("Who placed the order shipped from {d}?", "Where did the order for {a} originate?")),
    ((OBJECTS,PEOPLE,DAYS,PORTS),
     ("The {a} belongs to {b}.","{b} sailed on {c}.","The ship leaving on {c} was bound for {d}."),
     ("Which item belongs to the passenger who left on {c}?", "When did the owner of the {a} sail?"),
     ("Which item belongs to the passenger bound for {d}?", "Where was the owner of the {a} headed?")),
)
STYLES = (
    "{p}\n\n{q}\nRespond with just the word from the account.",
    "{q}\n{p}\nA single word suffices.",
    "Use a word from this report.\n{p}\n{q}",
    "Give only one word. {q}\n\n{p}",
)


def resolve(question, sentences, columns):
    """Independently reconstruct the path in either direction from rendered facts."""
    parts = [set(col) for col in columns]
    links = [dict() for _ in parts[1:]]
    for sentence in sentences:
        hits = [i for i,pool in enumerate(parts) if set(re.findall("[A-Za-z]+",sentence)) & pool]
        if len(hits)!=2 or hits[1]!=hits[0]+1:
            raise ValueError("Broken adjacent fact")
        i = hits[0]
        x,y = edge(sentence,parts[i],parts[i+1])
        if x in links[i] or y in links[i].values():
            raise ValueError("Ambiguous relation")
        links[i][x] = y
    if any(set(table)!=parts[i] for i,table in enumerate(links)):
        raise ValueError("Incomplete relation")
    words = set(re.findall("[A-Za-z]+",question))
    anchor = words & (parts[0] | parts[-1])
    if len(anchor)!=1:
        raise ValueError("Expected one anchor")
    current = anchor.pop()
    if current in parts[-1]:
        links = [{v:k for k,v in table.items()} for table in reversed(links)]
    for table in links:
        current = table[current]
    return current


def chains():
    rng = Random(3701)
    for banks,templates,short,long in DOMAINS:
        for depth,questions in ((2,short),(3,long)):
            for i in range(96):
                groups = [rng.sample(bank.split(),3) for bank in banks[:depth+1]]
                for direction,template in enumerate(questions):
                    start = 0 if direction else depth
                    target = depth-start
                    question = template.format(**dict(zip("abcd",(c[0] for c in groups))))
                    style = rng.choice(STYLES)
                    order = list(range(depth*3))
                    rng.shuffle(order)
                    for swap in (False,True):
                        cols = [list(col) for col in groups]
                        if swap:
                            col = cols[1]
                            col[0],col[1] = col[1],col[0]
                        statements = []
                        for j,frame in enumerate(templates[:depth]):
                            for k in range(3):
                                # Change a single relation between paired accounts.
                                values = {letter:col[k] for letter,col in zip("abcd",cols)}
                                if swap and j==1:
                                    values["b"] = groups[1][k]
                                statements.append(frame.format(**values))
                        text = [statements[j] for j in order]
                        word = resolve(question,text,groups)
                        if word != groups[target][int(swap)]:
                            raise ValueError("Incorrect relation label")
                        yield "path"+str(depth),style.format(q=question,p=" ".join(text)),word
