"""Checked associations and arithmetic. Split on source scenes and complete operand tuples."""
from itertools import product
from random import Random
import re

from evals import reading_cases

NAMES = ("Adam Alice Amy Anna Ben Bob Carol Dan David Emma Eva Frank Grace Hannah Jack James John Josh "
         "Kate Laura Lily Lucy Martin Mary Max Mike Nick Paul Peter Rose Sam Sarah Tom Will").split()
SCENES = (
    ("delivered the", "Who delivered the {}?", "parcels flowers bread letters newspapers tickets furniture milk"),
    ("repaired the", "Who repaired the {}?", "clock piano fence window roof bridge chair radio"),
    ("photographed the", "Who photographed the {}?", "castle river boat train garden lake beach forest"),
    ("packed the", "Who packed the {}?", "cups plates pens books shoes gloves toys bags"),
    ("watered the", "Who watered the {}?", "roses beans tomatoes carrots herbs trees flowers plants"),
    ("painted the", "Who painted the {}?", "gate wall door desk bench sign table room"),
    ("washed the", "Who washed the {}?", "towels socks shirts blankets sheets curtains dishes glasses"),
    ("ordered the", "Who ordered the {}?", "coffee tea cake salad soup juice fish rice"),
)
LEADS = ("A team divided the work on Monday.", "Here is the final list of assignments.",
         "Each person had a different job that day.", "These are the tasks everyone completed.")
NEW_NAMES = "Ruby Stella Glenn Irene Owen Daisy Walter Felix Hazel Fiona Hugo Leah Nora Simon Alan Janet".split()


def scenes(test):
    rng = Random(3195 if test else 3104)
    for i in range(24 if test else 768):
        action, question, nouns = SCENES[i % len(SCENES)]
        people = rng.sample(NEW_NAMES if test else NAMES, 4)
        objects = rng.sample(nouns.split(), 4)
        turn, verb = divmod(i, len(SCENES))
        if test:
            # Each verb tests all four slots and both kinds of contrast.
            # The two groups of four balance position within each change type.
            offset = (verb+turn) % 4
            change_question = turn >= (2 if verb<4 else 1)
            second = (offset+1) % 4
        else:
            offset = turn % 4
            second = (offset+1+turn//8 % 3) % 4
            change_question = (turn//4) % 2
        lead = ("The group finished four different jobs yesterday." if test else rng.choice(LEADS))

        def describe(names):
            facts = [f"{who} {action} {what}." for who, what in zip(names, objects, strict=True)]
            return " ".join([lead, *facts])
        a, b = people[offset], people[second]
        q = question.format(objects[offset])
        p = describe(people)
        if change_question:
            r, s = p, question.format(objects[second])
        else:
            revised = list(people)
            revised[offset], revised[second] = b, a
            r, s = describe(revised), q
        rows = reading_cases.pair(("literal", p, q, a, r, s, b, people))
        for row in rows:
            # Resolve by object from the rendered text, without using a position or the answer key.
            target = row["prompt"].split("?")[0].split()[-1]
            hits = re.findall(r"(\w+) "+action+" "+target+r"\.", row["passage"])
            if hits != [row["expected"]]:
                raise ValueError("Ambiguous assignment")
            yield row


def span(seq, start):
    """Answer tokens must align to exactly one consecutive source span."""
    pattern = list(seq[start+1:-1])
    places = [i for i in range(2, start-len(pattern)+1) if list(seq[i:i+len(pattern)]) == pattern]
    if not pattern or len(places) != 1:
        raise ValueError("Ambiguous source token span")
    return places[0]


def expressions(two):
    for n, a, b in product(range(1, 21), range(-9, 10), range(-6, 7) if two else [0]):
        if a and (not two or b and a+b) and 0 < n+a <= 24 and 0 < n+a+b <= 24:
            yield n, a, b


def solve(n, a, b):
    # Deliberately independent count-by-one check on each legal, nonnegative balance.
    result = n + a + b
    pile = [1]*n
    for shift in (a, b):
        for _ in range(abs(shift)):
            if shift > 0:
                pile.append(1)
            else:
                pile.pop()
    if len(pile) != result or result-b-a != n:
        raise ValueError("Invalid arithmetic target")
    return str(result)


def arithmetic(test):
    for two in (False, True):
        rng = Random(3115+int(two))
        triples = list(expressions(two))
        rng.shuffle(triples)
        reserve = []
        # Balance operation signs and avoid repeated test answers and easy
        # copying of a written operand. Never train on a reserved tuple.
        for signs in product((False, True), (False, True) if two else (False,)):
            count = 0
            for t in triples:
                n,a,b = t
                if ((a>0,b>0)!=signs or sum(t) in {n,abs(a),abs(b)}
                        or any(sum(other)==sum(t) for other in reserve)):
                    continue
                reserve.append(t)
                count += 1
                if count == (3 if two else 6):
                    break
        if len(reserve)!=12:
            raise ValueError("Unbalanced arithmetic holdout")
        rng.shuffle(reserve)
        if test:
            samples = [(x, -1) for x in reserve]
        else:
            excluded = {tuple(sorted(t)) for t in reserve}
            pool = [(t,k) for t in triples if tuple(sorted(t)) not in excluded for k in range(4)]
            samples = rng.sample(pool, 768)
        for index, ((n,a,b), form) in enumerate(samples):
            signs = [a,b] if two else [a]
            ops = [("add " if v>0 else "subtract ")+str(abs(v)) for v in signs]
            expr = str(n)+"".join((" + " if v>0 else " - ")+str(abs(v)) for v in signs)
            change = ", then ".join(ops)
            if form < 0:
                q = (f"Evaluate {expr}. Give only the integer." if index%2 else
                     f"Starting from {n}, {change}. Reply with the final number alone.")
            else:
                q = (f"What is {expr}? Just the number.",
                     f"Calculate {expr}. Return an integer only.",
                     f"Start with {n}, {change}. Give only the number.",
                     f"The starting value is {n}. Please {change}. Reply with just the integer.")[form]
            yield q, solve(n,a,b), (n,a,b)


def training():
    rows = [("evidence", r["prompt"], " "+r["expected"]) for r in scenes(False)]
    rows.extend(("numbers",q,a) for q,a,_ in arithmetic(False))
    return rows


def held():
    previous = {x for _,_,x in arithmetic(False)}
    questions = []
    for i,(q,a,x) in enumerate(arithmetic(True)):
        if x in previous:
            raise ValueError("Repeated arithmetic tuple")
        questions.append(dict(id=f"nano31-math-{i+1:02d}", suite="two" if x[2] else "one",
                              prompt=q, expected=a, tests=""))
    return list(scenes(True)), questions
