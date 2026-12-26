"""Paired, extractive questions verified by solving the displayed facts."""
from functools import lru_cache
from itertools import cycle
import random
import re
from typing import NamedTuple

from model.nano12 import spans


_PEOPLE = """Ada Amir Anika Arlo Bea Benoît Bruno Camila Cato Chen Clara Cleo Dalia Dante
Devi Elena Emil Enzo Eva Felix Fern Gia Gita Hugo Imani Ines Ivan Jaya Jia Jude Kai Kavi
Kenji Lara Leila Leo Lin Livia Lorenzo Luisa Mae Malik Marta Maya Mina Naomi Nico Noel
Omar Paloma Petra Priya Quinn Rafael Ravi Remi Rhea Rio Rohan Rosa Rui Sara Selma Sora
Tara Tessa Theo Uma Val Vera Wei Will Xia Yara Yusuf Zara Zoë""".split()
_CITIES = "Kyoto|Porto|New York|Nairobi|Lima|New Delhi|Paris|Hong Kong|Oslo|Turin|Cape Town|Seoul|La Paz|Vienna|Zürich".split("|")
_PLACES = "Mill Road|North Point|Union Square|Pier Nine|Birch Lane|Old Town|Oak Park|Market Street|Rose Hill|Central Station|West End".split("|")
_TIMES = [f"{h:02}:{m:02}" for h in range(8, 20) for m in (0, 10, 15, 30, 45)]
_COLORS = "blue bronze green red white purple orange silver gold violet black yellow".split()
_GROUPS = "Birch Cedar Pine Maple Oak Willow Cherry Spruce Beech Elm Ash Walnut".split()
_ROOMS = "the library|the studio|the main office|the west wing|the kitchen|the garden|the dining room|the workshop|the lobby|the cellar".split("|")
_THINGS = "compass|brass key|flashlight|scarf|wristwatch|camera|mirror|silver ring|map|wallet|sweater|notebook".split("|")
_INSTRUCTIONS = ("Give just the answer.", "Reply with the answer only.", "No explanation, please.",
                 "Copy only the answer from the text.", "Just the answer, please.", "Answer only.")
_NAME_ONLY = ("Just the name.", "Return the name only.", "Give only the person's name.")
_VALUE_ONLY = ("Only the value, please.", "Return just the value.", "Copy the exact value only.")


class _Story(NamedTuple):
    # Shared field names link facts across sentences. Each tuple holds equivalent wordings.
    fields: dict
    facts: tuple
    questions: dict  # question -> requested field


_LOGIC = (
    _Story(dict(student=_PEOPLE, coach=_PEOPLE, manager=_PEOPLE), (
        ("{coach} coaches {student}", "{student} is coached by {coach}", "{student}'s coach is {coach}"),
        ("{coach} reports to {manager}", "{manager} supervises {coach}", "{manager} is in charge of {coach}"),
    ), {"Who supervises {student}'s coach?": "manager", "Who does {student}'s coach report to?": "manager",
        "Who is coached by the person reporting to {manager}?": "student"}),
    _Story(dict(child=_PEOPLE,
                mother="Clara Dalia Isabella Lara Lily Maya Nia Priya Rina Selma Uma Yara".split(),
                grandfather="Bruno Dante David Hugo Kenji Leon Omar Pablo Raymond Rohan Stefan Theo".split()), (
        ("{mother} is the mother of {child}", "{child}'s mother is {mother}"),
        ("{grandfather} is the father of {mother}", "{mother}'s father is {grandfather}"),
    ), {"Who is the father of {child}'s mother?": "grandfather",
        "Who is {child}'s maternal grandfather?": "grandfather"}),
    _Story(dict(person=_PEOPLE, team=_GROUPS, color=_COLORS, room=_ROOMS), (
        ("{person} belongs to Team {team}", "Team {team} includes {person}"),
        ("Every member of Team {team} wears a badge in {color}", "Team {team} members all wear {color} badges"),
        ("Everyone with a {color} badge meets in {room}", "All {color} badge holders meet in {room}"),
    ), {"Where does {person} meet?": "room", "Where must {person} go for the meeting?": "room",
        "Where do members of Team {team} meet?": "room"}),
    _Story(dict(person=_PEOPLE, color=_COLORS, item=_THINGS), (
        ("{person} took the {color} box", "The {color} box went to {person}", "{person} received the {color} box"),
        ("The {item} was inside the {color} box", "The {color} box contained the {item}"),
    ), {"Who received the box containing the {item}?": "person",
        "What item was in the box that {person} took?": "item",
        "What was inside the box given to {person}?": "item"}),
)

_READING = (
    _Story(dict(person=_PEOPLE, dish="bean soup|pasta|rice|noodles|fish tacos|salad|curry|toast|pizza|dumplings".split("|"),
                drink="lemonade|water|ginger ale|milk|coffee|tea|orange juice|apple cider|hot chocolate".split("|")), (
        ("{person} ate {dish} and drank {drink}", "{person} had {drink} with a meal of {dish}",
         "For lunch, {person} had {dish} with {drink} to drink"),
    ), {"What did {person} drink?": "drink", "What did {person} eat?": "dish",
        "Who ate {dish}?": "person", "Who drank {drink}?": "person"}),
    _Story(dict(person=_PEOPLE, origin=_CITIES, destination=_CITIES), (
        ("{person} flew from {origin} to {destination}", "After leaving {origin}, {person} landed in {destination}",
         "{person} arrived in {destination} on a flight from {origin}"),
    ), {"Where did {person} fly from?": "origin", "Which city did {person} land in?": "destination",
        "Where did {person} fly to?": "destination", "Who left {origin}?": "person"}),
    _Story(dict(person=_PEOPLE, place=_PLACES, time=_TIMES), (
        ("At {time}, {person} got off the bus at {place}", "{person} left the bus at {place} at {time}",
         "The bus dropped {person} off at {place} at {time}"),
    ), {"Where did {person} get off the bus?": "place", "What time did {person} get off?": "time",
        "Who got off at {place}?": "person", "When did the bus drop off {person}?": "time"}),
    _Story(dict(person=_PEOPLE, old=_TIMES, new=_TIMES), (
        ("{person}'s original appointment was at {old}", "At first, {person} was booked for {old}",
         "The first schedule listed {person} at {old}"),
        ("{person}'s appointment was moved to {new}", "After the change, {person} was booked for {new}",
         "The final schedule puts {person} at {new}"),
    ), {"When was {person}'s appointment originally scheduled for?": "old", "What was {person}'s first time slot?": "old",
        "What time is {person}'s appointment now?": "new", "When is {person} booked after the change?": "new"}),
    _Story(dict(person=_PEOPLE, old=_ROOMS, new=_ROOMS), (
        ("At first, {person} was in {old}", "{person} started in {old}"),
        ("{person} later moved to {new}", "By the end, {person} was in {new}"),
    ), {"Where was {person} at first?": "old", "Where did {person} start?": "old",
        "Where did {person} end up?": "new", "Where was {person} in the end?": "new"}),
    _Story(dict(person=_PEOPLE, sender=_PEOPLE, item=_THINGS), (
        ("{person} received a parcel from {sender}", "{sender} sent a parcel to {person}"),
        ("{sender}'s parcel contained a {item}", "A {item} was in the parcel from {sender}"),
    ), {"What item did {person} receive?": "item", "Who received the {item}?": "person",
        "What was in the parcel sent to {person}?": "item"}),
)


@lru_cache(maxsize=256)
def _pattern(form):
    return re.compile(re.sub(r"\\\{(\w+)\\\}", lambda m: rf"(?P<{m[1]}>[\w :]+?)", re.escape(form)))


def _solve_story(story, known, target, sentences):
    """Join the displayed records starting with the binding in the question."""
    groups = [[] for _ in story.facts]
    for sentence in sentences:
        matches = [(i, m.groupdict()) for i, forms in enumerate(story.facts)
                   for form in forms if (m := _pattern(form).fullmatch(sentence))]
        if len(matches) != 1:
            raise ValueError("ambiguous or missing fact")
        group, row = matches[0]
        groups[group].append(row)
    if not all(groups) or len({len(g) for g in groups}) != 1:
        raise ValueError("incomplete evidence")
    while groups:
        group = next((g for g in groups if g[0].keys() & known.keys()), None)
        if not group:
            raise ValueError("disconnected evidence")
        candidates = [row for row in group if all(row[k] == known[k] for k in row.keys() & known.keys())]
        if len(candidates) != 1:
            raise ValueError("no unique inference")
        known.update(candidates[0])
        groups.remove(group)
    return known[target]


def _story_pair(rng, story):
    count = rng.randint(2, 4)
    draws = {}
    used = set()
    for field, pool in story.fields.items():
        draws[field] = rng.sample([v for v in pool if v not in used], count)
        used.update(draws[field])
    rows = [dict(zip(draws, values)) for values in zip(*draws.values())]
    layout = [(rng.choice(forms), i) for forms in story.facts for i in range(count)]
    rng.shuffle(layout)
    question = rng.choice(list(story.questions))
    key = next(iter(_pattern(question).groupindex))
    i, j = rng.sample(range(count), 2)
    alternatives = [q for q, field in story.questions.items()
                    if key in _pattern(q).groupindex and field != story.questions[question]]
    mode = rng.choice(("key", "evidence", "field") if alternatives else ("key", "evidence"))
    for other in (False, True):
        index = j if other and mode != "field" else i
        query = rng.choice(alternatives) if other and mode == "field" else question
        if other and mode == "evidence":
            rows[i][key], rows[j][key] = rows[j][key], rows[i][key]
        row = rows[index]
        yield [form.format(**rows[n]) for form, n in layout], query.format(**row), row[story.questions[query]]


# Each axis lists the two possible directions, then the corresponding extremes.
_AXES = (
    (("taller", "shorter"), ("tallest", "shortest")),
    (("older", "younger"), ("oldest", "youngest")),
    (("faster", "slower"), ("fastest", "slowest")),
    (("heavier", "lighter"), ("heaviest", "lightest")),
)
_HOMES = ("{person} lives in {city}", "{city} is home to {person}", "{person} calls {city} home")
_WHERE = ("Where does the {rank} person live?", "Which city is home to the {rank} person?")
_WHO = ("Who is the {rank}?", "Which person is the {rank}?", "Of them all, who is the {rank}?")
_TWO = ("Who is {rank}?", "Which person is {rank}?", "Of the two, who is {rank}?", "Who's {rank}?")


class _Order(NamedTuple):
    sizes: tuple
    locations: bool = False


def _order_pair(rng, count, locations):
    people = rng.sample(_PEOPLE, count)
    values = rng.sample(_CITIES, count) if locations else people
    comparisons, extremes = rng.choice(_AXES)
    skip = int(locations and count >= 4 and rng.getrandbits(1))
    edges = [(a, b, rng.randrange(2)) for a, b in zip(people, people[1:])]
    homes = [rng.choice(_HOMES).format(person=p, city=c) for p, c in zip(people, values)] if locations else []
    order = rng.sample(range(len(edges) + len(homes)), len(edges) + len(homes))
    question = rng.choice(_WHERE if locations else _WHO if count > 2 else _TWO)
    ask_low = rng.randrange(2)
    change_evidence = rng.getrandbits(1)
    for other in (0, 1):
        flip = other and change_evidence
        facts = [f"{b if rev else a} is {comparisons[rev ^ flip]} than {a if rev else b}" for a, b, rev in edges]
        facts += homes
        rank = (comparisons if count == 2 else extremes)[ask_low ^ other ^ flip]
        query = question.format(rank="second " + rank if skip else rank)
        answer = values[-1 - skip if ask_low ^ other else skip]
        yield [facts[i] for i in order], query, answer


def _solve_order(question, sentences):
    homes, edges = {}, []
    for sentence in sentences:
        match = re.fullmatch(r"(\w+) is (\w+) than (\w+)", sentence)
        if match:
            edges.append(match.groups())
            continue
        matches = [m for form in _HOMES if (m := _pattern(form).fullmatch(sentence))]
        if len(matches) != 1 or matches[0]["person"] in homes:
            raise ValueError("invalid address")
        homes[matches[0]["person"]] = matches[0]["city"]
    forms = _WHERE if homes else _WHO if len(edges) > 1 else _TWO
    match = next((m for form in forms if (m := _pattern(form).fullmatch(question))), None)
    if not match or not edges:
        raise ValueError("invalid ordering question")
    rank = match["rank"].removeprefix("second ")
    axis = next((axis for axis in _AXES if rank in axis[int(len(edges) > 1)]), None)
    if not axis:
        raise ValueError("invalid rank")
    direction = axis[int(len(edges) > 1)].index(rank)
    # Remove the only person with no predecessor at each step. Ties and cycles fail closed.
    before = {name: set() for a, _, b in edges for name in (a, b)}
    if homes and homes.keys() != before.keys():
        raise ValueError("incomplete addresses")
    for a, relation, b in edges:
        if axis[0].index(relation) != direction:
            a, b = b, a
        before[b].add(a)
    ranked = []
    while before:
        leaders = [person for person, others in before.items() if not others]
        if len(leaders) != 1:
            raise ValueError("ambiguous order")
        ranked.append(leaders[0])
        del before[leaders[0]]
        for others in before.values():
            others.discard(leaders[0])
    person = ranked[int(match["rank"] != rank)]
    return homes.get(person, person)


def _solve(prompt, kind):
    """Parse the finished prompt. No source rows, requested keys or ranks are supplied."""
    sentences, questions = [], []
    for part in re.split(r"(?<=[.?])\s+", prompt):
        if part.endswith("?"):
            questions.append(part)
        elif part not in _INSTRUCTIONS + _NAME_ONLY + _VALUE_ONLY:
            sentences.append(part.removesuffix("."))
    if len(questions) != 1:
        raise ValueError("expected a single question")
    question = questions[0]
    for story in _LOGIC if kind == "logic" else _READING:
        for form, target in story.questions.items():
            if match := _pattern(form).fullmatch(question):
                return _solve_story(story, match.groupdict(), target, sentences)
    if kind == "logic":
        return _solve_order(question, sentences)
    raise ValueError("unknown question")


def _pair(rng, kind, family):
    if isinstance(family, _Order):
        source = _order_pair(rng, rng.choice(family.sizes), family.locations)
    else:
        source = _story_pair(rng, family)
    separator = rng.choice((" ", "\n", "\n\n"))
    join = rng.choice((" ", " ", "\n"))
    ask_first = rng.getrandbits(1)
    pair = []
    for facts, query, answer in source:
        if not pair:
            name = query.startswith(("Who", "Of ", "Which person"))
            instruction = rng.choice(_INSTRUCTIONS + (_NAME_ONLY if name else _VALUE_ONLY))
        evidence = join.join(f + "." for f in facts)
        prompt = separator.join((query, evidence) if ask_first else (evidence, query)) + " " + instruction
        if _solve(prompt, kind) != answer:
            raise ValueError("inconsistent answer")
        pair.append((prompt, answer))
    (p, a), (q, b) = pair
    if p == q or a == b:
        raise ValueError("ineffective intervention")
    for prompt, answer in pair:
        if any(prompt.count(value) != 1 for value in (a, b)):
            return None  # A name may also be a substring of another word.
        pieces = list(spans.WORD.finditer(prompt))
        left, right = spans.target(prompt, answer, pieces)
        if right - left >= 16 or len(pieces) > spans.LIMIT:
            raise ValueError("example exceeds span budget")
    return tuple(pair)


def records(seed, kind):
    """Yield a deterministic stream of matched ((prompt, answer), (prompt, answer)) pairs."""
    rng = random.Random(seed)
    if kind not in ("logic", "reading"):
        raise ValueError("expected logic or reading")
    families = _LOGIC + (_Order((2,)), _Order((3, 4, 5)), _Order((4, 5), True)) if kind == "logic" else _READING
    for family in cycle(families):
        for _ in range(32):
            pair = _pair(rng, kind, family)
            if pair:
                yield pair
                break
        else:
            raise RuntimeError("failed to produce unique spans")
