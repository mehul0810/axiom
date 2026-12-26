"""Independent span lessons with compact records, joined clauses and short functions."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from random import Random

from .lessons import Pair, _Collision, _pair

_FIRST = "Ari Ash Ben Cam Diego Emi Gia Grace Gus Imani Ishaan Kofi Léa Lou Maya Mei Noor Oona Priya Ravi Sora Vik Will Zain".split()
_LAST = "Costa Day Fox Ito Khan Liu Meyer Ng O’Neil Park Rao Shah Tran Vélez".split()
_TAGS = "acorn arrow atlas birch cable cobalt comet dune echo fern fjord fox kiwi latte maple metro north oak olive pine river sage solar sun swift tango violet west".split()


def _item(rng: Random, kind: str, style: int | None = None) -> str:
    pick = rng.choice
    if kind == "name":
        return pick(_FIRST) + ((" " + pick(_LAST)) if rng.random() < 0.45 else "")
    if kind == "date":
        day, month = rng.randint(1, 28), rng.randint(1, 12)
        label = "January February March April May June July August September October November December".split()[month - 1]
        options = (f"{day:02d}/{month:02d}/2029", f"{label} {day}", f"{day} {label[:3]}",
                   f"2028.{month:02d}.{day:02d}")
        return pick(options) if style is None else options[style]
    if kind == "time":
        h, m = rng.randrange(24), rng.randrange(60)
        options = (f"{h:02d}:{m:02d}", f"{h:02d}:{m:02d}:00", f"{h % 12 or 12}:{m:02d} {'am' if h < 12 else 'pm'}")
        return pick(options) if style is None else options[style]
    if kind == "count":
        return str(rng.randint(2, 850))
    if kind == "site":
        return pick(_TAGS).title() + pick((" Plaza", " Lodge", " Pier", " Market", " Terminal"))
    if kind != "tag":
        raise ValueError(kind)
    stem = pick(_TAGS)
    num = f"{rng.randrange(1000):0{rng.randint(3, 5)}d}"
    letters = "".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=rng.randint(2, 5)))
    join = pick(("-", ".", "_", "/", "+", ":", "~"))
    return pick((stem, num, letters, letters + num, num + letters, stem + join + num,
                 letters.upper() + join + num, num + join + stem, stem + join + letters))


def _ask(rng: Random, noun: str, question: str) -> str:
    return rng.choice((
        question, question + " Just the answer.", noun[0].upper() + noun[1:] + "?",
        f"Only {noun}, please.", f"Copy {noun}.", f"Please tell me {noun} exactly as it appears.",
        f"I need to fill in {noun}. Can you send just that value, with no surrounding text?",
        question + " Keep the exact formatting from the source and leave out any labels.",
    ))


_KEYS = (
    ("tag", "id ref code alias batch lot token tag label queue host region zone path ticket"),
    ("tag", "job_id run_id source_id trace_id parent_id group_id build_id item_id"),
    ("name", "manager owner driver witness agent reviewer operator contact sender recipient"),
    ("time", "arrival departure opening check-in boarding start pickup delivery"),
    ("date", "visit inspection return maintenance renewal assessment booking appointment"),
    ("count", "retries failures warnings errors skips passes requests replies"),
    ("site", "origin destination depot warehouse office branch"),
)


def _field(rng: Random) -> Pair:
    kind, keys = rng.choice(_KEYS)
    labels = rng.sample(keys.split(), rng.randint(2, 5))
    labels = list(map(rng.choice((str.lower, str.lower, str.title, str.upper)), labels))
    target, donor = rng.sample(labels, 2)
    fields = {k: _item(rng, kind) for k in labels}
    for extra, typ in rng.sample([("log", "tag"), ("saved", "time"), ("staff", "name"), ("page", "count")],
                                 rng.randint(0, 2)):
        fields[extra] = _item(rng, typ)
    keys = list(fields)
    rng.shuffle(keys)
    delim = rng.choice(("; ", "; ", ";", ", ", "  ", "\n", " | "))
    link = rng.choice(("=", "=", ": ", " is ", " => ", "=", " = "))
    quote = rng.choice(("", "", "", "'", '"', "`"))
    data = delim.join(k + link + quote + fields[k] + quote for k in keys)
    lead = rng.choice(("", "", "Record: ", "Current settings\n", "From the latest report: "))
    key = rng.choice((target, f"'{target}'", f"`{target}`"))
    question = _ask(rng, f"the value of {key}", rng.choice((
        f"What is {key}?", f"{key}?", f"Which value goes with {key}?", f"Read {key} from this record.",
    )))

    def read(text):
        entries = (entry.split(link, 1) for entry in text.removeprefix(lead).split(delim))
        value = dict(entries)[target]
        return value.removeprefix(quote).removesuffix(quote)
    return _pair(rng, "field", question, lead + data, fields[target], fields[donor], read)


# Each relation can be queried in either direction, independent of clause order.
_RELATIONS = (
    ("name", "tag", "{a} uses locker {b}", "locker {b} belongs to {a}",
     "Which locker does {a} use?", "Who uses locker {b}?"),
    ("name", "time", "{a} clocks in at {b}", "at {b} the shift starts for {a}",
     "When does {a} start work?", "Whose shift begins at {b}?"),
    ("name", "date", "{a} has an appointment on {b}", "on {b} the appointment is with {a}",
     "What is the appointment date for {a}?", "Who has an appointment on {b}?"),
    ("name", "site", "{a} works at {b}", "{b} is the workplace of {a}",
     "Where does {a} work?", "Who works at {b}?"),
    ("site", "count", "{a} received {b} crates", "{b} crates went to {a}",
     "How many crates were sent to {a}?", "Which site received {b} crates?"),
    ("site", "tag", "{a} has the code {b}", "the code for {a} is {b}",
     "What is the code for {a}?", "Which location has code {b}?"),
    ("tag", "name", "task {a} went to {b}", "{b} took task {a}",
     "Who took task {a}?", "Which task was given to {b}?"),
    ("tag", "time", "train {a} leaves at {b}", "at {b} train {a} departs",
     "When does train {a} depart?", "Which train departs at {b}?"),
    ("tag", "date", "order {a} ships on {b}", "on {b} we ship order {a}",
     "When does order {a} ship?", "Which order ships on {b}?"),
)
_NOUN = {"tag": "identifier", "name": "name", "site": "location", "date": "date", "time": "time", "count": "number"}


def _prose(rng: Random) -> Pair:
    left, right, active, passive, forward, reverse = rng.choice(_RELATIONS)
    style = rng.randrange(4 if right == "date" else 3)
    rows = [{"a": _item(rng, left), "b": _item(rng, right, style)} for _ in range(rng.randint(2, 4))]
    if any(x[k] in y[k] for k in ("a", "b") for x in rows for y in rows if x is not y):
        raise _Collision
    if rng.choice((False, True)):
        lookup, output, request, kind = "a", "b", forward, right
    else:
        lookup, output, request, kind = "b", "a", reverse, left
    target, donor = rng.sample(rows, 2)
    question = request.format(**target)
    # Keep the full subject in the question even in the shortest variant.
    question = rng.choice((question, question, question + f" Just the {_NOUN[kind]}.",
                           "Read this update. " + question + " Answer exactly as written.",
                           "I'm checking the list. " + question + " Please copy only the answer."))
    lead = rng.choice(("Update: ", "For the record, ", "The front desk confirmed that ",
                       "The schedule is on file. Here's the latest: ", "Notes from Friday: "))
    end = rng.choice((".", ".", ". The office is closed on Sundays.", ". Please keep the original paperwork."))
    sep = "; " if len(rows) > 2 else rng.choice(("; ", ", and ", " while ", ", whereas "))
    forms = (active, passive)
    lines = [rng.choice(forms).format(**r) for r in rows]
    patterns = [re.escape(t).replace(r"\{a\}", "(?P<a>.+?)").replace(r"\{b\}", "(?P<b>.+?)") for t in forms]

    def read(text):
        facts = {}
        for clause in text.removeprefix(lead).removesuffix(end).split(sep):
            match, = (m for p in patterns if (m := re.fullmatch(p, clause)))
            facts[match[lookup]] = match[output]
        return facts[target[lookup]]
    return _pair(rng, "prose", question, lead + sep.join(lines) + end, target[output], donor[output], read)


# Expressions come from a closed table. Match their syntax trees without running prompt text.
_OPS = (
    ("{x} + 1", "adds one to its argument"), ("{x} - 1", "subtracts one"),
    ("{x} * 3", "triples the input"), ("{x} // 2", "uses floor division by two"),
    ("{x} ** 2", "raises the input to the second power"), ("{x} ** 3", "cubes the input"),
    ("-{x}", "negates a number"), ("abs({x})", "returns the absolute value"),
    ("{x} % 2 == 0", "tests whether the number is even"), ("{x} < 0", "checks for a negative number"),
    ("{x} > 0", "checks for a positive number"), ("{x} == 0", "tests for zero"),
    ("len({x})", "returns the length"), ("sum({x})", "sums the elements"),
    ("min({x})", "finds the smallest element"), ("max({x})", "finds the largest element"),
    ("{x}[0]", "reads the first element"), ("{x}[-1]", "reads the last element"),
    ("{x}[1:]", "skips the first element"), ("{x}[:-1]", "omits the final element"),
    ("{x}.strip()", "trims both ends of the string"), ("{x}.lower()", "converts letters to lowercase"),
    ("{x}.upper()", "converts letters to uppercase"), ("{x}.split()", "splits text into words"),
)


def _identify(text: str, expression: str) -> str:
    expected = ast.dump(ast.parse(expression, mode="eval").body)
    matches = []
    for f in ast.parse(text).body:
        if not isinstance(f, ast.FunctionDef) or len(f.body) not in (1, 2) or not isinstance(f.body[-1], ast.Return):
            raise ValueError("Expected short functions")
        returned = f.body[-1].value
        if len(f.body) == 2:
            assign = f.body[0]
            if (not isinstance(assign, ast.Assign) or len(assign.targets) != 1
                    or not isinstance(assign.targets[0], ast.Name) or not isinstance(returned, ast.Name)
                    or returned.id != assign.targets[0].id):
                raise ValueError("Expected a returned local variable")
            returned = assign.value
        if ast.dump(returned) == expected:
            matches.append(f.name)
    name, = matches
    return name


def _code(rng: Random) -> Pair:
    pick = rng.choice
    arg = pick(("x", "n", "v", "data", "val", "a", "item", "s", "value"))
    n = rng.randint(2, 4)
    names = []
    for tag in rng.sample(_TAGS, n):
        digits = str(rng.randrange(100))
        names.append(pick((tag, "f" + digits, tag + digits, "op_" + digits, "get" + tag.title(),
                           "calc_" + tag, "fn_" + tag + digits, pick("pqfgh") + "_" + digits)))
    if len(set(names)) < n:
        raise _Collision
    snippets = []
    ops = rng.sample(_OPS, n)
    for name, (template, _) in zip(names, ops):
        expr = template.format(x=arg)
        compact = expr.replace(" ", "") if rng.choice((True, False)) else expr
        body = pick((f" return {compact}", f"\n    return {compact}", f"\n    return ({compact})",
                     f"\n    out = {compact}\n    return out"))
        snippets.append(f"def {name}({arg}):{body}")
    i, j = rng.sample(range(n), 2)
    expr, behavior = ops[i]
    expr = expr.format(x=arg)
    question = pick((
        f"Which function {behavior}?", f"Name the function that {behavior}.",
        f"Find the function that {behavior}. I only need its identifier.",
        f"Which function computes `{expr}`?", f"Which one returns {expr}? Function name only.",
        f"Which function evaluates {expr}? Reply with the identifier.",
        f"In these Python snippets, which function {behavior}? Copy its name exactly.",
        f"Give the name of the function computing `{expr}`.",
    ))
    source = pick(("\n", "\n\n")).join(snippets)
    return _pair(rng, "code", question, source, names[i], names[j], lambda text: _identify(text, expr))


def records(seed: int) -> Iterator[Pair]:
    """Yield shuffled triples of pairs with the same API as lessons.records."""
    rng = Random(seed)
    while True:
        for make in rng.sample((_field, _prose, _code), 3):
            for _ in range(100):
                try:
                    pair = make(rng)
                except _Collision:
                    continue
                yield pair
                break
            else:
                raise RuntimeError(f"No unique values for {make.__name__}")
