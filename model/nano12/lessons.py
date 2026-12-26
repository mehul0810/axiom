"""Synthetic, paired span lessons. No external data or executable prompt text."""

from __future__ import annotations

import ast
import inspect
import json
import re
from collections.abc import Callable, Iterator
from functools import lru_cache
from random import Random

Record = tuple[str, str, str]
Pair = tuple[Record, Record]
_TOKEN = re.compile(r"\w+|[^\w\s]")


class _Collision(Exception):
    """A random value cannot serve as a unique bounded answer. Resample."""


def _span(text: str, value: str) -> bool:
    start = text.find(value)
    if not value or start < 0 or text.find(value, start + 1) >= 0:
        return False
    end = start + len(value)
    tokens = list(_TOKEN.finditer(text))
    return any(t.start() == start for t in tokens) and any(t.end() == end for t in tokens)


def _pair(rng: Random, category: str, question: str, body: str, target: str, donor: str,
          read: Callable[[str], str]) -> Pair:
    """Swap exactly two displayed values. Read each label back from the new text."""
    sep = rng.choice(("\n", "\n\n", "\n\n"))
    first = rng.choice((True, False))
    examples = []
    for expected in (target, donor):
        prompt = question + sep + body if first else body + sep + question
        if len(prompt) >= 1200 or not all(_span(prompt, v) for v in (target, donor)):
            raise _Collision
        observed = read(body)
        if observed != expected:
            raise ValueError(f"{category} reader found {observed!r}, expected {expected!r}")
        examples.append((category, prompt, observed))
        if len(examples) == 1:
            if target == donor or "\0" in body:
                raise ValueError("A counterfactual needs two distinct values")
            body = body.replace(target, "\0").replace(donor, target).replace("\0", donor)
    return examples[0], examples[1]


_PEOPLE = "Adil Aiko Amara Andrés Basil Bea Chloé Dev Dinesh Eli Fatima Finn Hana Inès Jia Joana Kai Lila Lin Mae Marco Mina Nadia Nikhil Nora Omar Pia Rafi Ren Rina Sal Samir Tara Theo Uma Val Wei Yara Zoë".split()
_PLACES = "Alder Alpine Birch Cedar Clover Copper Delta Elm Flint Grove Harbor Hazel Indigo Juniper Laurel Maple Moss North Oak Orchid Pearl Pine Quartz River Sage Summit Vale West Willow".split()
_COLORS = "Amber Aqua Blue Coral Crimson Cyan Gold Green Indigo Ivory Lilac Lime Mint Olive Orange Plum Red Rose Silver Teal Violet White Yellow".split()
_WORDS = _PLACES + _COLORS + "Anchor Atlas Beacon Cobalt Echo Falcon Finch Glacier Kite Lantern Orbit Pilot Raven Relay Robin Signal Slate Sparrow Star Tide Trail Zephyr".split()
_MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def _value(rng: Random, kind: str) -> str:
    pick = rng.choice
    if kind == "person":
        return pick(_PEOPLE) + pick(("", "", "", " Patel", " Silva", " Roy", " Li", " Kim", " López"))
    if kind == "place":
        return pick(_PLACES) + pick((" Hall", " Court", " Park", " Depot", " Bay", " Station", " Square"))
    if kind == "color":
        return pick(_COLORS)
    if kind == "word":
        return pick(_WORDS)
    if kind == "time":
        return f"{rng.randrange(24):02d}:{rng.randrange(60):02d}" + pick(("", "", " UTC"))
    if kind == "date":
        month, day, year = pick(_MONTHS), rng.randint(1, 28), rng.randint(2023, 2033)
        return pick((f"{day} {month} {year}", f"{year}-{_MONTHS.index(month)+1:02d}-{day:02d}"))
    if kind == "size":
        return f"{rng.randint(1, 999)} {pick(('MB', 'GB', 'KiB', 'bytes'))}"
    if kind == "count":
        return str(rng.randint(1, 9999))
    if kind != "id":
        raise ValueError(kind)
    tag = "".join(rng.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=rng.randint(1, 4)))
    num = f"{rng.randrange(10000):0{rng.randint(4, 6)}d}"
    mark = pick(("-", "-", "_", ".", "/", "~", ":", "::", "+", "–", "@"))
    return pick((tag + num, num, tag + mark + num, num + mark + tag,
                 tag.lower() + mark + num, tag + mark + num + mark + pick("abcXYZ")))


# The values swapped in a single record have the same semantic type.
_FIELDS = (
    ("id", ("Order ID", "Invoice ID", "Dispatch code", "Tracking ID", "Return code", "Batch number")),
    ("person", ("Author", "Editor", "Lead reviewer", "Copy editor", "Publisher", "Project lead")),
    ("place", ("Pickup point", "Drop-off point", "First stop", "Final stop", "Backup stop")),
    ("date", ("Visit date", "Review date", "Training date", "Renewal date", "Demo date")),
    ("id", ("Job ID", "Job group ID", "Source ID", "Target ID", "Run ID", "Run group ID")),
    ("word", ("Project", "Team", "Milestone", "Workspace", "Branch", "Release")),
    ("count", ("Units sold", "Units reserved", "Units returned", "Units available", "Units ordered")),
    ("time", ("Alarm time", "Call time", "Meeting time", "Break time", "Pickup time")),
    ("color", ("Primary color", "Secondary color", "Accent color", "Text color", "Border color")),
)
_TABLES = (
    ("Ticket", {"Owner": "person", "Queue": "word", "Reference": "id", "Due date": "date"}),
    ("Parcel", {"Recipient": "person", "Destination": "place", "Tracking number": "id", "Units": "count"}),
    ("Meeting", {"Room": "place", "Host": "person", "Start time": "time", "Topic": "word"}),
    ("Backup", {"Archive ID": "id", "File size": "size", "Server": "word", "Created": "date"}),
    ("Item", {"SKU": "id", "Color": "color", "Warehouse": "place", "Stock": "count"}),
)
_FIELD_QUESTIONS = (
    "What is the value of {key}{scope}? Return just the value.",
    "Copy {key}{scope} exactly as written. Omit the label.",
    "Give me only the {key}{scope}.",
    "Read the field '{key}'{scope}. Reply with its exact contents.",
    "Extract {key}{scope}. No explanation or quotes.",
    "Which value is listed under {key}{scope}? Answer verbatim.",
    "Return the exact value for `{key}`{scope}.",
)


def _field(rng: Random) -> Pair:
    multi = rng.random() < 0.43
    if multi:
        label, schema = rng.choice(_TABLES)
        rows = [f"{label} {n}" for n in rng.sample(range(10, 100), rng.randint(2, 4))]
    else:
        kind, options = rng.choice(_FIELDS)
        schema = dict.fromkeys(options, kind)
        rows = [""]
    keys = rng.sample(list(schema), rng.randint(2, len(schema)))
    style = rng.choice(("plain", "plain", "snake", "kebab", "caps"))
    if style == "caps":
        render = str.upper
    elif style in ("snake", "kebab"):
        render = lambda k: k.lower().replace(" ", "_" if style == "snake" else "-")
    else:
        render = str
    table = {r: {render(k): _value(rng, schema[k]) for k in keys} for r in rows}
    row = rng.choice(rows)
    key = rng.choice(list(table[row]))
    target = table[row][key]
    if multi:
        donor = table[rng.choice([r for r in rows if r != row])][key]
    else:
        donor = table[row][rng.choice([k for k in table[row] if k != key])]
    if target == donor:
        raise _Collision
    question = rng.choice(_FIELD_QUESTIONS).format(key=key, scope=f" for {row}" if row else "")
    layout = rng.choice(("json", "columns", "lines", "inline", "inline"))
    if layout == "json":
        body = json.dumps(table if multi else table[row], ensure_ascii=False, indent=rng.choice((None, 2)))

        def read(text):
            saved = json.loads(text)
            return (saved[row] if multi else saved)[key]
    elif layout == "columns":
        separator = rng.choice((" | ", "\t", ","))
        heading = ([label] if multi else []) + list(table[row])
        lines = [separator.join(heading)]
        for r, fields in table.items():
            lines.append(separator.join(([r] if multi else []) + list(fields.values())))
        body = "\n".join(lines)

        def read(text):
            header, *entries = (line.split(separator) for line in text.splitlines())
            line, = (entry for entry in entries if not multi or entry[0] == row)
            return line[header.index(key)]
    else:
        separator = "\n" if layout == "lines" else rng.choice((" | ", "; ", ", ", " / "))
        joiner = rng.choice((": ", " = ", "=", " -> ", ": "))
        blocks = []
        for r, fields in table.items():
            items = list(fields.items())
            rng.shuffle(items)
            blocks.append((f"[{r}]\n" if multi else "") + separator.join(k + joiner + v for k, v in items))
        body = "\n\n".join(blocks)

        def read(text):
            if multi:
                text, = (b.partition("\n")[2] for b in text.split("\n\n") if b.startswith(f"[{row}]\n"))
            return dict(item.split(joiner, 1) for item in text.split(separator))[key]
    return _pair(rng, "field", question, body, target, donor, read)


# Subject type, requested value type, question phrase, sentence variants.
_SCENES = (
    ("person", "id", "the tracking number for {s}",
     ("{s} sent a parcel with tracking number {v}", "Tracking number {v} belongs to {s}",
      "For {s}, the tracking number is {v}")),
    ("person", "place", "the meeting point for {s}",
     ("{s} will meet us at {v}", "Meet {s} at {v}", "The meeting point for {s} is {v}")),
    ("person", "time", "the departure time for {s}",
     ("{s} leaves at {v}", "At {v}, {s} will depart", "We expect {s} to leave at {v}")),
    ("person", "word", "the project assigned to {s}",
     ("{s} joined the {v} project", "We assigned {s} to project {v}", "Project {v} went to {s}")),
    ("person", "color", "the label color requested by {s}",
     ("{s} asked for labels in {v}", "Please print the labels for {s} in {v}", "{s} wants the color {v}")),
    ("place", "person", "the contact for {s}",
     ("Contact {v} about {s}", "{v} is the contact for {s}", "For {s}, please call {v}")),
    ("place", "count", "the number of boxes at {s}",
     ("We stored {v} boxes at {s}", "{s} has {v} boxes in stock", "At {s} we counted {v} boxes")),
    ("place", "date", "the inspection date for {s}",
     ("Inspect {s} on {v}", "The inspection at {s} is set for {v}", "On {v} we inspect {s}")),
    ("word", "person", "the lead for team {s}",
     ("{v} leads team {s}", "Team {s} is led by {v}", "The new lead for team {s} is {v}")),
    ("word", "time", "the restart time of server {s}",
     ("Server {s} restarted at {v}", "At {v}, server {s} restarted", "We restarted {s} at {v}")),
    ("word", "id", "the build tag for {s}",
     ("We tagged {s} as {v}", "The build tag for {s} is {v}", "Build tagged {v} was deployed to {s}")),
    ("id", "size", "the file size of {s}",
     ("File {s} occupies {v}", "The size of {s} is {v}", "We saved {s}, a file of {v}")),
    ("id", "person", "the person assigned to ticket {s}",
     ("Ticket {s} went to {v}", "{v} took ticket {s}", "We assigned ticket {s} to {v}")),
    ("id", "place", "the destination of shipment {s}",
     ("Shipment {s} is headed to {v}", "Send shipment {s} to {v}", "The destination for {s} is {v}")),
)
_PROSE_QUESTIONS = (
    "What is {}? Copy the exact text only.",
    "From these notes, give me {}. No explanation.",
    "I need {}. Answer with the value alone.",
    "Find {} in the message. Preserve the spelling and punctuation.",
    "Return only {} as written.",
    "According to the update, what is {}? Give only the answer.",
    "Look up {}. Do not add any other words.",
)


@lru_cache(maxsize=None)
def _sentence_pattern(template: str) -> re.Pattern:
    pattern = re.escape(template).replace(r"\{s\}", "(?P<subject>.+?)").replace(r"\{v\}", "(?P<value>.+?)")
    return re.compile(pattern)


def _prose(rng: Random) -> Pair:
    subject_type, kind, request, variants = rng.choice(_SCENES)
    n = rng.randint(2, 5)
    subjects = [_value(rng, subject_type) for _ in range(n)]
    if any(a in b for i, a in enumerate(subjects) for j, b in enumerate(subjects) if i != j):
        raise _Collision
    values = [_value(rng, kind) for _ in subjects]
    i, j = rng.sample(range(n), 2)
    if values[i] == values[j]:
        raise _Collision
    question = rng.choice(_PROSE_QUESTIONS).format(request.format(s=subjects[i]))
    separator = rng.choice((" ", " ", "\n", "\n- "))
    repeated = rng.choice((None, None, rng.choice(variants)))
    sentences = [(repeated or rng.choice(variants)).format(s=s, v=v) + "." for s, v in zip(subjects, values)]
    body = ("- " if separator == "\n- " else "") + separator.join(sentences)

    def read(text):
        facts = {}
        for sentence in text.removeprefix("- ").removesuffix(".").split("." + separator):
            match, = (m for t in variants if (m := _sentence_pattern(t).fullmatch(sentence)))
            facts[match["subject"]] = match["value"]
        return facts[subjects[i]]
    return _pair(rng, "prose", question, body, values[i], values[j], read)


# Use only these trusted functions for probes. Generated source is parsed, never run.
def _total(numbers):
    total = 0
    for number in numbers:
        total += number
    return total


def _first(items):
    if not items:
        return None
    return items[0]


def _last(items):
    if not items:
        return None
    return items[-1]


def _even(numbers):
    return [n for n in numbers if n % 2 == 0]


def _odd(numbers):
    return [n for n in numbers if n % 2 != 0]


def _positive(numbers):
    return [n for n in numbers if n > 0]


def _reverse(items):
    return items[::-1]


def _unique(items):
    seen = set()
    result = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def _square(numbers):
    return [n * n for n in numbers]


def _double(numbers):
    return [2 * n for n in numbers]


def _ascending(items):
    return sorted(items)


def _descending(items):
    return sorted(items, reverse=True)


def _lower(text):
    return text.lower()


def _upper(text):
    return text.upper()


def _trim(text):
    return text.strip()


def _words(text):
    return text.split()


_NUMBERS = [3, -2, 0, 3, 4]
_TEXT = "  Blue fog  "
_PROGRAMS = (
    (_total, _NUMBERS, 8, "adds up the numbers", "returns the sum of the input values"),
    (_first, _NUMBERS, 3, "returns the first item or None if empty", "gets the first element"),
    (_last, _NUMBERS, 4, "returns the last item or None if empty", "gets the final element"),
    (_even, _NUMBERS, [-2, 0, 4], "keeps only even numbers", "selects values divisible by two"),
    (_odd, _NUMBERS, [3, 3], "keeps only odd numbers", "filters out the even integers"),
    (_positive, _NUMBERS, [3, 3, 4], "keeps only positive numbers", "removes all values at or below zero"),
    (_reverse, _NUMBERS, [4, 3, 0, -2, 3], "reverses the input order", "returns the items in reverse order"),
    (_unique, _NUMBERS, [3, -2, 0, 4], "keeps the first occurrence of each item", "drops duplicate items"),
    (_square, _NUMBERS, [9, 4, 0, 9, 16], "squares each number", "multiplies each input value by itself"),
    (_double, _NUMBERS, [6, -4, 0, 6, 8], "doubles each number", "multiplies every number by two"),
    (_ascending, _NUMBERS, [-2, 0, 3, 3, 4], "sorts in ascending order", "sorts the items from low to high"),
    (_descending, _NUMBERS, [4, 3, 3, 0, -2], "sorts in descending order", "sorts the items from high to low"),
    (_lower, _TEXT, "  blue fog  ", "converts text to lowercase", "makes the letters lowercase"),
    (_upper, _TEXT, "  BLUE FOG  ", "converts text to uppercase", "makes the letters uppercase"),
    (_trim, _TEXT, "Blue fog", "strips whitespace from both ends", "removes leading and trailing whitespace"),
    (_words, _TEXT, ["Blue", "fog"], "splits text into words", "splits a string on whitespace"),
)
_CODE_QUESTIONS = (
    "Which Python function {}? Reply with the name only.",
    "Give the exact identifier of the function that {}.",
    "Find the function that {}. Copy its name, without parentheses.",
    "What is the name of the function that {}? No explanation.",
    "Return only the name of the function that {}.",
)


def _signature(node: ast.FunctionDef) -> str:
    node.name = "_"
    return ast.dump(node)


@lru_cache(maxsize=1)
def _catalog():
    catalog = {}
    for function, sample, result, *descriptions in _PROGRAMS:
        if function(sample) != result:
            raise ValueError(f"Probe failed for {function.__name__}")
        source = inspect.getsource(function).strip()
        node, = ast.parse(source).body
        catalog[_signature(node)] = (source[source.index("("):], descriptions)
    if len(catalog) != len(_PROGRAMS):
        raise ValueError("Duplicate function bodies")
    return catalog


def _definitions(text: str) -> dict[str, str]:
    definitions = {}
    for node in ast.parse(text).body:
        if not isinstance(node, ast.FunctionDef):
            raise ValueError("Unexpected Python statement")
        name = node.name
        signature = _signature(node)
        if signature not in _catalog() or signature in definitions or name in definitions.values():
            raise ValueError("Unknown or ambiguous definition")
        definitions[signature] = name
    return definitions


def _code(rng: Random) -> Pair:
    catalog = _catalog()
    n = rng.randint(2, 4)
    keys = rng.sample(list(catalog), n)
    names = []
    for word in rng.sample(_WORDS, n):
        name = word.lower()
        names.append(rng.choice((name, "apply_" + name, name + "_fn", "step_" + name,
                                 f"f{rng.randrange(1000):03d}", "run" + word)))
    if len(set(names)) < n:
        raise _Collision
    body = "\n\n".join(f"def {name}{catalog[k][0]}" for k, name in zip(keys, names))
    if n > 2 and rng.random() < 0.25:
        # The anchor must keep its name across both versions.
        direction, delta = rng.choice((("before", -1), ("after", 1)))
        anchor = rng.randrange(1, n) if delta < 0 else rng.randrange(n - 1)
        i = anchor + delta
        j = rng.choice([k for k in range(n) if k not in (i, anchor)])
        question = f"Which function is defined immediately {direction} `{names[anchor]}`? Give its name only."

        def read(text):
            order = list(_definitions(text).values())
            return order[order.index(names[anchor]) + delta]
    else:
        i, j = rng.sample(range(n), 2)
        question = rng.choice(_CODE_QUESTIONS).format(rng.choice(catalog[keys[i]][1]))

        def read(text):
            return _definitions(text)[keys[i]]
    if rng.choice((True, False)):
        question = question.replace("Python function", "function")
        resolve = read
        body = f"```python\n{body}\n```"

        def read(text):
            return resolve(text.removeprefix("```python\n").removesuffix("\n```"))
    return _pair(rng, "code", question, body, names[i], names[j], read)


def records(seed: int) -> Iterator[Pair]:
    """Yield infinite original/swapped pairs, one of each category per shuffled block."""
    rng = Random(seed)
    generators = [_field, _prose, _code]
    while True:
        rng.shuffle(generators)
        for make in generators:
            for _ in range(100):
                try:
                    pair = make(rng)
                except _Collision:
                    continue
                yield pair
                break
            else:
                raise RuntimeError(f"Could not sample a distinct {make.__name__} pair")
