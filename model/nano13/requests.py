"""Paired prose requests with explicit types and optional field lists."""
import json
import random

from model.nano12.spans import LIMIT, WORD
from . import values as v
from .structured import token

# The same position in each scenario accepts the same type of value.
SCENARIOS = {
    "shipment": "recipient destination tracking_id boxes weight insured note",
    "booking": "guest venue reference nights rate confirmed preference",
    "report": "author title report_id pages rating published subtitle",
    "order": "customer product sku quantity price prepaid comment",
    "event": "organizer location passcode capacity fee private description",
    "project": "lead title project_code members budget archived summary",
}
PEOPLE = "León Bea Jin Irina Miko Leo Marta İpek Kai Luis Asha Noor".split()
LABELS = ("Summit", "South Bay", "Cedar Grove", "São Paulo", "Dawn", "Level 3",
          "North Hill", "Cloud Nine", "Lake View", "Spring", "Blue Ridge", "West End")


def _choices(rng):
    code = rng.choice(("00", "A-", "R_", "0", ""))
    return (PEOPLE, LABELS, [code + str(n) for n in rng.sample(range(1000), 2)],
            range(1, 250), [n / 10 for n in rng.sample(range(1, 5000), 2)],
            (True, False), (None, "null", "false", "true", "on hold", "no changes", "OK"))


def _render(instruction, tool, body, fields, pattern, separator, quote):
    parts, tags = [], []

    def add(text, role=v.SKIP):
        parts.append(text)
        size = len(WORD.findall(text))
        if role:
            tags.append([role, size - 1])
            size -= 1
        tags.extend([v.SKIP, 0] for _ in range(size))

    before, _, after = instruction.partition("@")
    add(before)
    if tool:
        add(tool, v.TOOL)
    add(after)
    add(body)
    for i, (key, value) in enumerate(fields.items()):
        if i:
            add(" and " if separator == ", " and i == len(fields) - 1 else separator)
        left, middle, right = pattern.split("@")
        add(left.capitalize() if i == 0 else left)
        add(key, v.KEY)
        add(middle)
        edge, text, role = token(value, quote)
        add(edge)
        add(text, role)
        add(edge)
        add(right)
    add(".")
    prompt = "".join(parts)
    expected = v.compact(dict(name=tool, arguments=fields) if tool else fields)
    words = list(WORD.finditer(prompt))
    if (len(tags) != len(words) or len(tags) > LIMIT or v.decode(prompt, words, tags) != expected
            or v.compact(json.loads(expected)) != expected):
        raise ValueError("Invalid typed request")
    return "call" if tool else "request", prompt, expected, tags


def records(seed):
    rng = random.Random(seed)
    pick = rng.choice
    for i in range(100_000):
        topic = pick(tuple(SCENARIOS))
        names = SCENARIOS[topic].split()
        pools = _choices(rng)
        indices = rng.sample(range(len(names)), rng.randint(1, 5))
        if rng.random() < .25:
            names[pick(indices)] = pick(("field", "attr", "extra")) + "_" + str(rng.randrange(1000))
        fields = {names[j]: pick(pools[j]) for j in indices}
        change = pick(indices)
        key = names[change]
        replacement = pick([x for x in pools[change] if x != fields[key]])
        tool = None
        if i % 2:
            tool = pick(("create", "update", "save", "submit", "add", "register")) + "_" + topic
            instruction = pick((
                "For this {topic}, call @ and return only JSON with name and arguments.",
                'Give me the JSON call for @ in the form {{"name":...,"arguments":{{...}}}}.',
                "Prepare a call to @. Put its name and arguments in a JSON object.",
                "Use the function @ with the following inputs. Respond in JSON using name and arguments.",
            ))
        else:
            instruction = pick((
                "Can you put this {topic} into a JSON object?",
                "I need a single JSON object for the {topic}.",
                "Please return these details as JSON without any commentary.",
                "Use the following information to write a JSON record for this {topic}.",
            ))
        body = pick((" ", "\n", " Here are the details. ", " Use these values. ",
                     " Required fields: " + ", ".join(fields) + ". "))
        pattern = pick(("set @ to @", "@ is @", "make @ equal to @", "@ = @", "@: @",
                        "use @ with value @", "the value of @ is @", "“@” should be @"))
        separator = pick((", ", ", ", "; ", "\n"))
        quote = pick(('"', '"', "'"))

        def render(data):
            return _render(instruction.format(topic=topic), tool, body, data, pattern, separator, quote)

        yield render(fields), render({**fields, key: replacement})
