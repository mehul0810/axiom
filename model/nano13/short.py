"""Short literal copies. Change the text or ask for a different displayed item."""

import random
import string

from .bindings import _Resample, _validate


_WORDS = (
    "acorn basil birch bloom blue breeze brook brush cedar clay cloud dawn drift dune "
    "dust fern field fire flame glass gold harbor hazel hill ink jade kite lake light "
    "lime maple mist moon moss oak ocean orbit paper peach pine pink plum pond reed "
    "river rock rose sand sea shell silk sky snow soap soil star stone sun tide tree "
    "wood wool yellow 雪 mañana café été Zürich 京都 마을 Αθήνα"
).split()
_DIRECT = (
    "Repeat", "Echo", "Copy", "Say", "Reply with", "Return only", "Write exactly",
    "Repeat exactly", "Copy this", "Give me just this", "Echo without changing the case",
    "Repeat the following verbatim", "Please echo this back", "Type this exactly as shown",
)
_MARKS = (
    ('"', '"', "quotes"), ("'", "'", "single quotes"), ("“", "”", "quotation marks"),
    ("`", "`", "backticks"), ("[", "]", "square brackets"), ("(", ")", "parentheses"),
    ("<", ">", "angle brackets"), ("{", "}", "braces"),
)
_POSITIONS = ("first", "second", "third", "fourth")
_LABELS = ("red blue gold green", "A B C D", "north west east south", "name tag id code")


def _values(rng, size):
    words = rng.sample(_WORDS, size)
    style = rng.randrange(10)
    case = rng.choice((str, str.capitalize, str.upper, str.lower))
    if style < 2:
        return [case(word) for word in words]
    if style < 4:
        join = rng.choice(("", "", "_"))
        return [case(w) + join + x.title() for w, x in zip(words, rng.sample(_WORDS, size))]
    if style == 4:
        length = rng.randint(2, 9)
        return ["".join(rng.choices(string.ascii_letters + string.digits, k=length)) for _ in words]
    if style == 5:
        width = rng.randint(2, 6)
        return [str(n).zfill(width) for n in rng.sample(range(10**width), size)]
    if style == 6:
        sep = rng.choice(("-", "_", "/", ":", ".", "#", "", "+"))
        return [case(w[:3]) + sep + f"{rng.randrange(1000):03}" for w in words]
    if style == 7:
        ext = rng.choice(("txt", "log", "csv", "js", "tar.gz", "png", "md", "py"))
        suffix = rng.choice(("", "_final", "-v2", ".test"))
        return [case(w) + suffix + "." + ext for w in words]
    if style == 8:
        frame = rng.choice(("{}!", "{}?", "#{}", "@{}", "{}...", "{}++", "ok, {}.", "{}: 100%"))
        return [frame.format(case(w)) for w in words]
    count = rng.randint(2, 6)
    return [case(" ".join(rng.sample(_WORDS, count))) for _ in words]


def _pair(rng):
    style = rng.randrange(10)
    count = 1 if style < 7 else rng.randint(2, 4)
    values = _values(rng, count + 1)
    if len(set(v.casefold() for v in values)) != len(values):
        raise _Resample("duplicate choices")

    first = rng.randrange(count)
    other = first
    if count > 1 and rng.getrandbits(1):
        other = (first + rng.randrange(1, count)) % count
    before = bool(rng.getrandbits(1))
    join = rng.choice((" ", "\n"))
    left = right = label_sep = ""
    suffix = ""
    row_sep = rng.choice((" | ", " ; ", "\n"))
    labels = _POSITIONS[:count]
    if style < 4:
        before = True
        query = rng.choice(_DIRECT)
        if len(query.split()) > 2 or rng.getrandbits(1):
            query += ":"
    elif count == 1:
        left, right, name = rng.choice(_MARKS)
        if rng.getrandbits(1):
            query = rng.choice((
                "Copy the text inside the {}.", "What is between the {}?",
                "Repeat only the text inside the {}.", "Return the contents without the {}.",
            )).format(name)
        else:
            before = True
            query = rng.choice(("Write", "Copy", "Repeat", "Echo", "Type", "Return", "Transcribe"))
            suffix = rng.choice((" exactly.", " verbatim.", " without the {}.", " as is.",
                                 " without any other words.", " and nothing else.")).format(name)
            query += " the contents of"
    elif style == 7:
        query = rng.choice(("Copy the {} item.", "Return only the {} entry.", "What is the {} item?"))
    else:
        labels = rng.sample(rng.choice(_LABELS).split(), count)
        label_sep = rng.choice((": ", " = ", " -> "))
        query = rng.choice(("Copy the value for {}.", "What is the value of {}?", "Return just the {} field."))
    if count > 1:
        join = "\n\n" if row_sep == "\n" else "\n"

    pair = []
    for index in (first, other):
        if pair and first == other:
            values[index] = values[-1]
        rows = [((key + label_sep) if label_sep else "") + left + value + right
                for key, value in zip(labels, values)]
        evidence = row_sep.join(rows)
        question = query.format(labels[index])
        prompt = join.join((question, evidence) if before else (evidence, question)) + suffix
        # Recover the selected span from the displayed text, including any punctuation.
        body = prompt.removeprefix(question + join).removesuffix(suffix) if before else prompt.removesuffix(join + question)
        cells = body.split(row_sep)
        if label_sep:
            recovered = dict(cell.split(label_sep, 1) for cell in cells)
        else:
            recovered = dict(zip(labels, (c.removeprefix(left).removesuffix(right) for c in cells)))
        if len(cells) != count or recovered != dict(zip(labels, values)):
            raise ValueError("rendered choices differ from source")
        answer = recovered[labels[index]]
        _validate(prompt, answer)
        pair.append(("short", prompt, answer))
    return tuple(pair)


def records(seed):
    """Yield a reproducible stream without touching global RNG state."""
    rng = random.Random(seed)
    while True:
        for _ in range(32):
            try:
                pair = _pair(rng)
            except _Resample:
                continue
            yield pair
            break
        else:
            raise RuntimeError("failed to draw an unambiguous short pair")
