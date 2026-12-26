"""Paired lookup examples. Change either the question or one displayed fact."""

from functools import lru_cache
from itertools import cycle
import random
import re
import string
from typing import NamedTuple


_TOKEN = re.compile(r"\w+|[^\w\s]")
_PEOPLE = "Ruth Bao Imani Tomás Vi Hana Kenji Anya Oskar Jo Yusuf Mara René Ravi Suki Nina Kai Zora".split()
_TEAMS = "Elm Finch Nightfall Ash Quartz Birch Lagoon Robin Coral Sparrow Walnut Reed Dune Fern Bramble".split()
_FIELDS = (
    "trace job task event build run node request tenant shard session batch".split(),
    "rack pallet bin aisle zone depot bay shelf box unit tray crate".split(),
    "series reference category alias title edition label collection section volume issue imprint".split(),
    "source target archive draft preview original copy export local remote primary backup".split(),
)
_LABELS = (
    "order ID", "tracking ID", "cart ID", "return ID", "invoice ID", "payment ID",
    "product ID", "warehouse ID", "delivery ID", "shipment ID", "item ID", "vendor ID",
)
_PLACES = (
    "the ferry terminal", "a quiet corner upstairs", "the main office", "Central Park",
    "the north gate", "Maple Street", "the old bookshop", "a small café by the canal",
    "King's Cross", "the visitor centre", "the library", "the hotel lobby",
    "the steps of the town hall", "Platform 6", "the food court", "the fountain",
    "Pier 14", "the bus stop", "the end of the pier", "the art gallery",
)
_PHRASES = (
    "dusty rose", "garden tools", "Lost and Found", "a spare key", "copper wire",
    "notes for Friday", "spring planting", "black tea", "late checkout", "the blue hour",
    "rain on the roof", "north by northwest", "peaches and cream", "a change of plans",
    "more time to think", "Best in Show", "an empty chair", "the last train home",
    "A Walk in the Woods", "take the long way around", "mint green", "first light",
    "a pair of shoes by the door", "the little red boat at the end of the pier",
)
_WORDS = "tulip reef signal atlas button salt comet sky ridge candle tide compass shell frost slate pebble ivory axiom drift".split()
_UNICODE = "mañana λήξη Zürich 漢字 skål Jiří नीला 봄빛 Łódź نور crème Straße София 茶屋 Björk naïve 東京 水色 cây Αθήνα".split()
_SYLLABLES = "vo tor ny kel sta vin pa lu fe za qui dra mil ly bro che ra bo shu".split()


def _values(rng, count):
    """Draw the whole group from one distribution, including the replacement."""
    kind = rng.randrange(10)
    if kind < 3:
        pool = (_WORDS, _PHRASES, _UNICODE)[kind]
        if count == 2:  # Standalone copying has no other context to vary.
            return [f"{s}-{n}" for s, n in zip(rng.sample(pool, 2), rng.sample(range(1000), 2))]
        return rng.sample(pool, count)
    case = rng.choice((str.upper, str.lower, str.capitalize, str))
    if kind == 3:
        size = rng.randint(2, 4)
        return [case("".join(rng.choices(_SYLLABLES, k=size))) for _ in range(count)]
    if kind == 4:
        width = rng.randint(2, 6)
        return [str(i).zfill(width) for i in rng.sample(range(10**width), count)]
    if kind < 7:
        width = rng.choice((2, 3, 4, 6, 8))
        alphabet = string.ascii_letters + string.digits
        return [case("".join(rng.choices(alphabet, k=width))) for _ in range(count)]
    sep = rng.choice(("-", "_", "/", ".", ":", "+", "#"))
    prefix = "".join(rng.choices(string.ascii_letters, k=rng.randint(1, 4)))
    suffix = rng.choice(("", sep + rng.choice(string.ascii_letters), sep + "v2"))
    # Shared prefix and suffix make copying just the distinctive digits insufficient.
    return [case(f"{prefix}{sep}{i:03}{suffix}") for i in rng.sample(range(1000), count)]


class _Form(NamedTuple):
    row: str
    query: str
    join: str = "\n"
    start: str = ""
    end: str = ""
    two_only: bool = False
    locations: bool = False
    query_first: bool = False


def _record(rng):
    kind = rng.randrange(4)
    if kind < 2:
        keys = _LABELS if kind == 0 and rng.randrange(3) == 0 else rng.choice(_FIELDS)
        case = rng.choice((str.title, str.lower, str.upper))
        keys = [case(key) for key in keys]
        query = rng.choice((
            "{k}?", "Value for {k}?", "What's in the {k} field?",
            "Read {k}.", "Extract {k} exactly as written.", "Please return just {k}.",
            "Look up the entry named {k} and give me its value, including punctuation.",
        ))
        if kind == 0:
            row = rng.choice(("{k}: {v}", "{k} = {v}", "{k} → {v}", "{k} [{v}]", "{k} => {v}"))
            return keys, _Form(row, query, rng.choice(("\n", " | ", " ; ", ", ")))
        return keys, rng.choice((
            _Form('{k}="{v}"', query, "  ", "[info] "),
            _Form('"{k}": "{v}"', query, ", ", "{", "}"),
            _Form("<{k}>{v}</{k}>", query, "\n", "<entry>\n", "\n</entry>"),
            _Form("{k}='{v}'", query, "  ", "09:42:17 DEBUG "),
        ))
    name, keys = rng.choice((("person", _PEOPLE), ("team", _TEAMS)))
    field = rng.choice(("tag", "alias", "code", "label"))
    query = rng.choice((
        "What is {k}'s FIELD?", "{k} / FIELD?", "Give me the FIELD for {k}.",
        "Find {k} in the table. Copy only the FIELD column for that row.",
    )).replace("FIELD", field)
    columns = [(name, "{k}"), (field, "{v}")]
    if kind == 3:
        columns.append((rng.choice(("ref", "group", "badge", "zone")), "{other}"))
    rng.shuffle(columns)
    sep = rng.choice(("\t", ",", " | ", "  "))
    header = sep.join(title for title, _ in columns)
    return keys, _Form(sep.join(cell for _, cell in columns), query, start=header + "\n")


def _note(rng):
    style = rng.randrange(10)
    if style == 0:
        # A single marked span needs no key. The pair changes only the span.
        return [""], rng.choice((
            _Form("{v}", "Copy exactly:", query_first=True), _Form("“{v}”", "Repeat", query_first=True),
            _Form("[{v}]", "What's between the brackets?"),
            _Form("`{v}`", "Return just the text inside the backticks."),
        ))
    if style < 3:
        return _PEOPLE, rng.choice((
            _Form("{k} waited at {v}", "Where did {k} wait?", ", while ", "After lunch, ", ".",
                  two_only=True, locations=True),
            _Form("{k} met us at {v}", "Where did we meet {k}?", ". ", "", ".", locations=True),
            _Form("{k} was last seen at {v}", "Where was {k} last seen?", ". ", "", ".", locations=True),
        ))
    if style < 5:
        return _TEAMS, rng.choice((
            _Form("“{v}” for {k}", "Which label goes with {k}?", ", ", "I wrote down ", "."),
            _Form("Team {k} picked “{v}”", "What did Team {k} pick?", ". ", "", "."),
            _Form("{k} got the tag {v}", "What's the tag for {k}?", ", and ", "Looks like ", ".", two_only=True),
        ))
    return _PEOPLE, rng.choice((
        _Form("{k} chose {v}", "What did {k} choose?", ", but ", "", ".", two_only=True),
        _Form("{k}'s card says “{v}”", "Read the text on {k}'s card.", ". ", "", "."),
        _Form("I saved {v} under {k}", "What did I save under {k}?", ". ", "", "."),
        _Form("{v} belongs to {k}", "Which one belongs to {k}?", ", and ", "As I recall, ", ".", two_only=True),
        _Form("{k} wrote '{v}'", "What did {k} write?", ". ", "", "."),
        _Form("{k} uses {v}", "Which alias does {k} use?", ", whereas ", "For the game, ", ".", two_only=True),
        _Form("I gave {k} the code {v}", "{k}'s code?", ". ", "", "."),
        _Form("{k} sent me “{v}”", "Copy just the message from {k}.", ". ", "", "."),
    ))


@lru_cache(maxsize=128)
def _pattern(row):
    pattern = re.escape(row)
    for name in ("k", "v", "other"):
        marker = re.escape("{" + name + "}")
        pattern = pattern.replace(marker, f"(?P<{name}>.+?)", 1)
        pattern = pattern.replace(marker, f"(?P={name})")
    return re.compile(pattern)


def _read(form, evidence):
    """Recover the bindings from displayed text without consulting the source rows."""
    if not evidence.startswith(form.start) or not evidence.endswith(form.end):
        raise ValueError("wrong evidence framing")
    body = evidence[len(form.start):len(evidence) - len(form.end)]
    bindings = {}
    for row in body.split(form.join):
        match = _pattern(form.row).fullmatch(row)
        if not match:
            raise ValueError("malformed row")
        key = match.groupdict().get("k", "")
        if key in bindings:
            raise ValueError("ambiguous key")
        bindings[key] = match["v"]
    return bindings


class _Resample(ValueError):
    """A valid layout may draw colliding strings or exceed the token budget."""


def _validate(prompt, answer):
    start = prompt.find(answer)
    if start < 0 or prompt.find(answer, start + 1) >= 0:
        raise _Resample("answer must occur exactly once")
    if not 1 <= len(_TOKEN.findall(answer)) <= 12 or len(_TOKEN.findall(prompt)) >= 192:
        raise _Resample("token budget")
    end = start + len(answer)
    if (answer != answer.strip() or re.search(r"\w\w", prompt[max(0, start - 1):start + 1])
            or re.search(r"\w\w", prompt[end - 1:end + 1])):
        raise _Resample("partial token")


def _pair(rng, category):
    keys, form = _record(rng) if category == "record" else _note(rng)
    direct = len(keys) == 1
    count = 1 if direct else rng.choice((2, 2, 3, 3, 4, 5, 6, 8))
    if form.two_only:
        count = 2
    keys = rng.sample(keys, count)
    extra = "{other}" in form.row
    size = count * (2 if extra else 1) + 1
    values = rng.sample(_PLACES, size) if form.locations else _values(rng, size)
    if len(set(values)) != size:
        raise _Resample("duplicate value")
    first = rng.randrange(count)
    second = first
    if not direct and rng.getrandbits(1):
        second = (first + rng.randrange(1, count)) % count
    ask_first = form.query_first or bool(rng.getrandbits(1))
    joins = ("\n", "\n\n", " ") if category == "note" else ("\n", "\n\n")
    join = " " if direct else rng.choice(joins)
    examples = []
    for index in (first, second):
        if examples and second == first:
            values[first] = values[-1]
        lines = [form.row.format(k=k, v=values[i], other=values[count + i] if extra else "")
                 for i, k in enumerate(keys)]
        evidence = form.start + form.join.join(lines) + form.end
        recovered = _read(form, evidence)
        if recovered != dict(zip(keys, values)):
            raise ValueError("rendered facts differ from source")
        answer = recovered[keys[index]]
        question = form.query.format(k=keys[index])
        prompt = join.join((question, evidence) if ask_first else (evidence, question))
        _validate(prompt, answer)
        examples.append((category, prompt, answer))
    return tuple(examples)


def records(seed):
    """Yield deterministic pairs of (category, prompt, answer), alternating categories."""
    rng = random.Random(seed)
    for category in cycle(("record", "note")):
        for _ in range(32):
            try:
                pair = _pair(rng, category)
            except _Resample:
                continue
            yield pair
            break
        else:
            raise RuntimeError("failed to draw an unambiguous pair")
