"""Original procedural examples and sparse logistic training for typed calls."""
from __future__ import annotations

import ast
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re

from . import calls

# Each row is a distinct operation with typed arguments. A slash separates
# alternative names for the same role. A tilde introduces a natural cue.
_TRAIN = (
    ("crates.route", "Move crates", "source/origin/from_city~from:str destination/target/to_city~to:str count/quantity~crates:int priority:bool=False"),
    ("reassign", "Reassign folders", "old_team/sender~from:str new_team/recipient~to:str folders~folders:int"),
    ("path.connect", "Connect stations", "start/source~from:str end/destination~to:str duration~minutes:int mode:str='auto'"),
    ("mixer.blend", "Mix the dyes", "base:str pigment:str volume~liters:float drops~drops:int"),
    ("make_labels", "Print labels", "text/title:str copies/amount~copies:int width~wide:float preview:bool=False"),
    ("draft", "Draft the bulletin", "subject:str author~by:str language~in:str public:bool=False"),
    ("terrace.plant", "Plant seedlings", "species:str rows~rows:int columns~columns:int spacing~apart:float"),
    ("configure", "Configure recording", "channel:str rate~fps:int stereo:bool=True"),
    ("drums.set_beat", "Set percussion", "tempo~bpm:int beats~beats:int repeat:bool=False"),
    ("combine", "Combine quantities", "first/a/left:float second/b/right:float"),
    ("slice_roll", "Cut a roll", "length~long:float width~wide:float pieces~pieces:int"),
    ("join_words", "Join the words", "left:str right:str separator:str='space'"),
    ("parcel.tag", "Tag the parcel", "label:str color:str fragile:bool=False"),
    ("inventory.add", "Stock the shelf", "item/name:str quantity/count~units:int location~at:str"),
    ("hold_table", "Hold a table", "name/guest~for:str people/size~people:int patio:bool=False"),
    ("studio.resize", "Resize the canvas", "width:int height:int preserve_ratio:bool=True"),
    ("read_scale", "Read the scale", "weight:float"),
    ("music.find", "Find the recording", "artist~by:str track/title:str limit:int=10"),
    ("wall.paint", "Paint the wall", "color:str"),
    ("catalog.lookup", "Look up entries", "query:str limit~results:int=5 exact:bool=False"),
)
_DEV = (
    ("vault.ship", "Ship samples", "origin~from:str destination~to:str samples~samples:int sealed:bool=False"),
    ("grove.set_plot", "Set plot dimensions", "depth:float breadth:float plots~plots:int"),
    ("sketch.rename", "Rename the sketch", "old_name~from:str new_name~to:str"),
    ("shelter.reserve", "Reserve a hut", "visitor~for:str nights~nights:int heated:bool=True"),
    ("stamp", "Stamp the design", "pattern:str marks~marks:int glossy:bool=False"),
    ("notebook.entry", "Record a result", "value:float topic:str"),
)
_NAMES = ("Marlo", "Ren", "Isla", "Rumi", "Anika", "Quinn", "Emery", "Noor", "Jonas")
_PLACES = ("Bay End", "Hill Top", "Crane", "Nova Bay", "Tamar", "Oak Ridge", "Aster", "Pine")
_THINGS = ("indigo", "bronze", "ivory", "clay", "lavender", "olive", "silver", "rose", "jade", "amber")
_TITLES = ("Winter Drift", "Rain Forest", "Open Water", "Next Season", "Lost Echo", "Deep Sky")
_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
_FRAMES = (
    "Use {sig}. {body}. Return just the call.",
    "{body}. The available function is {sig}.",
    "Write a Python invocation for {sig}\nRequest: {body}.",
    "Please {body}.\nSignature: {sig}",
    "Function: {sig}\n{body}.",
    "{sig} — {body}.",
    "Given `{sig}`, {body}.",
)
_DEV_FRAMES = ("How would I call {sig} to do this? {body}.", "{body}! Use this interface: {sig}")


def _value(rng, role, kind, cue, dev):
    if kind == "bool":
        return rng.choice((True, False))
    if kind == "float":
        return rng.randint(2, 225) / 4
    if kind == "int":
        return rng.randint(1, 52)
    if role in ("name", "guest", "visitor", "artist", "author", "recipient", "sender"):
        pool = _NAMES
    elif cue in ("to", "from", "at"):
        pool = _PLACES
    elif role in ("title", "subject", "text", "label", "query", "track"):
        pool = _TITLES
    elif role == "language":
        pool = ("Swedish", "Hindi", "French", "Portuguese", "German")
    elif role == "separator":
        return rng.choice(("::", " / ", "-"))
    else:
        pool = _THINGS
    # Development includes novel entities, not just held-out operation names.
    return rng.choice(pool[-3:] if dev else pool[:-3])


def _make(rng, dev):
    name, action, description = rng.choice(_DEV if dev else _TRAIN)
    signature, values, phrases = [], {}, []
    style = rng.choice(("natural", "natural", "label", "assignment", "reverse", "ordered"))
    for spec in description.split():
        key, annotation = spec.split(":")
        aliases, _, cue = key.partition("~")
        role = rng.choice(aliases.split("/"))
        kind, _, default = annotation.partition("=")
        signature.append(role + ": " + annotation)
        if default and rng.random() < .58:
            continue
        value = _value(rng, role, kind, cue, dev)
        if value in values.values():
            return None
        values[role] = value
        label = role.replace("_", " ")
        word = str(value)
        if kind == "str" and (role == "separator" or rng.random() < .55):
            word = rng.choice([repr(value), json.dumps(value)])
        if kind == "bool":
            word = rng.choice(("true", "yes", "on", "enabled") if value else ("false", "no", "off", "disabled"))
        if kind == "int" and value < 10 and rng.random() < .45:
            word = _WORDS[value]
        if kind == "float" and value.is_integer() and rng.random() < .7:
            word = str(int(value))
        if style == "ordered" and not default:
            phrase = word
        elif style == "assignment":
            phrase = f"{role}={word}"
        elif style == "reverse":
            phrase = f"{word} for {label}"
        elif style == "natural" and cue:
            phrase = f"{cue} {word}" if kind == "str" else f"{word} {cue}"
        elif style == "natural" and kind == "bool":
            phrase = ("enable " if value else "disable ") + label
        else:
            phrase = rng.choice((f"{label}: {word}", f"{label} is {word}", f"{label} {word}"))
        phrases.append(phrase)
    if style != "ordered":
        rng.shuffle(phrases)
    separator = rng.choice((", ", " and ", "; "))
    body = action + (" with " if style != "natural" else " ") + separator.join(phrases)
    sig = name + "(" + ", ".join(signature) + ")"
    prompt = rng.choice(_DEV_FRAMES if dev else _FRAMES).format(sig=sig, body=body)
    answer = name + "(" + ", ".join(f"{k}={v!r}" for k, v in values.items()) + ")"
    return prompt, answer


def _verify(prompt, answer, dev):
    """Read back the rendered declaration, call and clauses independently.

    Only the original operation definitions are shared. Never use predictions,
    generator value maps or the inference tokenizer as evidence of alignment.
    """
    match = re.search(r"(\w+(?:\.\w+)*)\(([^()]+)\)", prompt)
    if not match:
        raise ValueError("missing declaration")
    op, action, specs = next(row for row in (_DEV if dev else _TRAIN) if row[0] == match[1])
    expr = ast.parse(answer, mode="eval").body
    if not isinstance(expr, ast.Call) or expr.args or ast.unparse(expr.func) != op:
        raise ValueError("incorrect target")
    bindings = {kw.arg: ast.literal_eval(kw.value) for kw in expr.keywords}
    if len(bindings) != len(expr.keywords):
        raise ValueError("duplicate key")
    valid = False
    for frame in (_DEV_FRAMES if dev else _FRAMES):
        before, after = frame.format(sig=match[0], body="\x01").split("\x01")
        if prompt.startswith(before + action + " ") and prompt.endswith(after):
            body = prompt[len(before + action):-len(after) if after else None].strip()
            valid = True
            break
    if not valid:
        raise ValueError("invalid frame")
    body = body.removeprefix("with ")
    clauses = re.split(r", |; | and ", body)
    if len(clauses) != len(bindings):
        raise ValueError("evidence count")
    used = set()
    order = []
    for param, spec in zip(match[2].split(", "), specs.split(), strict=True):
        role, declared = param.split(": ")
        roles, annotation = spec.split(":")
        names, _, cue = roles.partition("~")
        if role not in names.split("/") or declared != annotation:
            raise ValueError("wrong declaration")
        if role not in bindings:
            if "=" not in annotation:
                raise ValueError("missing required argument")
            continue
        value = bindings[role]
        kind = annotation.split("=")[0]
        if type(value).__name__ != kind:
            raise ValueError("type mismatch")
        label = role.replace("_", " ")
        for i, clause in enumerate(clauses):
            if i in used:
                continue
            raw = clause
            if raw.startswith(role + "="):
                raw = raw[len(role)+1:]
            elif raw.startswith((label + " ", label + ": ")):
                raw = re.sub("^" + label + r"(?:: | is | )", "", raw)
            elif raw.endswith(" for " + label):
                raw = raw[:-len(" for " + label)]
            elif cue and kind == "str" and raw.startswith(cue + " "):
                raw = raw[len(cue)+1:]
            elif cue and kind != "str" and raw.endswith(" " + cue):
                raw = raw[:-len(cue)-1]
            elif kind == "bool" and raw in ("enable " + label, "disable " + label):
                raw = raw.split()[0]
            elif i != len(order):
                continue
            if kind == "bool":
                equal = raw in (("enabled", "enable", "on", "yes", "true") if value else
                                ("disabled", "disable", "off", "no", "false"))
            elif kind == "str":
                equal = raw in (value, repr(value), json.dumps(value))
            else:
                equal = (raw.isdecimal() or re.fullmatch(r"\d+\.\d+", raw)) and float(raw) == value
                equal = equal or (kind == "int" and value in range(10) and raw == _WORDS[value])
            if equal:
                used.add(i)
                order.append(role)
                break
        else:
            raise ValueError("argument lacks matching role evidence")
    if order != list(bindings):
        raise ValueError("unexpected argument")
    return bindings


# Free prose supplements the compositional clause grammar. Keep clause order
# independent of declaration order, with a separate readback grammar below.
def _prose(rng):
    pattern = rng.randrange(6)
    first, second = rng.sample(_PLACES[:-3], 2)
    person, colleague = rng.sample(_NAMES[:-3], 2)
    n, m = rng.sample(range(2, 87), 2)
    tone = rng.choice(_THINGS[:-3])
    title = rng.choice(_TITLES[:-3])
    if pattern < 2:
        name = rng.choice(("dispatch", "logistics.forward", "cargo.schedule"))
        keys = rng.choice((("source", "destination"), ("origin", "target"), ("src", "dst"),
                           ("departure", "arrival"), ("from_place", "to_place")))
        params = {keys[0]: first, keys[1]: second, "amount": n}
        route = f"from {first} to {second}" if pattern else f"to {second} from {first}"
        body = f"Can I send {n} cartons {route}?"
    elif pattern == 2:
        name = "notes.write"
        params = dict(sender=person, recipient=colleague, message=title)
        body = f'Have {person} send "{title}" to {colleague}.'
    elif pattern == 3:
        name = "souvenir.order"
        params = dict(city=first, count=n, color=tone)
        body = f"I would like to order {n} {tone} pins in {first}."
    elif pattern == 4:
        name = "panel.new"
        params = dict(width=n, height=m)
        body = f"Create a panel {m} inches tall by {n} inches wide."
    else:
        name = "permits.apply"
        params = dict(guest=person, city=first, days=n)
        body = f"I need a pass for {person} in {first} lasting {n} days."
    items = list(params.items())
    rng.shuffle(items)
    sig = name + "(" + ", ".join(f"{k}: {type(v).__name__}" for k, v in items) + ")"
    answer = name + "(" + ", ".join(f"{k}={v!r}" for k, v in items) + ")"
    return rng.choice(("{body} Use {sig}", "Call {sig}. {body}", "What call to {sig} would do this? {body}")).format(
        body=body, sig=sig), answer


def _read_prose(prompt, answer):
    match = re.search(r"([.\w]+)\(([^()]+)\)", prompt)
    name, declaration = match.groups()
    expr = ast.parse(answer, mode="eval").body
    if not isinstance(expr, ast.Call) or expr.args or ast.unparse(expr.func) != name:
        raise ValueError("invalid prose target")
    if name in ("dispatch", "logistics.forward", "cargo.schedule"):
        origin = re.search(r"from ([A-Z][A-Za-z ]*?)(?: to |\?)", prompt)[1]
        target = re.search(r"to ([A-Z][A-Za-z ]*?)(?: from |\?)", prompt)[1]
        count = int(re.search(r"(\d+) cartons", prompt)[1])
        keys = [item.split(":")[0] for item in declaration.split(", ")]
        src, = set(keys) & {"source", "origin", "src", "departure", "from_place"}
        dst, = set(keys) & {"destination", "target", "dst", "arrival", "to_place"}
        expected = {src: origin, dst: target, "amount": count}
    elif name == "notes.write":
        who, text, to = re.search(r'Have (\w+) send "([^"]+)" to (\w+)\.', prompt).groups()
        expected = dict(message=text, recipient=to, sender=who)
    elif name == "souvenir.order":
        n, color, city = re.search(r"(\d+) (\w+) pins in ([\w ]+)\.", prompt).groups()
        expected = dict(color=color, count=int(n), city=city)
    elif name == "panel.new":
        h, w = re.search(r"(\d+) inches tall by (\d+) inches wide", prompt).groups()
        expected = dict(height=int(h), width=int(w))
    elif name == "permits.apply":
        who, city, n = re.search(r"pass for (\w+) in ([\w ]+) lasting (\d+) days", prompt).groups()
        expected = dict(guest=who, city=city, days=int(n))
    else:
        raise ValueError("unknown source operation")
    if len(expr.keywords) != len(expected):
        raise ValueError("prose arity mismatch")
    seen = set()
    for kw, spec in zip(expr.keywords, declaration.split(", "), strict=True):
        key, kind = spec.split(": ")
        val = ast.literal_eval(kw.value)
        if (kw.arg != key or key in seen or val != expected[key] or
                type(val) is not type(expected[key]) or type(val).__name__ != kind):
            raise ValueError("prose role or type mismatch")
        seen.add(key)
    return expected


def _fit(rows):
    samples = []
    for (prompt, _), bindings in rows:
        _, fields, tokens = calls._schema(prompt)
        for field, options in zip(fields, calls._options(fields, tokens)):
            # The generator uses "with" to introduce clauses. It is never
            # the labelled evidence for an enabled flag, even when True.
            positives = [s for s, _ in options if s.value == bindings.get(field.name)
                         and not (field.kind == "bool" and tokens[s.start].lower() == "with")]
            if field.name in bindings and not positives:
                raise ValueError("inaccessible target")
            for span, features in options:
                samples.append((features, int(span in positives)))
    # Logistic classification with per-parameter AdaGrad, including negatives
    # from absent optional fields and distractors from adjacent roles.
    weights, squares = defaultdict(float), defaultdict(float)
    rng = random.Random(811)
    for _ in range(5):
        rng.shuffle(samples)
        for features, target in samples:
            logit = sum(weights[key] for key in features)
            error = target - 1 / (1 + math.exp(-max(-50, logit)))
            for key in features:
                squares[key] += error * error
                weights[key] += .39 * error / math.sqrt(.1 + squares[key])
    return {k: round(v, 7) for k, v in sorted(weights.items())}, len(samples)


def train(held, folder):
    rng = random.Random(7193)
    seen = set()
    rejected = Counter()
    splits = []
    for dev, size in ((False, 2560), (True, 256)):
        rows = []
        for _ in range(size * 6):
            if len(rows) == size:
                break
            prose = not dev and len(rows) >= 2048
            pair = _prose(rng) if prose else _make(rng, dev)
            if pair is None:
                rejected["repeated_value"] += 1
                continue
            prompt, answer = pair
            key = " ".join(prompt.lower().split())
            if key in seen:
                rejected["duplicate"] += 1
                continue
            seen.add(key)
            if held.matches(prompt):
                rejected["held"] += 1
                continue
            bindings = _read_prose(prompt, answer) if prose else _verify(prompt, answer, dev)
            rows.append((pair, bindings))
        if len(rows) != size:
            raise ValueError("insufficient distinct verified calls")
        splits.append(rows)
    weights, examples = _fit(splits[0])
    training, development = [[pair for pair, _ in rows] for rows in splits]
    path = Path(folder) / "calls.json"
    path.write_text(json.dumps(weights, sort_keys=True), encoding="utf-8")
    verified = sum(calls.predict(weights, prompt) == answer for prompt, answer in development)
    audit = dict(train=len(training), dev=len(development), dev_exact=verified,
                 dev_operations=len(_DEV), verified=len(training)+len(development),
                 candidates=examples, features=len(weights), rejected=dict(rejected),
                 sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return audit, training, development
