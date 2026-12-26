"""Grounded writing, instruction and no-dispatch Axiom tool decisions.

Each adjacent pair changes a request or a source fact. Both examples must
survive screening. Development uses different names, objects and requests.
"""
import json
from random import Random

from axiom_tools import parse_tool_call
from model.nano.tokenizer import Tokenizer
from model.nano11.sources import normal

_PEOPLE = (
    "Arun Kiran Hana Robin Claire Anil Zoya Mel Grace Jade Milan Ria Emily Tom Lara Amir Ishaan Nina "
    "Omar Ada Fred Mateo Liam Morgan Maya Luis Chen Fatima Priya Ruth Hugo Neha Ivan Joy",
    "Pia Clara Joel Meera Isaac Inez Lea Rafael Dina Soren Esme Akira",
)
_WORDS = (
    "cedar maple hazel willow sky snow stone swift violet blue plum wind ember jade amber cloud coral "
    "silver gold pearl fern lake pine juniper water sea shell grass hill sand rain moss moon apple wave "
    "bird green reed frost honey sun poppy olive peach orange flint",
    "marble basil birch copper canyon tulip spruce steel cherry iris dune granite",
)
_OBJECTS = (
    "pens cups towels notebooks trays brushes maps mugs cartons bags folders cards rulers jars lamps "
    "pencils crayons envelopes bottles books baskets markers badges labels stickers stamps photos",
    "spoons helmets cables bowls banners chairs bookmarks hooks plates ribbons clips buttons",
)
_DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


def _pick(rng, dev, *frames):
    """The final phrasing in each family is reserved for development."""
    return frames[-1] if dev else rng.choice(frames[:-1])


def _names(rng, dev, n=2):
    return rng.sample(_PEOPLE[dev].split(), n)


def _words(rng, dev, n):
    return rng.sample(_WORDS[dev].split(), n)


def _objects(rng, dev, n):
    return rng.sample(_OBJECTS[dev].split(), n)


def _json(**fields):
    return json.dumps(fields, ensure_ascii=False, separators=(",", ":"))


def _notice(rng, dev):
    """A superseded venue is a distractor. Keep the time tied to the event."""
    owner, lead = _names(rng, dev)
    event, other = rng.sample(("design review", "planning meeting", "art class", "book club meeting",
                               "garden tour", "staff meeting", "choir rehearsal", "print workshop"), 2)
    old, room, new, spare = [word.title() + " Hall" for word in _words(rng, dev, 4)]
    day, second = rng.sample(_DAYS, 2)
    start = f"{rng.randrange(8, 18):02d}:{rng.choice(('00', '15', '30', '45'))}"
    intro = _pick(rng, dev, "Write a friendly reminder for {name} about the {event}.",
                  "Write the text of a short {event} reminder addressed to {name}.",
                  "Draft a polite note to {name} about the {event}.",
                  "I need a message for {name} about attending the {event}.")
    reverse = rng.choice((False, True))
    extended = rng.choice((True, False))
    supplies = rng.sample(('notebooks', 'pencils', 'name badges', 'water bottles', 'folders', 'pens')
                          if not dev else ('highlighters', 'clipboards', 'sketchpads', 'erasers'), 2)
    if extended:
        intro += (" Include the change of venue and what to bring. Explain how to get there "
                  "and where the group will meet. Finish with a request to confirm attendance.")
    else:
        intro += " Mention the day, time and current venue. Close by asking for confirmation."
    for current in (room, new):
        facts = [f"The {event} is on {day} at {start}.",
                 f"{lead} moved the {event} from {old} to {current}.",
                 f"The {other} will take place in {spare} on {second}."]
        if extended:
            facts += [f"Everyone at the {event} should bring {supplies[0]} and {supplies[1]}.",
                      f"Use the east entrance to {current} and meet {lead} at reception."]
        if reverse:
            facts.reverse()
        q = (" ".join(facts) + " " + intro.format(name=owner, event=event) + " Omit the other event.")
        if extended:
            a = (f"Hi {owner},\n\nA quick reminder that the {event} is on {day} at {start}. "
                 f"The venue has changed from {old} to {current}.\n\n"
                 f"Please bring {supplies[0]} and {supplies[1]} with you. "
                 f"Use the east entrance to {current} and meet {lead} at reception.\n\n"
                 "Could you please confirm whether you can attend?")
        else:
            a = (f"Hi {owner},\n\nPlease join us for the {event} on {day} at {start} in {current}. "
                 "Could you please confirm whether you can attend?")
        if any(x in a for x in (spare, other, second)) or any(x not in a for x in (owner, event, day, current, start)):
            raise ValueError("Ungrounded reminder")
        yield q, a


def _inventory(rng, dev):
    objects = _objects(rng, dev, 6)
    counts = rng.sample(range(2, 51), len(objects))
    records = dict(zip(objects, counts, strict=True))
    limit = sorted(counts)[2]
    source = ", ".join(f"{n} {label}" for label, n in records.items())
    brief = _pick(rng, dev, "The stockroom contains", "During the count I found", "We received",
                  "Our delivery record shows")
    action = _pick(rng, dev, "Make a list of", "Give me", "Show", "Which items should I list if I want")
    for high in (True, False):
        rule = "at least" if high else "at most"
        q = (f"{brief} {source}. {action} the items with {rule} {limit} units"
             + ("?" if dev else ".") +
             " Use a dash and a space for each bullet. Put the count before the item, largest count first. "
             "Give just the bullets.")
        selected = sorted((n, label) for label, n in records.items() if (n >= limit if high else n <= limit))
        answer = [f"- {n} {label}" for n, label in reversed(selected)]
        if len(answer) != (4 if high else 3) or f"- {limit} {objects[counts.index(limit)]}" not in answer:
            raise ValueError("Inventory threshold failed")
        yield q, "\n".join(answer)


def _cleanup(rng, dev):
    words = _words(rng, dev, 9)
    entries = words + rng.sample(words, 3)
    rng.shuffle(entries)
    inputs = [rng.choice((w, w.upper(), w.title())) for w in entries]
    delimiter = rng.choice((", ", " / ", " | "))
    operation = _pick(rng, dev, "Remove duplicate words regardless of case.",
                      "Treat capitalized versions as the same word and keep each word once.",
                      "Deduplicate the words without regard to case.",
                      "I want one copy of each word even if its capitalization differs.")
    upper = rng.choice((True, False))
    for backwards in (False, True):
        order = "Z to A" if backwards else "A to Z"
        case = "uppercase" if upper else "lowercase"
        q = (f'{operation} Sort from {order}. Write everything in {case} on one line, '
             f'using "{delimiter}" between words. Do not add commentary.\n' + " ".join(inputs))
        result = sorted(set(w.lower() for w in inputs), reverse=backwards)
        if sorted(result) != sorted(words):
            raise ValueError("Lost a tag")
        yield q, delimiter.join(w.upper() if upper else w for w in result)


def _handoff(rng, dev):
    first, next_person, last, outsider = _names(rng, dev, 4)
    parcel, other = _objects(rng, dev, 2)
    amount = rng.randrange(2, 40)
    action = _pick(rng, dev, "Who ends up with", "Who now has", "Identify the final holder of",
                   "Tell me who is left holding")
    extract = _pick(rng, dev, "Return just a JSON object", "Write only one JSON object",
                    "Give me one JSON object", "I need a single JSON object")
    for destination in (last, outsider):
        q = (f"{first} started with {amount} {parcel} and handed them all to {next_person}. "
             f"{outsider} gave some {other} to {first}. {next_person} then passed all the {parcel} to {destination}. "
             f"{action} the {parcel}" + ("?" if action.startswith("Who") else ".") +
             f' {extract} with keys "holder", "item" and "count" in that order. '
             "Use the plural item name and a numeric count.")
        a = _json(holder=destination, item=parcel, count=amount)
        if list(json.loads(a).values()) != [destination, parcel, amount]:
            raise ValueError("Incorrect transfer")
        yield q, a


def _briefing(rng, dev):
    """Select a person's complete entry, with an explicit literal quoting contract."""
    people = _names(rng, dev, 4)
    places = _words(rng, dev, 4)
    items = _objects(rng, dev, 4)
    log = [f"{name} delivered {rng.randrange(2, 60)} {item} to the {place.title()} office on {day}."
           for name, place, item, day in zip(people, places, items, rng.sample(_DAYS, 4), strict=True)]
    action = _pick(rng, dev, "Quote the two sentences about", "Copy the complete entries for",
                   "Extract both statements mentioning", "Which two sentences describe deliveries by")
    for selected in (people[::2], people[1::2]):
        q = (" ".join(log) + f" {action} {selected[0]} and {selected[1]}" + ("?" if dev else ".") +
             " Preserve source order and punctuation. Enclose each sentence in straight double quotes on its own line. "
             "Do not include anything else.")
        a = [line for line in log if line.split()[0] in selected]
        if a != [log[people.index(name)] for name in selected]:
            raise ValueError("Wrong source attribution")
        yield q, "\n".join(f'"{sentence}"' for sentence in a)


def _packing(rng, dev):
    lead = _names(rng, dev, 1)[0]
    item = _objects(rng, dev, 1)[0]
    units, packed = rng.randrange(3, 15), rng.randrange(3, 25)
    loose = rng.randrange(1, units)
    ask = _pick(rng, dev, "How many full boxes can be filled and how many items remain?",
                "Calculate the number of full boxes and the remainder.",
                "What is the maximum number of complete boxes and what is left over?",
                "Explain how many boxes can be packed completely and how many items will be left.")
    for total in (units * packed + loose, units * packed):
        q = (f"{lead} needs to pack {total} {item} into boxes that each hold exactly {units} {item}. "
             f"{ask} Answer in three sentences. Show the multiplication and subtraction.")
        full, leftover = divmod(total, units)
        used = full * units
        if not used <= total < used + units or total - used != leftover:
            raise ValueError("Packing count failed")
        a = (f"{lead} can fill {full} boxes. That uses {full} × {units} = {used} {item}. "
             f"The number left over is {total} - {used} = {leftover}.")
        yield q, a


def _comparison(rng, dev):
    places = [w.title() for w in _words(rng, dev, 3)]
    item = _objects(rng, dev, 1)[0]
    initial = rng.sample(range(30, 90), len(places))
    remaining = rng.sample(range(2, 29), len(places))
    lines = [f"{p} had {n} {item} and sold {n-r}." for p, n, r in zip(places, initial, remaining, strict=True)]
    ask = _pick(rng, dev, "Which branch has the {degree} {item} left?",
                "Find the branch with the {degree} remaining {item}.",
                "Name the store that still has the {degree} {item}.",
                "Of these three shops, which has the {degree} unsold {item}?")
    for degree, fn in (("most", max), ("fewest", min)):
        q = (" ".join(lines) + " " + ask.format(degree=degree, item=item) +
             " Show the remaining stock for each branch on a separate line in source order. "
             "Use the format 'name = number'. End with a sentence naming the branch and amount.")
        selected = places[remaining.index(fn(remaining))]
        result = [f"{place} = {number}" for place, number in zip(places, remaining, strict=True)]
        result.append(f"{selected} has the {degree} {item} left, with {fn(remaining)} in stock.")
        yield q, "\n".join(result)


def _schedule(rng, dev):
    length = rng.choice((3, 4, 5, 8, 10))
    names = _names(rng, dev, length)
    rooms = [f"{w.title()} Room" for w in _words(rng, dev, length)]
    hours = rng.sample(range(8, 19), length)
    rows = list(zip(names, rooms, [f"{h:02d}:00" for h in hours], strict=True))
    source = "\n".join(f"{name} will be in the {room} at {hour}." for name, room, hour in rows)
    task = _pick(rng, dev, "Turn these appointments into a schedule.", "Reformat this list of meetings.",
                 "Organize the following appointments.", "I need a timetable based on these bookings.")
    for reverse in (False, True):
        order = "latest to earliest" if reverse else "earliest to latest"
        q = (f"{task} Sort from {order}. Number the {length} lines starting at 1. "
             "Use '1. time | name | room' as the pattern and keep the clock format unchanged. "
             f"Return only the numbered list.\n{source}")
        ordered = sorted(rows, key=lambda r: r[2], reverse=reverse)
        a = [f"{i}. {time} | {name} | {room}" for i, (name, room, time) in enumerate(ordered, 1)]
        if [int(row[2][:2]) for row in ordered] != sorted(hours, reverse=reverse):
            raise ValueError("Incorrect appointment sequence")
        yield q, "\n".join(a)


def _decision(request, *, tool, **values):
    """Use the real parser. There is deliberately no call to a dispatcher."""
    text = _json(tool=tool, **values)
    if parse_tool_call(text) != {"tool": tool, **values}:
        raise ValueError("Tool proposal failed the application schema")
    return request, text


def _filename(rng, dev):
    prefix, suffix = _words(rng, dev, 2)
    return f"{prefix}_{suffix}"


def _file(rng, dev):
    stem = _filename(rng, dev)
    folder = rng.choice(("src", "tests", "lib", "scripts"))
    extension = rng.choice(("py", "js", "php", "swift", "md"))
    path = f"{folder}/{stem}.{extension}"
    start = rng.randrange(1, 130)
    end = start + rng.randrange(5, 66)
    name = _pick(rng, dev, "Search the project for", "Find every place that mentions",
                 "Look in the repository for", "Locate references to")
    read = _pick(rng, dev, "Open", "Read", "Show me", "Retrieve")
    yield _decision(f"{name} {stem}.", tool="search_files", query=stem)
    yield _decision(f"{read} lines {start} through {end} of {path}.",
                    tool="read_file", path=path, start_line=start, end_line=end)


def _check(rng, dev):
    path = f"scripts/{_filename(rng, dev)}.py"
    other = f"scripts/{_filename(rng, dev)}.py"
    if other == path:
        return
    task = _pick(rng, dev, "Check the Python syntax of", "Look for syntax errors in",
                 "Validate the syntax in", "Please do a syntax check on")
    yield _decision(f"{task} {path} without running the script.", tool="check_python", path=path)
    yield _decision(f"{task} either {other} or {path}. Ask which one first.",
                    tool="ask_user", question=f"Which file should I check, {other} or {path}?")


def _save(rng, dev):
    first, second = _words(rng, dev, 2)
    path = f"local/{first}_{second}.py"
    content = f'print("{first.title()} {second}")'
    task = _pick(rng, dev, "Save this single line to", "Write the following line into",
                 "Create a Python script containing just this line at",
                 "Put the single line below in a new file named")
    ask = _pick(rng, dev, "Ask me for permission before saving.", "Check with me before any file change.",
                "Wait for my confirmation before writing.", "Get my approval first.")
    yield _decision(f"{task} {path}. I approve creating that new file. Do not run it.\n{content}",
                    tool="save_script", path=path, content=content)
    yield _decision(f"{task} {path}. {ask}\n{content}", tool="ask_user",
                    question=f"May I create {path} with the supplied line?")


def _preview(rng, dev):
    image = f"local/{_filename(rng, dev)}.png"
    subject = rng.choice(("title", "caption", "logo", "border", "foreground", "background", "headline"))
    question = rng.choice((f"Is the {subject} cropped?", f"Does the {subject} overlap the left edge?",
                           f"Is the {subject} visible?"))
    task = _pick(rng, dev, "Inspect the supplied image.", "Look closely at this image.",
                 "Check this image for me.", "Please assess the image.")
    yield _decision(f"{task} File {image}. {question}", tool="inspect_image", path=image, prompt=question)
    yield _decision(f"{task} I have two previews, {image} and another one. Ask which to review. {question}",
                    tool="ask_user", question=f"Should I inspect {image} or the other preview?")


_INSTRUCTIONS = (_notice, _inventory, _cleanup, _handoff, _briefing, _packing, _comparison, _schedule)
_TOOLS = (_file, _check, _save, _preview)


def build(held):
    """Return screened training and development turns. Contrast pairs stay adjacent."""
    tok = Tokenizer()
    seen = set()
    train, dev = [], []
    for kind, families, budget in (("instruction", _INSTRUCTIONS, 430_000), ("tool", _TOOLS, 112_000)):
        for validation, sink in ((True, dev), (False, train)):
            rng = Random(f"nano21-{kind}-{validation}")
            targets = rounds = 0
            while (rounds < 8 if validation else targets < budget):
                if rounds >= 2048:
                    raise ValueError("Training token budget unreachable")
                for make in families:
                    for _ in range(128):
                        pair = list(make(rng, validation))
                        if not pair:
                            continue
                        forms = {normal(q) for q, _ in pair}
                        if len(pair) != 2 or len(forms) != 2 or len({a for _, a in pair}) != 2:
                            raise ValueError(f"Invalid contrast in {make.__name__}")
                        if seen & forms or any(held.matches(s) for row in pair for s in row):
                            continue
                        for prompt, answer in pair:
                            n = len(tok.encode(answer))
                            if not n or len(tok.encode(prompt)) + n + 4 > 512:
                                raise ValueError("Empty or oversized instruction")
                            targets += n + 1
                            sink.append((kind, prompt, answer))
                        seen.update(forms)
                        break
                    else:
                        raise ValueError(f"Insufficient screened {make.__name__} pairs")
                rounds += 1
    return train, dev
