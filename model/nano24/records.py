"""Original record-reading pairs. Only the printed document and request reach the oracle."""
from random import Random
import re


# Independent pools keep every value (including distractors) out of the other split.
_VALUES = {
    "Volunteer": ("Mira Tori Evan Priya Joel Jonah Akira Deon Luca Nadia Javier June "
                  "Tara Ivo Niko Mei Robin Greta Morgan Orla Nia Dylan",
                  "Farah Suki Ingrid Leon Zoya Devon Arjun Nessa"),
    "Ticket": ("T34 T62 T87 T93 R14 R36 R91 Z15 Z42 Z80 H27 H56 H73 J26 J94",
               "V16 V32 V68 P17 P44 P79"),
    "Parcel": ("K10 K48 K72 D23 D91 D43 W37 W89 W56 L86 L25 L40 A91 A52 A74",
               "B83 B42 B61 N35 N47 N59"),
    "Workshop": ("Mosaics Singing Knitting Baking Fencing Drawing Poetry Jazz Robotics Weaving "
                 "Gardening Puppetry Sewing Chess Tango",
                 "Pottery Coding Dance Improv Printing Origami"),
    "Partner": ("Zara Saira Pavel Rafa Gemma Helena Milo Declan Olive Matias Naomi Hugo",
                "Isla Maren Josie Felix Tessa Adrian"),
    "Task": ("set up chairs|sort mail|check badges|pack lunches|paint signs|greet guests|"
             "arrange flowers|sweep the hall|test the sound system|hand out maps|label boxes",
             "stack trays|count votes|fold napkins|refill the water jugs|collect coats|serve tea"),
    "Room": ("Blue Hall|Pine Loft|Art Lab|Room 14|West Annex|Music Room|Cedar Studio|Room 29|"
             "Stone Barn|Glass House|Main Theater|Gallery 6|North Meeting Room",
             "East Wing|Sky Lounge|South Atrium|Room 37|Drum Studio|Gallery 2"),
    "Start": ("07:15 08:45 09:30 10:10 11:20 12:05 13:35 14:40 15:30 16:20 17:00 18:15",
              "07:50 08:00 09:25 10:40 13:20 19:45"),
    "Instructor": ("Kerry Amit Kira Lena Peter Mateo Grace Alexis Cyrus Fiona Sasha Keiko",
                   "Wanda Rhys Judith Stefan Malik Penny"),
    "Material": ("cardboard|poster paper|sticky notes|name tags|pencils|markers|index cards|"
                 "notebooks|masking tape|white chalk|handouts|pens",
                 "folders|clipboards|labels|erasers|sketch pads|paper clips"),
    "Owner": ("Asha Renata Quinn Owen Yuki Marcel Xavier Letty Eddie Adele Jasmin Samira",
              "Gina Lloyd Evelyn Ramon Aliya Haruto"),
    "Issue": ("broken hinge|leaking tap|jammed drawer|loose handle|cracked tile|faulty switch|"
              "missing key|stuck lock|blocked drain|damaged screen|noisy fan|torn carpet",
              "frayed cord|chipped desk|worn seal|bent frame|uneven floor|loose railing"),
    "Status": ("new|assigned|in progress|under review|closed|on hold|awaiting parts|reopened",
               "pending|resolved|deferred|awaiting approval|confirmed|scheduled"),
    "Destination": ("Dublin Lima Kyoto Lagos Denver Turin Oslo Lyon Delhi Quito Boston Havana "
                    "Sydney Bristol Cardiff Milan Geneva Seattle",
                    "Lisbon Nairobi Miami Prague Tokyo Paris Dubai Leeds"),
    "Courier": ("Swift Post|River Freight|Express Link|Atlas|Metro Mail|Fox Logistics|Road Star|"
                "Parcel Jet|Peak Delivery|Blue Line|Air Box",
                "Sun Cargo|Sky Lift|Red Arrow|Port Express|Oak Shipping|City Runners"),
    "Contents": ("books|glass jars|linen|toys|cables|plates|coffee beans|garden tools|lamps|"
                 "winter coats|tent poles|bike tires|photo frames|mugs",
                 "bowls|quilts|rugs|hats|clocks|board games"),
}
_COLUMNS = {
    "Volunteer": ("Task", "Partner", "Room", "Start"),
    "Ticket": ("Owner", "Issue", "Status", "Room"),
    "Parcel": ("Contents", "Courier", "Destination"),
    "Workshop": ("Instructor", "Room", "Material", "Start"),
}
_NEWS = {"Volunteer": "Volunteer shifts", "Ticket": "Repair log",
         "Parcel": "Dispatch list", "Workshop": "Workshop schedule"}
_TRAIN = ("markdown", "csv", "bullets", "notes", "email", "cards", "export", "log", "outline", "tabs")
_DEV = ("transposed", "numbered", "memo")
# Surface forms independent of the wording used for the column headers.
_ASK = {
    "Task": ("What should {} do?", "What job was given to {}?"),
    "Partner": ("Who is paired with {}?", "Who will work alongside {}?"),
    "Room": ("Which room is listed for {}?", "Which space is shown for {}?"),
    "Start": ("When does {} start?", "What time is shown for {}?"),
    "Instructor": ("Who teaches {}?", "Who leads the {} workshop?"),
    "Material": ("What material is needed for {}?", "What supplies are listed for {}?"),
    "Owner": ("Who owns ticket {}?", "Who is responsible for ticket {}?"),
    "Issue": ("What problem was reported on ticket {}?", "What needs fixing on ticket {}?"),
    "Status": ("What is the status of ticket {}?", "What stage has ticket {} reached?"),
    "Destination": ("Where is parcel {} going?", "Which city will receive parcel {}?"),
    "Courier": ("Who is delivering parcel {}?", "Which carrier has parcel {}?"),
    "Contents": ("What is inside parcel {}?", "What does parcel {} contain?"),
}
_LABEL = {"Start": "start time", "Material": "required material", "Contents": "contents"}


def _request(rng, held, key, col):
    if rng.random() < 0.5:
        return _ASK[col][held].format(key)
    field = _LABEL.get(col, col.lower())
    if held:
        return rng.choice(("Look up the {} for {}.", "Please copy the {} shown for {}.")).format(field, key)
    return rng.choice((f"Give me the {field} for {key}.", f"For {key}, return just the {field}.",
                       f"Find the {field} listed for {key}.", f"Tell me the {field} for {key}."))


def _document(rng, style, subject, fields, rows):
    title = _NEWS[subject]
    if style in ("markdown", "csv", "tabs"):
        sep = {"markdown": " | ", "csv": ",", "tabs": "\t"}[style]
        headers = [subject, *fields]
        rng.shuffle(headers)
        lines = [sep.join(headers)]
        if style == "markdown":
            lines.append(sep.join(["---"] * len(headers)))
        lines.extend(sep.join(r[k] for k in headers) for r in rows)
        return "\n".join(lines)
    if style == "transposed":
        return "\n".join(k + " :: " + " / ".join(r[k] for r in rows) for k in [subject, *fields])
    head = {
        "email": f"Subject: {title}\nHi team, here are the latest details.",
        "memo": f"Re: {title}\nPlease use these entries for today's briefing.",
    }.get(style, title)
    lines = [head]
    for n, row in enumerate(rows, 1):
        key = row[subject]
        order = rng.sample(fields, len(fields))
        if style == "export":
            parts = [f"{k.lower()}{rng.choice(('=', ': ', ' = '))}{row[k]}" for k in order]
            line = f"[{key}] " + " ; ".join(parts)
        elif style == "log":
            line = key + " | " + " | ".join(f"{k.upper()}={row[k]}" for k in order)
        elif style == "cards":
            line = f"{subject} {key}\n" + "\n".join(f"  {k}: {row[k]}" for k in order)
        elif style == "outline":
            line = key + "\n" + "\n".join(f"- {k.lower()} = {row[k]}" for k in order)
        elif style == "numbered":
            line = f"{n}) {key} -> " + " / ".join(f"{k} ~ {row[k]}" for k in order)
        elif style == "memo":
            line = key + " (" + ", ".join(f"{row[k]} [{k}]" for k in order) + ")"
        elif style == "email":
            line = key + ": " + ", ".join(f"{k.lower()}: {row[k]}" for k in order) + "."
        elif style == "bullets":
            line = f"* {key} - " + "; ".join(f"{k}: {row[k]}" for k in order)
        else:
            line = f"{key} -- " + ", ".join(f"{k.lower()} {row[k]}" for k in order)
        lines.append(line)
    return "\n".join(lines)


def _sample(rng, field, held):
    pool = _VALUES[field][held]
    return rng.sample(pool.split("|") if "|" in pool else pool.split(), 3)


def _rows(held):
    rng = Random(24067 if held else 24019)
    styles = _DEV if held else _TRAIN
    result = []
    for i in range(125 if held else 2500):
        style = styles[i % len(styles)]
        subject = rng.choice(tuple(_COLUMNS))
        fields = rng.sample(_COLUMNS[subject], rng.choice((2, 3)))
        values = {k: _sample(rng, k, held) for k in [subject, *fields]}
        rows = [dict(zip(values, cells)) for cells in zip(*values.values())]
        first, second, _ = rng.sample(rows, 3)
        field, other = rng.sample(fields, 2)
        doc = _document(rng, style, subject, fields, rows)
        ask = _request(rng, held, first[subject], field)
        mode = (i // len(styles)) % 3
        if mode == 0:
            # Keep both possible answers in the source to rule out span-presence shortcuts.
            a, b = first[field], second[field]
            changed = doc.replace(a, "@").replace(b, a).replace("@", b)
            pair = [(doc, ask, a), (changed, ask, b)]
        elif mode == 1:
            changed = ask.replace(first[subject], second[subject])
            pair = [(doc, ask, first[field]), (doc, changed, second[field])]
        else:
            changed = _request(rng, held, first[subject], other)
            pair = [(doc, ask, first[field]), (doc, changed, first[other])]
        before = rng.choice((True, False))
        for source, request, answer in pair:
            prompt = request + "\n" + source if before else source + "\n" + request
            verify(style, prompt, answer)
            result.append((style, prompt, answer))
    return result


def training():
    return _rows(False)


def development():
    return _rows(True)


# Verification reads back the printed keys, column order and request. It never
# receives the chosen row, the requested field or any random generator state.
_CUES = {
    "Task": r"task|do|job", "Partner": r"partner|paired|alongside", "Room": r"room|space",
    "Start": r"start|time", "Instructor": r"instructor|teaches|leads",
    "Material": r"material|supplies", "Owner": r"owner|owns|responsible",
    "Issue": r"issue|problem|fixing", "Status": r"status|stage",
    "Destination": r"destination|going|city", "Courier": r"courier|delivering|carrier",
    "Contents": r"contents|inside|contain",
}


def _read(style, lines):
    if style in {"markdown", "csv", "tabs", "transposed"}:
        if style == "transposed":
            grid = [re.split(r" :: | / ", s) for s in lines]
            grid = list(zip(*grid, strict=True))
        else:
            sep = {"markdown": "|", "csv": ",", "tabs": "\t"}[style]
            grid = [[c.strip() for c in s.split(sep)] for s in lines]
            if style == "markdown" and set(grid.pop(1)) != {"---"}:
                raise ValueError("Missing header separator")
        headers = grid[0]
        subject, = set(headers).intersection(_COLUMNS)
        if len(set(headers)) != len(headers):
            raise ValueError("Repeated column")
        return subject, [dict(zip(headers, cells, strict=True)) for cells in grid[1:]]

    title = lines.pop(0).removeprefix("Subject: ").removeprefix("Re: ")
    subject, = [k for k, v in _NEWS.items() if v == title]
    if style in ("memo", "email"):
        lines.pop(0)
    if style in ("outline", "cards"):
        grouped = []
        for line in lines:
            if line.startswith(("  ", "- ")):
                grouped[-1] += "; " + line[2:]
            else:
                grouped.append(line.removeprefix(subject + " "))
        lines = grouped
    rows = []
    for line in lines:
        if style == "memo":
            key, tail = line.removesuffix(")").split(" (")
            pairs = [tuple(reversed(s.removesuffix("]").split(" ["))) for s in tail.split(", ")]
        else:
            line = re.sub(r"^(?:\* |\[|\d+\) )", "", line)
            key, tail = re.split(r"\] | -{1,2} | -> | \| |; |: ", line.rstrip("."), maxsplit=1)
            pairs = [re.split(r"\s*[:=~]\s*| ", s, maxsplit=1)
                     for s in re.split(r"\s*[;,|/]\s*", tail)]
        row = {subject: key}
        for label, value in pairs:
            if label.title() in row:
                raise ValueError("Repeated label")
            row[label.title()] = value
        rows.append(row)
    return subject, rows


def verify(family, question, answer):
    """Raise ValueError for an ambiguous lookup or a label that fails to match."""
    if family not in _TRAIN + _DEV or not isinstance(question, str) or not isinstance(answer, str):
        raise ValueError("Unknown record type")
    if not 1 <= len(answer.split()) <= 4 or question.casefold().count(answer.casefold()) != 1:
        raise ValueError("Expected one short unique span")
    lines = question.splitlines()
    request = lines.pop(0 if lines[0].endswith((".", "?")) else -1)
    try:
        subject, rows = _read(family, lines)
        if len(rows) != 3 or len({r[subject] for r in rows}) != 3:
            raise ValueError("Expected three different keys")
        columns = set(rows[0]) - {subject}
        if (not 2 <= len(columns) <= 3 or not columns <= set(_COLUMNS[subject])
                or any(r.keys() != rows[0].keys() or not all(r.values()) for r in rows)):
            raise ValueError("Inconsistent record fields")
        field, = [k for k, pat in _CUES.items() if re.search(rf"\b(?:{pat})\b", request, re.I)]
        selected, = [r for r in rows if re.search(rf"\b{re.escape(r[subject])}\b", request)]
        if selected[field] != answer:
            raise ValueError("Incorrect record value")
    except (IndexError, KeyError) as exc:
        raise ValueError("Incomplete lookup") from exc
