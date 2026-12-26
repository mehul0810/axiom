"""Original paired reading exercises. No external corpus or model is required.

The generator renders a sampled situation twice. The checker sees only the
finished text. It locates the named record and reads its other field, or
resolves the requested role by local linguistic cues, independently of how
the renderer ordered the mentions.
"""
from functools import lru_cache
from random import Random
import re


def _pool(train, dev):
    return tuple(tuple(group.split("|")) for group in (train, dev))


_PEOPLE = _pool(
    "Anika|Ben|Cleo|Dev|Edith|Finn|Gita|Harvey|Inez|Joel|Kira|Leo|Marta|Nico|Omar|Priya|Quinn|Ravi|Sara|Theo|Uma|Vera|Wade|Yuki|Zara|Abel Cruz|Bea Lee|Emil Roy|Ken Hart|Mina Jain|Max Hall|Rae Park",
    "Aisha|Blake|Carl|Dana|Elio|Gail|Hans|Isla|Juno|Lars|Nia|Pedro|Rosa|Seth|Tessa|Wren|Hana Kim|Tom Silva|Eva Stone|Kai Yu")
_PLACES = _pool(
    "Arden|Bayside|Concord|Dunbar|Elm Hill|Fox Point|Glen Park|Harbor Bay|Ivory Lake|Juniper Falls|Kingsport|Long Beach|Mill Creek|North Ridge|Oak Valley|Pine Bluff|Queensbury|River Bend|Silver Springs|Twin Oaks|Westport|York",
    "Ashford|Birch Grove|Cape Haven|Dover|East Bay|Fairview|Green Lake|Hillcrest|Kenton|Laurel|Maple Ridge|New Hope|Port Allen|Red Bank|Stone Bridge|Willow Creek")
_TIMES = _pool(
    "7:10|7:35|8:05|8:40|9:20|9:45|10:15|10:50|11:30|12:05|12:40|13:25|14:00|14:45|15:10|16:30|17:20|18:00|18:35|19:05|20:10|21:00",
    "7:15|7:45|8:25|8:55|9:05|10:00|10:35|11:10|11:50|12:30|13:15|14:25|15:45|16:00|16:55|17:30|18:10|19:30")
_THINGS = _pool(
    "wool scarf|blue notebook|pencil case|spare key|brass bell|paintbrush|stapler|silver spoon|tennis ball|flashlight|red pen|tape measure|small glass jar|paper map|phone charger|watch|brown leather wallet|camera|coffee mug|box of paper clips",
    "bookmark|green ribbon|garden glove|purple pencil|whistle|wooden ruler|compass|pocket mirror|set of keys|hand towel|toy truck|steel fork|white cap|small travel alarm clock|water bottle|gold ring")
_COLORS = _pool(
    "red|orange|yellow|green|navy blue|violet|black|white|light gray|brown|pale pink|purple|gold|silver|teal|deep maroon",
    "crimson|coral|amber|indigo|lavender|charcoal|ivory|turquoise|magenta|sky blue|olive|chestnut")
_EVENTS = _pool(
    "briefing|workshop|interview|rehearsal|seminar|audition|class|orientation|panel|lecture|tour|presentation",
    "recital|screening|reading|demonstration|performance|concert|festival|exhibition")
_TASKS = _pool(
    "budget|schedule|proposal|report|brochure|contract|estimate|manual|newsletter|catalog|invoice|survey",
    "menu|map|poster|booklet|flyer|program|banner|invitation")
_FOOD = _pool(
    "apple pie|tomato soup|cheese toast|pasta|lemon cake|rice pudding|fruit salad|bean stew|fish tacos|potato salad|corn bread|mushroom pizza|pancakes|roast chicken|vegetable curry|fried rice",
    "peach cobbler|noodles|carrot soup|waffles|spinach rolls|lentil stew|garlic bread|mango sorbet|bean salad|banana muffins|chicken wraps|steamed vegetables")
_SPOTS = _pool(
    "pantry|closet|kitchen|garage|study|attic|hallway|basement|dining room|living room|guest room|laundry room",
    "office|lobby|mailroom|cafeteria|storeroom|workroom|break room|conference room|library|studio")

# In a record, either field can be the lookup key. Development changes the
# setting, both perspectives on the event, and both pools of referents.
_RECORDS = {
    "travel": (_PEOPLE, _PLACES,
        ("{x} took the bus to {y}.|The bus to {y} carried {x}.",
         "Where did {x} go by bus?|Which town did {x} travel to?",
         "Who rode to {y}?|Which passenger went to {y}?"),
        ("{x} booked a flight to {y}.|On the flight to {y} was {x}.",
         "Where was {x} flying to?", "Who was headed to {y} by air?")),
    "food": (_PEOPLE, _FOOD,
        ("{x} ordered {y}.|The waiter brought {y} to {x} as ordered.",
         "What did {x} order?|Which dish did {x} choose?",
         "Who ordered {y}?|Which diner asked for {y}?"),
        ("{x} made {y} for the picnic.|The person who prepared {y} for the picnic was {x}.",
         "What did {x} make for the picnic?", "Who prepared the {y}?")),
    "arrival": (_PEOPLE, _TIMES,
        ("{x} signed in at {y}.|At {y}, {x} checked in.",
         "When did {x} sign in?|What was the check-in time for {x}?",
         "Who checked in at {y}?|Whose arrival was logged at {y}?"),
        ("{x} clocked out at {y}.|At {y}, the shift ended for {x}.",
         "At what time did {x} finish work?", "Whose shift ended at {y}?")),
    "belongings": (_PEOPLE, _THINGS,
        ("{x} packed a {y}.|A {y} went into the bag packed by {x}.",
         "What did {x} pack?|Which item went into the bag packed by {x}?",
         "Who packed the {y}?|Who put the {y} in a bag?"),
        ("{x} claimed a lost {y}.|The missing {y} was claimed by {x}.",
         "Which object did {x} claim?", "Who came forward for the {y}?")),
    "identification": (_PEOPLE, _COLORS,
        ("{x} wore a badge colored {y}.|The badge worn by {x} was {y}.|A badge in {y} identified {x}.",
         "What color was the badge worn by {x}?|Which badge color identified {x}?",
         "Who wore the {y} badge?|Whose badge was {y}?"),
        ("{x} chose a jersey in {y}.|The {y} jersey was selected by {x}.",
         "What jersey color did {x} pick?", "Who selected the {y} jersey?")),
    "storage": (_THINGS, _SPOTS,
        ("The {x} was stored in the {y}.|In the {y}, we kept the {x}.",
         "Where was the {x} kept?|Which room held the {x}?",
         "What was stored in the {y}?|Which item did we keep in the {y}?"),
        ("Someone found the {x} in the {y}.|A search of the {y} turned up the {x}.",
         "In which location did someone find the {x}?", "What turned up in the {y}?")),
    "assignment": (_PEOPLE, _TASKS,
        ("{x} wrote the {y}.|The {y} was drafted by {x}.",
         "What did {x} write?|Which document did {x} draft?",
         "Who wrote the {y}?|Who drafted the {y}?"),
        ("{x} illustrated the {y}.|The artwork for the {y} was done by {x}.",
         "What did {x} illustrate?", "Who provided the artwork for the {y}?")),
    "hosting": (_EVENTS, _PLACES,
        ("The {x} took place in {y}.|In {y}, we held the {x}.",
         "Where was the {x} held?|Which town hosted the {x}?",
         "What took place in {y}?|Which event did we hold in {y}?"),
        ("The {x} drew a crowd in {y}.|In {y}, people gathered for the {x}.",
         "Where did the {x} draw a crowd?", "Which event attracted people in {y}?")),
}

# Two roles per record. Ask about both roles of one randomly chosen record.
# Each story can present the roles in either order.
_ROLES = {
    "rescheduling": (_EVENTS, _TIMES,
        ("The {x} moved from {a} to {b}.|The {x} will start at {b} instead of {a}.",
         "When was the {x} originally scheduled?|What was the old time for the {x}?",
         "When is the {x} now?|What is the new time for the {x}?"),
        ("The {x} was rescheduled for {b} from {a}.|The {x} had been set for {a} but will begin at {b}.",
         "What was the initial time for the {x}?", "When will the {x} actually begin?")),
    "handover": (_TASKS, _PEOPLE,
        ("{a} handed the {x} to {b}.|{b} received the {x} from {a}.",
         "Who handed over the {x}?|Who passed on the {x}?",
         "Who took delivery of the {x}?|Who received the {x}?"),
        ("{a} mailed the {x} to {b}.|{b} got the {x} by post from {a}.",
         "Who sent the {x} by post?", "To whom was the {x} mailed?")),
    "route": (_PEOPLE, _PLACES,
        ("{x} drove from {a} to {b}.|{x} reached {b} after leaving {a}.",
         "Where did {x} start?|Which town did {x} leave?",
         "Where did {x} end up?|Which town did {x} reach?"),
        ("{x} sailed out of {a} bound for {b}.|{x} arrived in {b} by boat from {a}.",
         "Where did {x} set sail?", "What was the destination for {x}?")),
    "selection": (_PEOPLE, _FOOD,
        ("{x} turned down {a} and chose {b}.|{x} picked {b} rather than {a}.",
         "What did {x} turn down?|Which dish did {x} reject?",
         "What did {x} choose?|Which dish did {x} pick?"),
        ("{x} dropped {a} from the menu but kept {b}.|{x} kept {b} on the menu and removed {a}.",
         "What did {x} remove from the menu?", "What stayed on the menu for {x}?")),
    "relocation": (_THINGS, _SPOTS,
        ("We took the {x} from the {a} to the {b}.|The {x} is now in the {b} after a move from the {a}.",
         "Where was the {x} before the move?|Where was the {x} originally?",
         "Where is the {x} now?|Where was the {x} after the move?"),
        ("We moved the {x} out of the {a} and into the {b}.|The {x} was brought into the {b} from the {a}.",
         "Which area was the {x} moved out of?", "Where did the {x} end up?")),
    "coverage": (_EVENTS, _PEOPLE,
        ("{a} was replaced by {b} as host of the {x}.|{b} took over from {a} as host of the {x}.",
         "Who was the previous host of the {x}?|Who was replaced as host of the {x}?",
         "Who took over as host of the {x}?|Who is the new host of the {x}?"),
        ("{b} succeeded {a} as director of the {x}.|{a} passed the role of director of the {x} to {b}.",
         "Who was the former director of the {x}?", "Who became director of the {x}?")),
    "appearance": (_PEOPLE, _COLORS,
        ("{x} painted a wall first in {a} and then in {b}.|{x} finished a wall in {b} over a coat of {a}.",
         "Which color did {x} use first?|What color did {x} use for the first coat?",
         "What was the final color used by {x}?|Which color did {x} use last?"),
        ("{x} changed the logo color from {a} to {b}.|{x} switched the logo to {b} from {a}.",
         "What was the original logo color for {x}?", "What color did {x} switch to?")),
    "exchange": (_PEOPLE, _THINGS,
        ("{x} traded a {a} for a {b}.|{x} got a {b} in exchange for a {a}.",
         "Which item did {x} give up?|What did {x} trade away?",
         "What did {x} get in return?|Which item did {x} receive?"),
        ("{x} returned the {a} and bought the {b}.|{x} bought the {b} after returning the {a}.",
         "What did {x} take back to the store?", "What did {x} buy?")),
}

# Independent recognition rules. The first two expressions identify the
# question's meaning. The last two identify the order of values in a fact.
_CUES = {
    "rescheduling": ("originally|old time|initial", "now|new time|actually",
                     "moved from|had been set", "instead of|rescheduled for"),
    "handover": ("handed|passed on|sent", "delivery|received|whom",
                 "handed|mailed", "received|got"),
    "route": ("start|leave|set sail", "end up|reach|destination",
              "drove|sailed", "reached|arrived"),
    "selection": ("turn down|reject|remove", "choose|pick|stayed",
                  "turned down|dropped", "picked|kept .* on the menu"),
    "relocation": ("before|originally|moved out", "now|after|end up",
                   "took|moved", "now in|brought"),
    "coverage": ("previous|was replaced|former", "took over|new host|became",
                 "was replaced|passed the role", "took over|succeeded"),
    "appearance": ("first|base|original", "final|last|switch to",
                   "painted|changed", "finished|switched"),
    "exchange": ("give up|trade away|take back", "in return|receive|buy",
                 "traded|returned", "got|after returning"),
}


@lru_cache(maxsize=None)
def _entities(pool):
    words = sorted(pool[0] + pool[1], key=len, reverse=True)
    return re.compile(r"\b(?:" + "|".join(map(re.escape, words)) + r")\b")


def _choice(text, one, two):
    left = re.search(one, text)
    right = re.search(two, text)
    if bool(left) == bool(right):
        raise ValueError("Unclear role")
    return int(bool(right))


def _read(family, prompt):
    if family not in _RECORDS and family not in _ROLES:
        raise ValueError("Unknown story family")
    x, y, *_ = (_ROLES if family in _ROLES else _RECORDS)[family]
    fields = (_entities(x), _entities(y))
    sentences = re.findall(r"[^.?]+[.?]", prompt)
    query, = [s for s in sentences if s.endswith("?")]
    (column, key), = [(i, word) for i, field in enumerate(fields) for word in field.findall(query)]
    fact, = [s for s in sentences if s.endswith(".") and key in fields[column].findall(s)]
    if family in _RECORDS:
        value, = fields[1 - column].findall(fact)
        return value
    if column:
        raise ValueError("Unknown subject")
    first, second, direct, reverse = _CUES[family]
    wanted = _choice(query, first, second)
    orientation = _choice(fact, direct, reverse)
    left, right = fields[1].findall(fact)
    return left if wanted == orientation else right


def verify(family, question, answer):
    if not answer or question.count(answer) != 1 or _read(family, question) != answer:
        raise ValueError("Incorrect or ambiguous story answer")


_STYLES = (
    ("{story} {ask}", "{ask}\n{story}", "Read the passage.\n{story}\n\nQuestion: {ask}",
     "Question: {ask}\nContext: {story}", "Notes:\n{story}\n{ask}", "{story}\nQ: {ask}",
     "{ask} Use the following notes. {story}", "Here is the background. {story}\n{ask}"),
    ("{ask}\n\nFrom the log:\n{story}", "Extract:\n{story}\n\nPlease answer: {ask}",
     "{story} Based on this account, answer the following. {ask}", "Consider this question. {ask}\n{story}"),
)
_INSTRUCTIONS = (
    ("", "", "Answer only.", "Use the exact words.", "Reply with just the answer.",
     "Copy the answer from the text.", "No explanation.", "Return only the requested detail."),
    ("", "Quote only the relevant words without quotation marks.", "Give the exact answer alone.",
     "Keep the original wording and omit any explanation."),
)


def _pair(rng, family, spec, dev):
    keys, values, train, held = spec
    sentence, forward, backward = held if dev else train
    roles = family in _ROLES
    count = rng.choice((1, 2, 2, 3) if roles else (2, 3, 4, 5))
    subjects = rng.sample(keys[dev], count)
    items = rng.sample(values[dev], count * (2 if roles else 1))
    facts = []
    for i, subject in enumerate(subjects):
        form = rng.choice(sentence.split("|"))
        facts.append(form.format(x=subject, y=items[i], a=items[i], b=items[-1-i]))
    style = rng.choice(_STYLES[dev])
    joiner = rng.choice((" ", " ", "\n", "\n\n"))
    story = joiner.join(facts)
    instruction = rng.choice(_INSTRUCTIONS[dev])
    if rng.randrange(2):
        style = instruction + "\n" + style
    else:
        style += " " + instruction

    if roles:
        i = rng.randrange(count)
        requests = [(forward, subjects[i], items[i]), (backward, subjects[i], items[-1-i])]
        rng.shuffle(requests)
    else:
        reverse = rng.randrange(2)
        form = backward if reverse else forward
        requests = [(form, items[i], subjects[i]) if reverse else (form, subjects[i], items[i])
                    for i in rng.sample(range(count), 2)]
    pair = []
    for forms, key, answer in requests:
        ask = rng.choice(forms.split("|")).format(x=key, y=key)
        prompt = style.format(story=story, ask=ask).strip()
        pair.append((family, prompt, answer))
    return pair


def _generate(dev):
    rng = Random(24032 if dev else 24031)
    pairs = []
    seen = set()
    for family, spec in {**_RECORDS, **_ROLES}.items():
        remaining = 13 if dev else 312
        for _ in range(1000):
            pair = _pair(rng, family, spec, dev)
            if any(q in seen or q.count(a) != 1 for _, q, a in pair):
                continue
            for row in pair:
                verify(*row)
                seen.add(row[1])
            pairs.append(pair)
            remaining -= 1
            if not remaining:
                break
        if remaining:
            raise ValueError(f"Exhausted distinct stories for {family}")
    rng.shuffle(pairs)
    return [row for pair in pairs for row in pair]


def training():
    return _generate(False)


def development():
    return _generate(True)
