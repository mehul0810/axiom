"""Original English reading exercises for Nano 2.5, generated in question pairs."""

from __future__ import annotations

from dataclasses import dataclass
import random
import re


Row = tuple[str, str, str]
Pair = tuple[Row, Row]


@dataclass(frozen=True)
class _Passage:
    body: str
    first: tuple[str, str]
    second: tuple[str, str]
    # When this sentence is withheld, the same second question becomes unanswerable.
    detail: str = ""


_POOLS = {
    "name": (
        "Nadia", "Soren", "Kiran", "Gwen", "Alba", "Tomas", "Priya", "Ren",
        "Haruto", "Bea", "Jamila", "Zoe", "Idris", "Dev", "Viola", "Leona",
        "Lucia Perez", "Ted Hart", "Ming Sun", "Jules Fox", "Maia Bell", "Owen Park",
    ),
    "day": ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"),
    "time": (
        "8:15 am", "8:45 am", "9:00 am", "9:10 am", "9:30 am", "9:50 am",
        "10:05 am", "10:20 am", "10:40 am", "11:00 am", "11:15 am", "11:35 am",
    ),
    "venue": (
        "Mercer Hall", "Oak Pavilion", "East Lodge", "Summit House", "Reed Center",
        "Willow Hall", "Drake House", "Civic Studio", "South Annex", "Garden Pavilion",
    ),
    "color": ("orange", "purple", "red", "blue", "green", "yellow", "pink", "gray"),
    "file": (
        "staff roster", "travel budget", "training plan", "vendor list",
        "sales report", "office map", "order form", "shift calendar",
    ),
    "spot": (
        "hall table", "window seat", "porch bench", "kitchen counter",
        "top shelf", "wooden stool", "blue trunk", "piano bench", "guest bed",
    ),
    "food": (
        "potato salad", "roasted squash", "lemon rice", "bean stew",
        "corn chowder", "tomato soup", "pasta salad", "garlic bread",
    ),
    "title": (
        "Frost on Glass", "Thirty Lanterns", "Rain at Noon", "River of Sand",
        "Turning Inland", "Midnight Routes", "Six Winters", "Beyond the Pier",
    ),
    "subject": (
        "astronomy", "bird migration", "rock formations", "ocean currents",
        "volcanoes", "insect life", "soil erosion", "clouds",
    ),
    "supply": (
        "index cards", "paper clips", "paintbrushes", "erasers", "glue sticks",
        "wax crayons", "stickers", "pencils", "rulers", "felt squares",
    ),
    "area": (
        "study lounge", "reading room", "main hall", "foyer", "media center",
        "east wing", "map room", "west wing", "atrium",
    ),
    "room": (
        "staff kitchen", "mail room", "west office", "lobby", "print room",
        "conference room", "training room", "supply closet", "back office",
    ),
    "part": (
        "paper tray", "pickup roller", "toner cartridge", "feed belt",
        "access panel", "output tray", "sensor", "drive motor",
    ),
}


_WORK = (
    _Passage(
        "Subject: Quarter-end files\nHi {name}, I sent the {file} to {name2} for a second opinion. "
        "The {file2} is already signed off. Please send that approved document to {name3} today.",
        ("Which document has approval?", "file2"),
        ("Who was asked for a second opinion?", "name2"),
    ),
    _Passage(
        "Team, the invitation still lists {venue} for our design review. The lift there is out, "
        "so I booked {venue2} instead. We kept the {time} start. Thanks, {name}",
        ("Where will the review actually take place?", "venue2"),
        ("What start time stayed the same?", "time"),
    ),
    _Passage(
        "From: {name}\nRe: Front desk cover\nI can take calls on {day}. "
        "{name2} offered to cover {day2} while the rest of you visit the new branch. "
        "Please leave the visitor book open at a fresh page.",
        ("Which day can the sender answer calls?", "day"),
        ("Who offered to cover {day2}?", "name2"),
    ),
    _Passage(
        "Hi all, {name} will take the minutes and {name2} will introduce our guest. "
        "I have asked {name3} to collect questions from the remote team. "
        "The last ten minutes are for discussion.",
        ("Who will introduce the visitor?", "name2"),
        ("Who is writing up the meeting?", "name"),
    ),
    _Passage(
        "Re: Courier mix-up\nThe {color} envelope came back unopened. "
        "I put a fresh label on it and sent it to {name} today. "
        "The {color2} one went straight to {name2} yesterday.",
        ("Who was the envelope with the replacement label sent to?", "name"),
        ("What color was the envelope sent yesterday?", "color2"),
    ),
    _Passage(
        "{name}, please update the shared calendar today. The vendor call has moved "
        "from {time} to {time2} on {day}. Leave the lunch booking alone.",
        ("What time did we originally give the vendor?", "time"),
        ("What time should the calendar show now?", "time2"),
    ),
    _Passage(
        "Thanks for your edits, {name}. The {file} needs one more pass before we share it. "
        "I sent the {file2} around this morning. Look for a message from {name2} about printing.",
        ("What did the sender circulate this morning?", "file2"),
        ("Which document still needs editing?", "file"),
    ),
    _Passage(
        "Subject: New starters\nPlease meet the new hires at {venue} on {day}. "
        "{name} has already printed their badges. The group will eat together after the tour.",
        ("Where should we meet the new hires?", "venue"),
        ("Who will lead the tour?", "name2"),
        "{name2} will lead the tour.",
    ),
)

_HOME = (
    _Passage(
        "{name}, the clean towels are on the {spot}. I cleared the {spot2} for "
        "the spare sheets. Please leave the empty bags by the front door.",
        ("Which surface did I clear for the sheets?", "spot2"),
        ("Where are the towels?", "spot"),
    ),
    _Passage(
        "Lunch for tomorrow\nThe {color} tub holds the {food}. I packed the {food2} "
        "in the {color2} tub for {name}. Both are in the fridge behind the milk.",
        ("What is in the {color} tub?", "food"),
        ("Which dish did I pack for {name}?", "food2"),
    ),
    _Passage(
        "I thought {name} was taking the dog out on {day}, but the rota changed. "
        "Now {name2} will walk him and {name} will bring the bins in. "
        "The leash is hanging beside the coats.",
        ("Who will walk the dog now?", "name2"),
        ("Which day does the rota change affect?", "day"),
    ),
    _Passage(
        "A note for {name}\nThe plumber rang while you were out. Our appointment is now on "
        "{day2} at {time}. Cross out the old entry for {day} on the fridge calendar.",
        ("Which day should come off the calendar?", "day"),
        ("On which day will the plumber come?", "day2"),
    ),
    _Passage(
        "I borrowed the {color} scarf from {name} for the party. The {color2} scarf is a gift "
        "for {name2}, so please keep it in the box until Sunday.",
        ("Whose scarf did I borrow?", "name"),
        ("Who will get the boxed scarf?", "name2"),
    ),
    _Passage(
        "Packing list update\nI moved the camera from the {spot} to the {spot2} so it would "
        "be easier to find. The charger is still on the {spot3}. Our train leaves at noon.",
        ("Where did I put the camera most recently?", "spot2"),
        ("Where can I find the charger?", "spot3"),
    ),
    _Passage(
        "Please save the {food} for the neighbors. We can have the {food2} for dinner "
        "when {name} gets home. I put clean forks in the drawer this morning.",
        ("Which dish is for the neighbors?", "food"),
        ("What are we eating tonight?", "food2"),
    ),
    _Passage(
        "The bakery opens at {time} on {day}. I paid for the cake yesterday. "
        "The order is under {name}, and the receipt is in the fruit bowl.",
        ("What time does the bakery open that day?", "time"),
        ("Who will pick up the cake?", "name2"),
        "{name2} will collect the cake on the way home.",
    ),
)


_LIBRARY = (
    _Passage(
        "Reading circle update\nThe library has too few copies of {title} for our group. "
        "We will discuss {title2} instead on {day}. Please return any loans at the desk.",
        ("Which book was dropped because of the shortage?", "title"),
        ("Which book should members read for the next meeting?", "title2"),
    ),
    _Passage(
        "The bookmobile will serve {venue} at {time} on {day} and {venue2} at {time2} on {day2}. "
        "Each stop lasts ten minutes. You may collect reserved items at either stop.",
        ("What time will the bookmobile reach {venue2}?", "time2"),
        ("What time is listed for {venue}?", "time"),
    ),
    _Passage(
        "Library renovation notice\nWe used to accept returns in the {area}. "
        "During the roof work, please take returns to the {area2}. "
        "Staff in the {area3} can help you renew a card.",
        ("Where can I renew my library card?", "area3"),
        ("Which area takes returns during the work?", "area2"),
    ),
    _Passage(
        "On {day}, {name} will read aloud to children in the courtyard. "
        "The puppet show with {name2} is on {day2}. Both programs are free to library members.",
        ("Who will read to the children?", "name"),
        ("Which day is the puppet show?", "day2"),
    ),
    _Passage(
        "Look for {color} dots on books you can borrow for a month. The {color2} dot means "
        "the book stays in the library. We use {color3} dots for overnight loans.",
        ("What color marks books for overnight use?", "color3"),
        ("Which dot color means a book must stay here?", "color2"),
    ),
    _Passage(
        "Meet the authors at {venue}. {name} wrote {title} and will open the evening. "
        "After a short break, {name2} will sign copies of the new novel {title2}. "
        "The library shop closes after the signing.",
        ("Which book did the opening speaker write?", "title"),
        ("Who is signing books after the break?", "name2"),
    ),
    _Passage(
        "Our library display about {subject} comes down on {day}. "
        "Books about {subject2} will take its place. Ask {name} for a list of related films.",
        ("What is the outgoing display about?", "subject"),
        ("Which topic will replace it?", "subject2"),
    ),
    _Passage(
        "The branch at {venue} lends sewing machines every {day}. "
        "Bring a library card and a sturdy bag. Ask {name} about threading the machine.",
        ("Who can help with threading?", "name"),
        ("What time does lending start?", "time"),
        "Loans begin at {time}.",
    ),
)

_EVENTS = (
    _Passage(
        "Market day briefing\nThe early map shows the flower stalls at {venue}. "
        "We have moved them to {venue2} to make room for a delivery. "
        "The bread stalls will stay at {venue3}.",
        ("Where will the bread vendors be?", "venue3"),
        ("Where are the flower stalls now?", "venue2"),
    ),
    _Passage(
        "For Saturday's craft fair, the {color} wristband gets you into the pottery class. "
        "Show the {color2} band for weaving. {name} will swap bands at the welcome desk until noon.",
        ("Which color do we need for weaving?", "color2"),
        ("Who handles wristband exchanges?", "name"),
    ),
    _Passage(
        "Volunteer rota for {day}\n{name} is setting up the chairs. "
        "Give any spare tickets to {name2}, who is looking after the waiting list. "
        "{name3} will lock up after the last guest leaves.",
        ("Who should receive extra tickets?", "name2"),
        ("Who closes the building at the end?", "name3"),
    ),
    _Passage(
        "The coach leaves {venue} at {time} for the garden festival. "
        "The shuttle from {venue2} departs at {time2}. "
        "Both drivers will wait by the gates for the return trip.",
        ("Where does the coach leave from?", "venue"),
        ("When does the shuttle depart?", "time2"),
    ),
    _Passage(
        "Rain plan for the neighborhood picnic\nMeet outside {venue} if the weather is dry. "
        "In wet weather we have tables inside {venue2}. "
        "{name} will post the decision on the gate by {time}.",
        ("Which building will host us if it rains?", "venue2"),
        ("What is the deadline for posting the decision?", "time"),
    ),
    _Passage(
        "Open studios schedule\nBring finished pieces to {venue} on {day}. "
        "The organizers will photograph them on {day2} of the following week. "
        "Contact {name} to arrange collection after the show.",
        ("On which day should artists deliver their work?", "day"),
        ("Which day of the following week is for photography?", "day2"),
    ),
    _Passage(
        "Kitchen crew, please note the change. {name} is bringing the {food} "
        "and {name2} is bringing the {food2}. The caterer will supply serving utensils for both dishes.",
        ("What dish is {name2} bringing?", "food2"),
        ("Who will bring the {food}?", "name"),
    ),
    _Passage(
        "Doors open at {time} for the seed exchange at {venue}. "
        "Bring packets marked with the year of harvest. {name} will check the labels.",
        ("Where is the exchange being held?", "venue"),
        ("Who is giving the opening talk?", "name2"),
        "The opening talk will be given by {name2}.",
    ),
)

_CLASS = (
    _Passage(
        "Class, put your {supply} in the {color} box before lunch. "
        "The {color2} box is for {supply2}. Leave both boxes on the art cart.",
        ("Which supplies belong in the {color2} box?", "supply2"),
        ("What color is the box for {supply}?", "color"),
    ),
    _Passage(
        "Our guest from the science museum is coming on {day}. "
        "The talk on {subject} has been replaced by a workshop on {subject2}. "
        "Please bring a notebook and sit with your lab partner.",
        ("What was the planned talk about?", "subject"),
        ("What will the workshop cover?", "subject2"),
    ),
    _Passage(
        "Book teams for this term\n{name} and the window group will read {title}. "
        "Across the aisle, {name2} will lead the discussion of {title2}. "
        "Each group should prepare three questions.",
        ("What will the window group read?", "title"),
        ("Who leads the discussion across the aisle?", "name2"),
    ),
    _Passage(
        "The school photo schedule has changed again. Our class should line up at {time2} "
        "on {day}. Ignore the {time} slot on the slip I sent home yesterday.",
        ("What time is printed on the old slip?", "time"),
        ("What time should the class line up now?", "time2"),
    ),
    _Passage(
        "For our classroom play, {name} will read the stage directions. "
        "{name2} is in charge of sound effects, and {name3} has agreed to draw the scenery. "
        "Everyone else should bring a copy of the script.",
        ("Who is drawing the scenery?", "name3"),
        ("Who is responsible for sound?", "name2"),
    ),
    _Passage(
        "Two reminders for next week. Hand in your map on {day} even if you have music practice. "
        "The quiz on {subject} falls on {day2}, and you may use your notes.",
        ("Which day is the quiz?", "day2"),
        ("When is the map due?", "day"),
    ),
    _Passage(
        "Field trip groups\nStudents with {name} should meet at {venue}. "
        "Those traveling with {name2} will gather at {venue2}. "
        "Both groups need their permission slips before boarding.",
        ("Where does {name2} expect to meet the students?", "venue2"),
        ("Who is meeting students at {venue}?", "name"),
    ),
    _Passage(
        "The class will share posters about {subject} on {day}. "
        "Leave a margin at the top for the clips. {name} will bring the clips from the art room.",
        ("What topic should the posters cover?", "subject"),
        ("Which student will present first?", "name2"),
        "Our first student presenter will be {name2}.",
    ),
)

_REPAIR = (
    _Passage(
        "Ticket update from {name}\nI checked the printer in the {room}. "
        "The {part} was fine, but the {part2} was cracked. "
        "I ordered a replacement and left the printer out of service.",
        ("Which part was damaged?", "part2"),
        ("Which part passed inspection?", "part"),
    ),
    _Passage(
        "Reported by {name} at {time}. The door to the {room} sticks whenever it rains. "
        "{name2} adjusted the hinges and tested the door twice before closing the ticket.",
        ("Who carried out the adjustment?", "name2"),
        ("Who reported the problem?", "name"),
    ),
    _Passage(
        "The first call mentioned a ceiling leak in the {room}. "
        "A walk through the building with {name} confirmed the leak is actually in the {room2}. "
        "We corrected the location on the work order.",
        ("Which room is listed after the correction?", "room2"),
        ("Who joined the inspection?", "name"),
    ),
    _Passage(
        "Service note\nThe washer visit scheduled for {day} was canceled because the belt "
        "had not arrived. {name} accepted a new appointment for {day2} of the following week at {time}. "
        "The job remains open.",
        ("What day was the canceled appointment?", "day"),
        ("What time is the replacement appointment?", "time"),
    ),
    _Passage(
        "Two desk lamps came in from the {room}. The one with the {color} sticker works "
        "after a bulb change. The one with the {color2} sticker needs a new switch.",
        ("Which sticker color identifies the working lamp?", "color"),
        ("What color marks the lamp awaiting a switch?", "color2"),
    ),
    _Passage(
        "Lift service log\n{name} reset the lift at {venue} on {day}. "
        "The vibration complaint at {venue2} belongs to a different ticket assigned to {name2}. "
        "Please keep the two reports separate.",
        ("Where did the reset take place?", "venue"),
        ("Who is assigned to the vibration complaint?", "name2"),
    ),
    _Passage(
        "Job follow-up for {name}\nThe technician will come at {time} on {day} "
        "to refit the loose handrail. The {time2} slot that day is for a separate visit "
        "to repair a window latch.",
        ("What time is the latch repair?", "time2"),
        ("When will the handrail be refitted that day?", "time"),
    ),
    _Passage(
        "Work order for the {room}\nThe fan makes a clicking sound at low speed. "
        "{name} has set aside a spare fan in the {room2}. Please call before entering.",
        ("Where is the spare fan stored?", "room2"),
        ("On which day is the repair booked?", "day"),
        "The repair is booked for {day}.",
    ),
)


_GENRES = {
    "work_email": _WORK,
    "household_note": _HOME,
    "library_notice": _LIBRARY,
    "event_logistics": _EVENTS,
    "classroom_announcement": _CLASS,
    "repair_ticket": _REPAIR,
}
_INSTRUCTIONS = (
    "Copy only the answer from the text. If it is missing, reply unknown.",
    "Use the exact words from the passage. Write unknown if the answer is absent.",
    "Give just the answer as written below, or unknown if the text does not say.",
)
_DRAWS = 21


def _values(rng: random.Random) -> dict[str, str]:
    fields = {}
    for key, pool in _POOLS.items():
        fields[key], fields[key + "2"], fields[key + "3"] = rng.sample(pool, 3)
    return fields


def _pair(family: str, passage: _Passage, fields: dict[str, str],
          instruction: str, omit: bool) -> Pair:
    body = passage.body
    if passage.detail and not omit:
        body += " " + passage.detail
    text = body.format_map(fields)

    def row(question: str, key: str, missing: bool = False) -> Row:
        question = question.format_map(fields)
        prompt = f"{instruction}\n\n{text}\n\n{question}"
        answer = fields[key]
        if missing:
            if answer in text or "unknown" not in instruction:
                raise ValueError(f"Invalid missing detail for {question}")
            answer = "unknown"
        elif (not answer or answer != " ".join(answer.split()) or answer == "unknown" or text.count(answer) != 1
              or not re.search(r"(?<!\w)" + re.escape(answer) + r"(?!\w)", text)
              or answer in question):
            raise ValueError(f"Invalid answer span {answer!r} for {question}")
        if prompt.count("?") != 1 or not prompt.endswith("?") or len(prompt.split()) >= 130:
            raise ValueError(f"Invalid prompt for {question}")
        return family, prompt, answer

    first = row(*passage.first)
    second = row(*passage.second, missing=omit)
    if first[2] == second[2]:
        raise ValueError("Questions must have different answers")
    return first, second


def _pairs() -> list[Pair]:
    rng = random.Random(25017)
    result = []
    seen = set()
    for family, passages in _GENRES.items():
        for passage in passages:
            for draw in range(_DRAWS):
                omit = bool(passage.detail and draw % 3 == 0)
                instruction = rng.choice(_INSTRUCTIONS)
                # A small vocabulary can repeat a passage. Resample the whole draw
                # so each accepted example retains its counterpart with swapped roles.
                for _ in range(20):
                    fields = _values(rng)
                    original = _pair(family, passage, fields, instruction, omit)
                    for key in _POOLS:
                        fields[key], fields[key + "2"] = fields[key + "2"], fields[key]
                    swapped = _pair(family, passage, fields, instruction, omit)
                    texts = {pair[0][1].split("\n\n")[1] for pair in (original, swapped)}
                    if len(texts) == 2 and texts.isdisjoint(seen):
                        seen.update(texts)
                        break
                else:
                    raise ValueError(f"Repeated passage in {family}: {passage.body}")
                for pair in (original, swapped):
                    if pair[0][1] == pair[1][1]:
                        raise ValueError("Duplicate reading prompt")
                    result.append(pair if rng.randrange(2) else pair[::-1])
    return result


def training() -> list[Row]:
    """Return adjacent questions about the same passage, in reproducible order."""
    return [row for pair in _pairs() for row in pair]


def samples() -> list[Pair]:
    """Return one actual training pair per template, including omitted details."""
    return _pairs()[::2 * _DRAWS]
