"""Narrative contrasts. Each question targets one role under two assignments of names."""
from random import Random
import re
from string import Formatter

from model.nano32.language import PEOPLE
from model.nano35.corpus import STYLES

# Each row has a passage, two role-indexed questions and different correct answers.
SCENES = (
    ("The race took place in heavy rain. {a} crossed the line just ahead of {b}. "
     "A little later {c} finished, with {d} close behind.",
     "a", "Who won the race?", "d", "Who finished last?"),
    ("After {a} left the bus, {b} boarded and paid the fare. "
     "Next came {c}, followed by {d} at the final stop.",
     "c", "Who boarded just before {d}?", "b", "Who got on immediately after {a} left?"),
    ("We chose four speakers for the evening. {c} spoke after {b} and before {d}. "
     "The first speaker was {a}.",
     "b", "Who spoke second?", "c", "Who spoke just before the last speaker?"),
    ("Our first volunteer was {d}. The next two were {b} and then {a}. "
     "Only when the bell rang did {c} sign up.",
     "a", "Who was third to sign up?", "b", "Who volunteered immediately after {d}?"),
    ("At the crossing, {a} passed a folded note to {b}. "
     "It went on to {c}, who put it straight into the hands of {d}.",
     "d", "Who received the note last?", "b", "Who got the note directly from {a}?"),
    ("The hut belonged to {a}. While the owner was away, {b} looked after it. "
     "A loose tile fell as {c} walked past. Luckily {d} was able to repair the roof.",
     "b", "Who was in charge during the absence?", "d", "Who fixed the roof?"),
    ("The northern path leads to {a}. To the south lies {b}. "
     "Our map shows {c} due west of here and {d} just to the east.",
     "c", "Where would a traveler heading west arrive?", "a", "Where does the northern trail end?"),
    ("The editor, {b}, sent a draft to {c} for illustrations. "
     "The author was {a}, and {d} arranged for the book to be printed.",
     "c", "Who was asked to draw pictures?", "a", "Who wrote the book?"),
    ("At the library {c} returned a book that {a} had lent to {b}. "
     "It was still on the counter when {d} picked it up.",
     "a", "Who lent out the book?", "d", "Who took the book from the counter?"),
    ("Our coach gave the whistle to {d} and the ball to {c}. "
     "At the end of practice {b} got the whistle and {a} took the ball home.",
     "b", "Who had the whistle at the end?", "c", "Who received the ball from the coach?"),
    ("There were three boats on the lake. The blue one belonged to {b} and the red one to {a}. "
     "The yellow boat was shared by {d} and {c}. Only the red boat had a leak.",
     "a", "Whose boat leaked?", "b", "Who owned the blue boat?"),
    ("The missing suitcase was found by {c}. It had been left on the train by {d}. "
     "The driver asked {a} to carry it to the office where {b} was waiting.",
     "c", "Who found the suitcase?", "a", "Who was asked to take it to the office?"),
    ("At the farm, {a} collected the eggs while {b} fed the sheep. "
     "The person who fed the sheep later washed the cart. {c} and {d} stayed indoors.",
     "b", "Who washed the cart?", "a", "Who gathered the eggs?"),
    ("The silver key was kept by {a}. The bronze key was held by {c}. "
     "A visitor named {b} asked {d} which key opened the safe. It was the bronze one.",
     "c", "Who held the key to the safe?", "a", "Who kept the silver key?"),
    ("At check-in {d} chose the top bunk. {b} picked the bottom bunk. "
     "Across the room {c} took the bed under the window and {a} the one by the door.",
     "d", "Who slept above {b}?", "a", "Who slept closest to the door?"),
    ("The host put {b} between {a} and {d}. A seat at the far end of the hall went to {c}. "
     "The people in the first group sat in a row.",
     "b", "Who sat in the middle of the row?", "c", "Who sat at the far end?"),
    ("Of the four towers, {d} stood taller than {a} but shorter than {c}. "
     "The smallest tower was {b}.",
     "c", "Which tower was tallest?", "a", "Which tower was second shortest?"),
    ("I weighed four bags marked {b}, {a}, {d} and {c}. "
     "The first weighed the most. The last was the lightest.",
     "b", "Which bag was heaviest?", "c", "Which bag weighed the least?"),
)
PLACES = "Raven Elm Sutton Clifton Kent Dorset Belmont Oxley Linwood Ashby Amberley Denton Lyndon Hampton"
LABELS = "Iris Cedar Finch Sparrow Birch River Olive Flint Ash Elm Jade Maple Oak Pine Spruce Hazel"


def contrasts():
    rng = Random(3501)
    for index, (text, k, first, l, second) in enumerate(SCENES):
        roles = [key for _, key, _, _ in Formatter().parse(text) if key]
        if sorted(roles) != list("abcd") or k == l:
            raise ValueError("Ambiguous scene")
        pool = (PLACES if index == 6 else LABELS if index >= 16 else PEOPLE).split()
        for _ in range(96):
            values = dict(zip("abcd", rng.sample(pool, 4), strict=True))
            template = rng.choice(STYLES)
            for role, question in ((k, first), (l, second)):
                current = values.copy()
                other = rng.choice([x for x in roles if x != role and "{"+x+"}" not in question])
                for _ in range(2):
                    q = template.format(p=text.format(**current), q=question.format(**current))
                    a = current[role]
                    if len(re.findall(r"\b"+a+r"\b", q, re.I)) != 1:
                        raise ValueError("Ambiguous named span")
                    yield "account", q, a
                    current[role], current[other] = current[other], current[role]
