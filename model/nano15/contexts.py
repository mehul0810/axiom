"""Whole-unit story pairs beyond personal inventories. No evaluation inputs."""
from random import Random
import re
from typing import NamedTuple

from model.nano12.spans import WORD
from . import problems


class _Scene(NamedTuple):
    start: tuple
    product: tuple
    gains: tuple
    losses: tuple
    questions: tuple
    target: str
    quotient: str
    remainder: str


_SCENES = (
    _Scene(
        ("the train carried _a passengers", "there were _a riders on the train"),
        ("each of the train's _a cars held _b passengers",
         "there were _b riders in each of _a coaches on a train"),
        ("_x more riders boarded", "the train picked up _x people", "another _x passengers got on"),
        ("_x passengers got off", "the train dropped off _x riders", "_x people left the train"),
        ("How many people were riding the train at the end?", "How many passengers are on board now?"),
        "How many more riders would bring the passenger count to _d?",
        "How many full groups of _d can the passengers form now?",
        "If the passengers form as many groups of _d as possible, how many people are left over?",
    ),
    _Scene(
        ("the club had _a dollars in its fund", "the club balance was _a dollars"),
        ("the club started with _a donations of _b dollars each",
         "the club began with _b dollars from each of _a members"),
        ("a gift added _x dollars", "the club raised another _x dollars", "a sponsor gave the club _x dollars"),
        ("the club spent _x dollars on rent", "a fee cost the club _x dollars", "the club paid _x dollars for food"),
        ("How many dollars does the club have now?", "What is the final balance in dollars?"),
        "How many dollars short of its goal of _d dollars is the club now?",
        "How many whole grants of _d dollars can the club afford now?",
        "After funding as many grants of _d dollars as possible, how many dollars would remain?",
    ),
    _Scene(
        ("the balloon was _a meters above sea level", "the balloon's altitude was _a meters above sea level"),
        ("a balloon rose from sea level for _a minutes at _b meters per minute",
         "a balloon climbed _b meters per minute for _a minutes from sea level"),
        ("the balloon climbed _x meters", "it rose _x meters", "a gust lifted it _x meters"),
        ("it descended _x meters", "the balloon dropped _x meters", "it lost _x meters of altitude"),
        ("How many meters above sea level is the balloon now?", "What is its final altitude in meters above sea level?"),
        "How many more meters must the balloon rise to reach _d meters above sea level?",
        "How many full drops of _d meters can the balloon make without going below sea level?",
        "After as many drops of _d meters as possible without going below sea level, how many meters up is it?",
    ),
    _Scene(
        ("the film ran for _a seconds", "the film was _a seconds long"),
        ("a film consisted of _a clips of _b seconds each",
         "a film had _b seconds of footage in each of its _a scenes"),
        ("the editor added _x seconds", "a new scene extended it by _x seconds", "the film grew by _x seconds"),
        ("the editor cut _x seconds", "the film shrank by _x seconds", "the editor removed _x seconds"),
        ("How many seconds long is the film now?", "What is the new running time in seconds?"),
        "How many more seconds would bring the film to a running time of _d seconds?",
        "How many complete clips of _d seconds can be cut from the edited film?",
        "If the edited film is split into as many clips of _d seconds as possible, how many seconds remain?",
    ),
    _Scene(
        ("the course had _a students", "there were _a students taking the course"),
        ("a course began with _a classes of _b students each",
         "a course opened with _b students in each of _a classes"),
        ("another _x students enrolled", "_x students joined the course", "_x more students signed up"),
        ("_x students withdrew", "_x students dropped out", "_x students left the course"),
        ("How many students are enrolled now?", "How many students are in the course at the end?"),
        "How many more students would bring enrollment to _d?",
        "How many full teams of _d students can be formed now?",
        "If the students form as many teams of _d as possible, how many students would be left without a team?",
    ),
    _Scene(
        ("the score was _a points", "the player had _a points"),
        ("a player earned _a bonuses of _b points each",
         "a player scored _b points in each of _a rounds"),
        ("a bonus added _x points", "the score rose by _x points", "the player won another _x points"),
        ("a penalty cost _x points", "the player lost _x points", "the judge deducted _x points"),
        ("What is the final score in points?", "How many points does the player have now?"),
        "How many more points does the player need to reach _d points?",
        "How many prizes worth _d points each can the player buy with the final score?",
        "After buying as many prizes as possible at _d points each, how many points would be left?",
    ),
    _Scene(
        ("the tank held _a liters of water", "there were _a liters of water in a tank"),
        ("water ran into an empty tank for _a minutes at _b liters a minute",
         "an empty tank took in _b liters of water per second for _a seconds"),
        ("rain added _x liters", "another _x liters flowed in", "a pump supplied _x liters"),
        ("_x liters leaked out", "a hose drained _x liters", "_x liters were used for watering"),
        ("How many liters of water are in the tank now?", "How much water remains in liters?"),
        "How many more liters of water are needed to reach _d liters in the tank?",
        "How many buckets of _d liters each can be filled completely with the remaining water?",
        "After filling as many buckets of _d liters as possible, how many liters are left in the tank?",
    ),
    _Scene(
        ("the bike race covered _a kilometers", "the cycling route was _a kilometers long"),
        ("a bike race consisted of _a laps of _b kilometers each",
         "a cycling route covered _b kilometers on each of _a stages"),
        ("a detour added _x kilometers", "a new loop extended the route by _x kilometers",
         "the organizers lengthened the route by _x kilometers"),
        ("a shortcut saved _x kilometers", "the organizers shortened the route by _x kilometers",
         "the organizers removed _x kilometers from the route"),
        ("How long is the revised route in kilometers?", "How many kilometers must a cyclist now ride?"),
        "How many more kilometers would make the revised route _d kilometers long?",
        "How many full stretches of _d kilometers fit in the revised route?",
        "After riding as many full stretches of _d kilometers as possible, how many kilometers are left to ride?",
    ),
)


def _sentence(text):
    return text[0].upper()+text[1:]+"."


def _template(rng, scene, ops):
    product = ops[0]=="*"
    start = rng.choice(scene.product if product else scene.start)
    events = []
    for i in range(int(product),2):
        choices = scene.gains if ops[i]=="+" else scene.losses
        events.append(rng.choice(choices).replace("_x",problems._SLOTS[i+1]))
    if not product and start.startswith("the ") and rng.random()<.25:
        start = f"before {events[0]}, {start}. After that, {events[1]}"
    else:
        for event in events:
            join = rng.choice((". ", ". ", ", then ", ". Next, ", " and then "))
            start += join+(event[0].upper()+event[1:] if join==". " else event)
    body = _sentence(start)
    if len(ops)==2:
        ask = rng.choice(scene.questions)
    else:
        ask = {"r-":scene.target,"//":scene.quotient,"%":scene.remainder}[ops[-1]]
    frame = f"{ask} {body}" if rng.random()<.25 else f"{body} {ask}"
    return (frame+" "+rng.choice(problems._SUFFIXES)).strip()


_INCREASE = re.compile(r"\b(boarded|picked up|got on|added|raised|gave|climbed|rose|lifted|"
                       r"extended|grew|enrolled|joined|signed up|won|flowed in|supplied|lengthened)\b")
_DECREASE = re.compile(r"\b(got off|dropped off|left|spent|cost|paid|descended|dropped|lost|"
                       r"cut|shrank|removed|withdrew|deducted|leaked out|drained|used|saved|shortened)\b")


def _read(prompt):
    """Recompute the answer from the rendered language, without slots or labels."""
    text = prompt.lower()
    question, = re.findall(r"(?:^|(?<=\. ))[^.?]+\?",text)
    text = text.replace(question,"").strip()
    parts = re.split(r"\. (?:(?:next|after that), )?|, then | and then ",text.rstrip("."))
    facts = [s for s in parts if re.search(r"\d",s)]
    if facts[0].startswith("before "):
        event,start = facts.pop(0)[7:].split(", ")
        facts[:0] = [start,event]
    first,*events = facts
    counts = [int(n) for n in re.findall(r"\d+",first)]
    if len(counts)==2 and re.search(r"\b(each|per|liters a minute)\b",first):
        total = counts[0]*counts[1]
    else:
        total, = counts
    for event in events:
        amount, = map(int,re.findall(r"\d+",event))
        up,down = bool(_INCREASE.search(event)),bool(_DECREASE.search(event))
        if up==down:
            raise ValueError("Ambiguous change in story")
        total += amount if up else -amount
    tail = re.findall(r"\d+",question)
    if not tail:
        return total
    size, = map(int,tail)
    if "as many" in question:
        return divmod(total,size)[1]
    if re.search(r"\b(full|whole|complete|completely|prizes)\b",question):
        return divmod(total,size)[0]
    if re.search(r"\b(more|short)\b",question):
        return size-total
    raise ValueError("Unknown story question")


def _row(template, values, ops):
    words = WORD.findall(template)
    slots = problems._SLOTS[:len(values)]
    positions = [words.index(s) for s in slots]
    for slot,value in zip(slots,values,strict=True):
        template = template.replace(slot,str(value))
    answer = _read(template)
    if problems._result(values,ops)!=answer:
        raise ValueError("Story and arithmetic disagree")
    return template,str(answer),positions,ops.copy()


def groups(seed):
    """Change one amount or the requested quantity, preserving all other facts."""
    rng = Random(seed)
    while True:
        ops = list(rng.choice(("+-","-+","*+","*-")))
        if rng.random()<.3:
            ops.append(rng.choice(("r-","//","%")))
        # Redraw the quantities, not the story type. Otherwise the realistic
        # limit on repeated groups skews the distribution toward addition.
        values = problems._values(ops,rng)
        while values is None or (ops[0]=="*" and values[0]>20):
            values = problems._values(ops,rng)
        scene = rng.choice(_SCENES)
        template = _template(rng,scene,ops)
        alt = ops.copy()
        if ops[-1] in ("//","%") and rng.random()<.5:
            alt[-1] = "%" if ops[-1]=="//" else "//"
            if problems._result(values,ops)==problems._result(values,alt):
                continue
            questions = {"//":scene.quotient,"%":scene.remainder}
            other = template.replace(questions[ops[-1]],questions[alt[-1]])
            changed = values
        else:
            changed = problems._change(values,ops,rng)
            if changed is None:
                continue
            other = template
        yield _row(template,values,ops),_row(other,changed,alt)
