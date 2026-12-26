"""Counterfactual recipient, date, deadline, and event changes."""
from random import Random
import re

NAMES = "Jade Irene Felix Rae Lila Hugo Imani Vikram Ravi Ana Farah Claire Iris Miguel Nora Amos Lars Priya".split()
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
EVENTS = ("library visit", "design check", "board meeting", "photography class", "garden tour",
          "drawing workshop", "music lesson", "team lunch", "football practice", "winter concert")


def verify(kind, q, a):
    if kind=="request":
        m = re.search(r"\b([A-Z][a-z]+) to ((?:review|send|return|sign|share|update) the [\w ]+ by [\w :]+)\.", q)
        if m and a == f"{m[1]}, could you please {m[2]}?":
            return
    elif kind=="reminder":
        event = q.splitlines()[-1]
        if event.startswith("The ") and a == "Just a reminder that the " + event[4:]:
            return
    raise ValueError("Message lost or invented information")


def training():
    rng = Random(23201)
    rows = []
    seen = set()
    for i in range(2400):
        kind = "request" if i%2 else "reminder"
        days = rng.sample(DAYS,2)
        places = rng.sample(NAMES,2)
        hour = f"{rng.randrange(1,6)}:{rng.choice(('00','15','30','45'))} pm"
        event = rng.choice(EVENTS)
        style = rng.choice(("brief","polite","short","friendly","one-sentence"))
        job = rng.choice(("review","send","return","sign","share","update"))
        item = rng.choice(("supply list","floor plan","cost report","trip schedule","order","proposal"))
        preamble = rng.choice(("Rewrite this as", "Turn this into", "Write","Draft","Rephrase this as"))
        ask = rng.choice(("Politely ask","Ask","Write a short message asking","Draft one polite sentence asking"))
        pair = []
        for j in (0,1):
            day = days[j if i%4 < 2 else 0]
            who = places[0 if i%4 < 2 else j]
            if kind=="request":
                action = f"{job} the {item} by {hour} on {day}"
                q = f"{ask} {who} to {action}. Use one sentence."
                a = f"{who}, could you please {action}?"
            else:
                detail = f"the {event} is on {day} at {hour} in {who} Hall."
                q = f"{preamble} a {style} reminder. Keep the details unchanged.\nThe {detail[4:]}"
                a = "Just a reminder that " + detail
            pair.append((kind,q,a))
        if not any(q in seen for _,q,_ in pair):
            rows.extend(pair)
            seen.update(q for _,q,_ in pair)
        if len(rows)==1100:
            break
    for row in rows:
        verify(*row)
    return rows
