"""Paired instruction lessons with a second check against the actual prompt.

Only the locally authored training split supplies targets. The check below
does not receive the writer's random choices. It reads the request back and
checks the entire reference, including distracting names and changed facts.
"""
from datetime import datetime, timedelta
import json
from random import Random
import re

from . import instructions as original

SHORT = ("request", "pickup", "dispatch")


def _short(rng, family):
    """Change one requested field or fact, keeping all other context fixed."""
    names = rng.sample(original.PEOPLE[0].split(), 2)
    projects = rng.sample(original.PROJECTS[0].split(), 2)
    days = sorted(rng.sample(original.DAYS, 2), key=original.DAYS.index)
    if family == "request":
        verb = rng.choice(("review", "send", "check", "update"))
        document = rng.choice(("proposal", "budget", "schedule", "outline"))
        time = rng.choice(("noon", "10 am", "2 pm", "4 pm"))
        variable = rng.randrange(3)
        for i in (0, 1):
            person, project, day = [values[i if j == variable else 0]
                                    for j, values in enumerate((names, projects, days))]
            action = f"{verb} the {project} {document} by {time} on {day}"
            yield (f"Ask {person} to {action}. Use one polite sentence and address them by name.",
                   f"{person}, could you please {action}?")
    elif family == "pickup":
        times = rng.sample(range(9, 18), 2)
        places = [f"{project} Hall on {day} at {hour:02d}:00"
                  for project, day, hour in zip(projects, days, times, strict=True)]
        text = f"My pickup changed from {places[0]} to {places[1]}."
        for i, version in enumerate(("original", "revised")):
            yield f"{text} Copy only the {version} pickup location, day and time exactly as written.", places[i]
    elif family == "dispatch":
        items = rng.sample(original.THINGS[0].split(), 2)
        counts = rng.sample(range(2, 80), 2)
        notes = " ".join(f"On {day}, {who} shipped {n} {item}."
                         for day, who, n, item in zip(days, names, counts, items, strict=True))
        for i, day in enumerate(days):
            yield (f"{notes} For {day}, fill in the format 'sender / count item' and return only that line.",
                   f"{names[i]} / {counts[i]} {items[i]}")


def _fields(pattern, text):
    match = re.search(pattern, text)
    if match is None:
        raise ValueError("Missing instruction facts")
    return match.groups()


def _expected(kind, q):
    """Recover allowed answers independently from the text, without executing it."""
    if kind == "request":
        person, action = _fields(r"^Ask (\w+) to ([^.]+)\.", q)
        return (f"{person}, could you please {action}?",)
    if kind == "pickup":
        first, second, slot = _fields(r"changed from (.+?) to (.+?)\. Copy only the (original|revised) ", q)
        return ({"original": first, "revised": second}[slot],)
    if kind == "dispatch":
        day, = _fields(r"For (\w+),", q)
        sender, goods = _fields(rf"On {day}, (\w+) shipped (\d+ \w+)\.", q)
        return (f"{sender} / {goods}",)
    if kind == "update":
        name, subject, status, action, deadline, day = _fields(
            r"Address (\w+) by name\. The (.+?) is ([^.]+)\. I will (.+?) by (.+?) on (\w+)\.", q)
        if status == "approved" and action == "send the file":
            return (f"Hi {name}, the {subject} has been approved. I’ll send it by {deadline} on {day}.",
                    f"Hello {name}, the {subject} is approved. I’ll send you the file by {deadline} on {day}.")
        if not status.startswith("on hold because ") or not action.endswith(f"on {day} and report back"):
            raise ValueError("Inconsistent delivery promise")
        return (f"Hi {name}, the {subject} is {status}. I’ll {action} by {deadline} that day.",)
    if kind == "invitation":
        host, event, room, day, time, backup, later, free = _fields(
            r'^(\w+) wrote to \w+, "Can you join our (.+?) at (.+?) on (\w+) at (\d+:00)\? '
            r'We could also meet at (.+?) on (\w+) at that time\." .+? only free on (\w+)\.', q)
        if free == day:
            return (f"Thank you for inviting me, {host}. I can join the {event} at {room} on {day} at {time}.",)
        if free != later:
            raise ValueError("No available invitation slot")
        return (f"Thanks for the invitation, {host}. I can’t make {day}, so could we meet at "
                f"{backup} on {later} at {time} instead?",)
    if kind == "copyedit":
        tense, name, verb, middle = _fields(r"simple (present|past).*\n(\w+) (\w+) (.+) keep an copy", q)
        past = tense == "past"
        return (f"{name} {verb}{'ed' if past else 's'} {middle} {'kept' if past else 'keeps'} a copy of each receipt.",)
    if kind == "redact":
        person, site = _fields(r'occurrence of (\w+) .*exact text "(\w+)"', q)
        replacements = {person: "[person]", site: "[site]"}
        return (re.sub(r"\b\w+\b", lambda m: replacements.get(m[0], m[0]), q.splitlines()[1]),)
    if kind == "custody":
        item, = _fields(r"ended up with the (\w+)\?", q)
        sender, owner = re.findall(rf"(\w+) gave the {item} to (\w+)", q)[-1]
        return (f"{owner} has the {item} because {sender} handed them to {owner}.",)
    if kind == "choice":
        limit, = _fields(r"within (\d+) days", q)
        quotes = sorted((int(price), name, int(days)) for name, price, days in
                        re.findall(r"(\w+) costs \$(\d+) and takes (\d+) days", q))
        cost, winner, duration = next(row for row in quotes if row[2] <= int(limit))
        cheapest, slow, delay = quotes[0]
        reason = ("It has the lowest price of all three." if cost == cheapest else
                  f"The cheaper {slow} option would take {delay} days, beyond the deadline.")
        return (f"Choose {winner} at ${cost} for delivery in {duration} days. {reason}",)
    if kind == "roster":
        state, = _fields(r"only (open|closed) tickets in ascending", q)
        entries = re.findall(rf"Ticket (\d+) \({state}\) belongs to (\w+)", q)
        rows = [dict(id=n, owner=p) for n, p in sorted((int(k), v) for k, v in entries)]
        return (json.dumps(rows, separators=(",", ":")),)
    if kind == "schedule":
        start, = _fields(r"starts at (\d+:\d+)", q)
        work = sum(map(int, re.findall(r"(\d+) minutes", q)))
        pause, = _fields(r"(\d+)-minute break", q)
        breaks = int(pause) * 2
        end = datetime.strptime(start, "%H:%M") + timedelta(minutes=work + breaks)
        return (f"The activities take {work} minutes and the two breaks add {breaks} minutes. "
                f"That makes {work + breaks} minutes in total, so the event ends at {end:%H:%M}.",)
    if kind == "total":
        need, item, units = _fields(r"needs (\d+) (\w+)\. A sealed pack contains (\d+)", q)
        count, rest = divmod(int(need), int(units))
        count += bool(rest)
        supply = count * int(units)
        return (f"Order {count} packs. That gives {count} × {units} = {supply} {item}, "
                f"leaving {supply - int(need)} extra after meeting the request for {need}.",)
    if kind == "exception":
        minimum, name, visits, signed = _fields(
            r"at least (\d+) visits\..*? (\w+) is active, has logged (\d+) visits and (has|does not have) a signed", q)
        if int(visits) >= int(minimum):
            raise ValueError("Waiver does not change eligibility")
        yes = signed == "has"
        reason = ("The signed waiver lets an active member borrow despite the shortfall." if yes else
                  "Without a signed waiver, even active members must meet the visit requirement.")
        return (f"{'Yes' if yes else 'No'}, {name} has {visits} visits against a minimum of {minimum}. {reason}",)
    raise ValueError("Unknown instruction family")


def verify(family, prompt, answer):
    if answer not in _expected(family, prompt):
        raise ValueError(f"Unfaithful {family} answer")


def _brief(kind, prompt):
    """Prefer concise requests with the same source facts and answer obligations."""
    if kind == "update":
        facts, _ = prompt.split(" Give the status,")
        return (facts + " Exclude the other review. State the current status and explain any delay. "
                "Include my next action and deadline. Only promise to send approved work.")
    if kind == "invitation":
        facts, host = prompt.split(" Thank ")
        return (facts + f" Thank {host.split(',')[0]}. Accept the first slot if free. Otherwise decline and ask "
                "for the second slot. Give the chosen day, time and venue in two sentences. Don't sign.")
    if kind == "copyedit":
        task, note = prompt.split("\n")
        request, _ = task.split(" throughout.")
        return (request + " in both sentences. Preserve every name, count and recurring day. "
                "Use US spelling.\n" + note)
    if kind == "choice":
        offers, _ = prompt.split(" Recommend the cheapest")
        return offers + " Pick the least expensive option that arrives in time. Explain why, with cost and duration."
    if kind == "roster":
        tickets, _ = prompt.split(" in ascending")
        return (tickets + " in ascending order by number. Output a compact JSON array. "
                'Each object needs "id" as an integer followed by "owner" as a string.')
    if kind == "total":
        facts, request = prompt.split(" There is no existing stock and packs cannot be split. ")
        question, _ = request.split(" Show the multiplication")
        return (facts + " I have none on hand and must buy whole packs. " + question +
                " Multiply to check the order and state the surplus.")
    if kind == "exception":
        policy, member = prompt.split(" A signed waiver removes the visit requirement but does not replace active membership. ")
        return policy + " A signed waiver excuses missing visits. Active membership is still required. " + member
    return prompt


def training():
    train, dev = original.build()
    rows = [(k, _brief(k, q), a) for k, q, a in train]
    prompts = {original.normal(q) for _, q, _ in rows + dev}
    if len(prompts) != len(rows) + len(dev):
        raise ValueError("Duplicate or reserved instruction prompt")
    answers = {original.normal(a) for _, _, a in rows + dev}
    rng = Random(22103)
    for family in SHORT:
        count = 0
        for _ in range(2000):
            pair = list(_short(rng, family))
            requests = {original.normal(q) for q, _ in pair}
            replies = {original.normal(a) for _, a in pair}
            if len(requests) != 2 or len(replies) != 2 or prompts & requests or answers & replies:
                continue
            prompts.update(requests)
            answers.update(replies)
            rows.extend((family, q, a) for q, a in pair)
            count += 1
            if count == 300:
                break
        if count != 300:
            raise ValueError(f"Insufficient distinct {family} pairs")
    for row in rows:
        verify(*row)
    return rows
