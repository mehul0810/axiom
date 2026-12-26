"""Locally authored, paired tasks with executable checks on the answer contract.

No external text, model responses or benchmark files are read. The last
request in each family and its named entities are reserved for development.
"""
from datetime import datetime, timedelta
import json
from random import Random
import re

from model.nano.tokenizer import Tokenizer
from model.nano11.sources import normal


PEOPLE = (
    "Alex Sam June Devin Priya Dara Tess Leo Eli Omar Noor Mia Rosa Jo Ben Kai Mara Eden Finn Grace Remy "
    "Jay Davi Rina Theo Imran Aria Bonnie Angie Nia Neil Hugo Nina Sofia Ruth Max",
    "Raj Una Kofi Mira Ivo Paige Pedro Caitlin Asa Greta Luc Bela Jules Cora",
)
THINGS = (
    "folders labels posters cables maps cups reports badges pens cartons bowls stools notebooks "
    "flyers tablets markers boxes cards envelopes keys tickets brushes mugs pencils clips",
    "towels booklets crates stamps spoons gloves chairs signs cameras bottles",
)
PROJECTS = (
    "Beacon Harbor Willow Pine Summit Indigo Lotus Flint Plum Falcon Linden Coral Jasper Marble "
    "Brook Meadow Lake Sparrow Elm Glacier Delta Valley Hazel Fern Amber",
    "Ocean Laurel Cedar Maple Cloud Granite Cherry Sunset Reed Pebble",
)
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()


def check(answer, *, need=(), omit=(), sentences=0, lines=0, exact=None, obj=None):
    """Reject an unsupported fact, lost constraint or format drift before admission."""
    if not answer.strip() or answer != answer.strip():
        raise ValueError("Empty answer or surrounding whitespace")
    if any(str(x) not in answer for x in need) or any(str(x) in answer for x in omit):
        raise ValueError("Missing or unwanted content")
    if sentences and (len(re.findall(r"[.?!](?: |$)", answer)) != sentences or
                      answer[-1] not in ".?!" or "\n" in answer):
        raise ValueError("Sentence count")
    if lines and len(answer.splitlines()) != lines:
        raise ValueError("Line count")
    if exact is not None and answer != exact:
        raise ValueError("Incorrect transformation")
    if obj is not None:
        value = json.loads(answer)
        if value != obj or answer != json.dumps(obj, separators=(",", ":")):
            raise ValueError("JSON keys, order, values or types")


class Writer:
    def __init__(self, dev):
        self.dev = dev
        self.rng = Random(22042 if dev else 22041)

    def request(self, *options):
        return options[-1] if self.dev else self.rng.choice(options[:-1])

    def sample(self, pool, n):
        return self.rng.sample(pool[self.dev].split(), n)

    def update(self):
        person, reviewer = self.sample(PEOPLE, 2)
        job, other = self.sample(PROJECTS, 2)
        file = self.rng.choice(("proposal", "budget", "schedule", "design", "timeline", "outline"))
        day, later = sorted(self.rng.sample(DAYS, 2), key=DAYS.index)
        time = self.rng.choice(("noon", "9 am", "4 pm", "10 am", "3 pm"))
        issue, fix = self.rng.choice((
            ("two dates conflict", "check the calendar"), ("a page is missing", "restore the page"),
            ("the totals disagree", "recheck the figures"), ("a link is broken", "repair the link")))
        ask = self.request("Write a short client update.", "Turn these notes into a polite message.",
                           "Draft a candid follow-up.", "What should I tell the client in one paragraph?")
        for ready in (True, False):
            status = "approved" if ready else f"on hold because {issue}"
            action = "send the file" if ready else f"{fix} on {day} and report back"
            prompt = (f"{ask} Address {person} by name. The {job} {file} is {status}. "
                      f"I will {action} by {time} on {day}. "
                      f"{reviewer} has a separate {other} review on {later}. "
                      "Give the status, any reason and my next step with its deadline. "
                      "Omit the separate review. Promise delivery only if approved.")
            if ready:
                answer = self.rng.choice((
                    f"Hi {person}, the {job} {file} has been approved. I’ll send it by {time} on {day}.",
                    f"Hello {person}, the {job} {file} is approved. I’ll send you the file by {time} on {day}."))
            else:
                answer = (f"Hi {person}, the {job} {file} is on hold because {issue}. "
                          f"I’ll {fix} on {day} and report back by {time} that day.")
            check(answer, need=(person, job, file, day, time, "approved" if ready else issue,
                                "send" if ready else fix), omit=(other, later, "hold" if ready else "send"),
                  sentences=2)
            yield prompt, answer

    def invitation(self):
        sender, guest = self.sample(PEOPLE, 2)
        venue, backup = self.sample(PROJECTS, 2)
        event = self.rng.choice(("workshop", "rehearsal", "planning session", "seminar", "book club"))
        day, later = sorted(self.rng.sample(DAYS, 2), key=DAYS.index)
        hour = self.rng.randrange(9, 17)
        ask = self.request("Reply to this invitation in my voice.", "Write my RSVP.",
                           "Can you draft a friendly response for me?", "Write back to the organizer as me.")
        for available in (day, later):
            q = (f'{sender} wrote to {guest}, "Can you join our {event} at {venue} Hall '
                 f'on {day} at {hour}:00? We could also meet at {backup} Hall on {later} at that time." '
                 f"I'm {guest} and only free on {available}. {ask} Thank {sender}, accept the first slot "
                 "if possible or decline and request the alternative. Include the day, time and place of "
                 "the slot I can attend. Use two sentences without a signature.")
            if available == day:
                a = (f"Thank you for inviting me, {sender}. I can join the {event} at {venue} Hall "
                     f"on {day} at {hour}:00.")
            else:
                a = (f"Thanks for the invitation, {sender}. I can’t make {day}, so could we meet at "
                     f"{backup} Hall on {later} at {hour}:00 instead?")
            check(a, need=(sender, available, f"{hour}:00", venue if available == day else backup,
                           "can join" if available == day else "instead?"),
                  omit=(backup if available == day else venue,), sentences=2)
            yield q, a

    def copyedit(self):
        name, = self.sample(PEOPLE, 1)
        project, = self.sample(PROJECTS, 1)
        items, = self.sample(THINGS, 1)
        count = self.rng.randint(2, 98)
        day = self.rng.choice(DAYS)
        task = self.request("Proofread this note.", "Fix the grammar and spelling in this passage.",
                            "Correct the errors without adding commentary.", "Return a polished version only.")
        verb, past = self.rng.choice((("order", "ordered"), ("check", "checked"),
                                      ("label", "labeled"), ("pack", "packed")))
        source = (f"{name} {verb}s {count} {items} every {day}. The {project} team "
                  "keeps a copy of each receipt.")
        flawed = source.replace(f"{verb}s ", f"{verb} ", 1).replace("keeps a", "keep an").replace(
            "receipt.", "reciept.")
        for tense in ("present", "past"):
            q = (f"{task} Use the simple {tense} throughout. Keep the two sentences, names, "
                 f"quantities and weekly schedule. Use American English.\n{flawed}")
            a = (source if tense == "present" else
                 f"{name} {past} {count} {items} every {day}. The {project} team kept a copy of each receipt.")
            target = source if tense == "present" else source.replace(verb+"s ", past+" ", 1).replace("keeps", "kept")
            check(a, exact=target, omit=("reciept", "an copy"), sentences=2)
            yield q, a

    def redact(self):
        owner, helper = self.sample(PEOPLE, 2)
        site, = self.sample(PROJECTS, 1)
        items, = self.sample(THINGS, 1)
        units = self.rng.randrange(2, 80)
        day = self.rng.choice(DAYS)
        text = (f"{owner} collected {units} {items} from {helper} at {site} Hall. "
                f"{helper} asked {owner} to return them on {day}.")
        task = self.request("Prepare this entry for a shared log.", "Hide the specified details.",
                            "Give me a redacted copy.", "Can you remove identifying details from this entry?")
        for hide in (owner, helper):
            others = helper if hide == owner else owner
            venue = f"{site} Hall" if self.dev else site
            q = (f'{task} Replace every occurrence of {hide} with [person] and the exact text '
                 f'"{venue}" with [site]. Leave everything else unchanged. Return only the edited text.\n{text}')
            a = text.replace(hide, "[person]").replace(venue, "[site]")
            check(a, exact=text.replace(venue, "[site]").replace(hide, "[person]"), sentences=2,
                  need=(others, day, units), omit=(hide, site))
            if a.count("[person]") != 2 or a.count("[site]") != 1:
                raise ValueError("Wrong redaction scope")
            yield q, a

    def custody(self):
        a, b, c, d = self.sample(PEOPLE, 4)
        first, second = self.sample(THINGS, 2)
        site, = self.sample(PROJECTS, 1)
        task = self.request("Trace the handoffs.", "Read this shift log.", "Use the following notes.",
                            "Work out who has the items from this account.")
        events = [(a, first, b), (c, second, a), (b, first, d), (a, second, c)]
        if self.dev:
            events.extend([(d, first, c), (c, second, b)])
        owners = {first:a, second:c}
        for sender, item, receiver in events:
            if owners[item] != sender:
                raise ValueError("Impossible transfer")
            owners[item] = receiver
        log = " ".join(f"{x} gave the {item} to {y}." for x,item,y in events)
        transfers = ((first,c,d), (second,b,c)) if self.dev else ((first,d,b), (second,c,a))
        for item, who, sender in transfers:
            q = (f"{task} At {site} Hall, {log} Who ended up with the {item}? "
                 "Name the holder and explain the final handoff in one sentence.")
            a1 = f"{who} has the {item} because {sender} handed them to {who}."
            last = next(e for e in reversed(events) if e[1] == item)
            check(a1, need=(f"{owners[item]} has the {item}", f"{last[0]} handed them to {last[2]}"),
                  sentences=1)
            yield q, a1

    def choice(self):
        ports = self.sample(PROJECTS, 3)
        prices = sorted(self.rng.sample(range(20, 90), 3))
        delays = sorted(self.rng.sample(range(2, 10), 3), reverse=True)
        offers = list(zip(ports, prices, delays))
        self.rng.shuffle(offers)
        task = self.request("Compare the shipping quotes.", "Help me choose a courier.",
                            "Which delivery plan should I take?", "Select one of these freight options.")
        details = ". ".join(f"{p} costs \u0024{cost} and takes {days} days" for p,cost,days in offers)
        for limit in delays[:2]:
            q = (f"{task} {details}. I need delivery within {limit} days, inclusive. "
                 "Recommend the cheapest qualifying option. Include its price, time and why it wins.")
            winner, cost, days = min((r for r in offers if r[2]<=limit),key=lambda r:r[1])
            why = ("It has the lowest price of all three." if limit==max(delays) else
                   f"The cheaper {ports[0]} option would take {delays[0]} days, beyond the deadline.")
            a = f"Choose {winner} at \u0024{cost} for delivery in {days} days. {why}"
            i = delays.index(limit)
            check(a, need=(f"Choose {ports[i]} at \u0024{prices[i]}", f"in {limit} days",
                           "lowest price" if i==0 else "beyond the deadline"), sentences=2)
            yield q, a

    def roster(self):
        people = self.sample(PEOPLE, 4)
        keys = self.rng.sample(range(10,99),4)
        data = [(k,p,"open" if i%2 else "closed") for i,(k,p) in enumerate(zip(keys, people))]
        self.rng.shuffle(data)
        text = "\n".join(f"Ticket {k} ({status}) belongs to {p}." for k,p,status in data)
        order = "descending" if self.dev else "ascending"
        for state in ("open","closed"):
            ask = self.request("Extract", "List", "Give me", "I need")
            q = (f"{text}\n{ask} only {state} tickets in {order} ticket number order. Return one compact "
                 'JSON array of objects with keys "id" (integer) and "owner" (string) in that order.')
            rows = [dict(id=k,owner=p) for k,p,s in sorted(data,reverse=self.dev) if s==state]
            a = json.dumps(rows,separators=(",",":"))
            ids = sorted(keys[1::2] if state=="open" else keys[::2],reverse=self.dev)
            check(a,lines=1,obj=[dict(id=i,owner=people[keys.index(i)]) for i in ids])
            yield q,a

    def schedule(self):
        event, = self.sample(PROJECTS,1)
        blocks = self.rng.sample(range(15,95,5),3)
        hour = self.rng.randint(8,14)
        minute = self.rng.choice((0,15,30,45))
        ask = self.request("Calculate the finish time.", "When will this session end?",
                           "Can you work out the end time?", "Find when the whole event wraps up.")
        for pause in self.rng.sample(range(5,26,5),2):
            q = (f"The {event} event starts at {hour:02d}:{minute:02d}. The talk lasts {blocks[0]} minutes, "
                 f"the discussion {blocks[1]} minutes and the demo {blocks[2]} minutes. "
                 f"Between consecutive activities there is a {pause}-minute break. {ask} "
                 "Explain the total duration including breaks and use a 24-hour clock.")
            duration = sum(blocks) + 2*pause
            h,m = divmod(hour*60+minute+duration,60)
            a = (f"The activities take {sum(blocks)} minutes and the two breaks add {2*pause} minutes. "
                 f"That makes {duration} minutes in total, so the event ends at {h:02d}:{m:02d}.")
            end = datetime(2020,1,1,hour,minute)+timedelta(minutes=sum(blocks+[pause,pause]))
            check(a,need=(f"{duration} minutes in total",end.strftime("%H:%M")),sentences=2)
            yield q,a

    def total(self):
        place, = self.sample(PROJECTS,1)
        item, = self.sample(THINGS,1)
        count = self.rng.randint(3,22)
        target = self.rng.randint(3,14)*count
        ask = self.request("How many packs should I order?", "Find the minimum order in packs.",
                           "What is the smallest number of packs I need?", "How many whole packs do we need?")
        for needed in (target,target+self.rng.randint(1,count-2)):
            q = (f"{place} School needs {needed} {item}. A sealed pack contains {count} {item}. "
                 f"There is no existing stock and packs cannot be split. {ask} "
                 "Show the multiplication and explain how many items will be left over.")
            packs = (needed+count-1)//count
            supply = packs*count
            a = (f"Order {packs} packs. That gives {packs} × {count} = {supply} {item}, "
                 f"leaving {supply-needed} extra after meeting the request for {needed}.")
            n = next(i for i in range(1,needed+1) if i*count>=needed)
            check(a,need=(f"Order {n} packs.",f"leaving {n*count-needed} extra"),sentences=2)
            yield q,a

    def exception(self):
        name, = self.sample(PEOPLE,1)
        venue, = self.sample(PROJECTS,1)
        minimum = self.rng.randint(4,26)
        count = self.rng.randint(2,minimum-1)
        ask = self.request("Explain the decision in two sentences.", "Give a two-sentence ruling.",
                           "Respond in two sentences with the reason.", "Use two sentences to justify your answer.")
        for waiver in (False,True):
            note = "has" if waiver else "does not have"
            q = (f"At {venue} Club, an active member can borrow equipment after at least {minimum} visits. "
                 "A signed waiver removes the visit requirement but does not replace active membership. "
                 f"{name} is active, has logged {count} visits and {note} a signed waiver. "
                 f"Can {name} borrow equipment? {ask} Mention the visits, threshold and waiver.")
            status = "Yes" if waiver else "No"
            reason = ("The signed waiver lets an active member borrow despite the shortfall." if waiver else
                      "Without a signed waiver, even active members must meet the visit requirement.")
            a = f"{status}, {name} has {count} visits against a minimum of {minimum}. {reason}"
            check(a,need=(f"{'Yes' if count>=minimum or waiver else 'No'}, {name}",f"{count} visits",
                          f"minimum of {minimum}","signed waiver"),sentences=2)
            yield q,a


FAMILIES = ("update","invitation","copyedit","redact","custody","choice","roster","schedule","total","exception")


def build():
    tok = Tokenizer()
    seen = set()
    answers = set()
    splits = []
    for dev in (True,False):
        writer = Writer(dev)
        rows = []
        goal = 6 if dev else 225
        for family in FAMILIES:
            n = 0
            for _ in range(goal*40):
                pair = list(getattr(writer,family)())
                prompts = {normal(q) for q,a in pair}
                results = {normal(a) for q,a in pair}
                if len(prompts)!=2 or len(results)!=2 or prompts & seen or results & answers:
                    continue
                if any(len(tok.encode(q))+len(tok.encode(a))+4>384 for q,a in pair):
                    raise ValueError("Excessive example length")
                seen.update(prompts)
                answers.update(results)
                rows.extend((family,q,a) for q,a in pair)
                n += 1
                if n==goal:
                    break
            if n!=goal:
                raise ValueError(f"Insufficient variety in {family}: {n} pairs")
        splits.append(rows)
    return splits[1],splits[0]
