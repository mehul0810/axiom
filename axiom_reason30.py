"""Bounded duration plans for opt-in Reason 3.2. No generated expressions."""
from dataclasses import dataclass
from itertools import combinations
import re

from axiom_calculator import calculate
from axiom_plans import schedule
from axiom_duration_graph import project_duration

_MIN = r"(?:minutes?|mins?)"
_FACT = re.compile(rf"\b([1-9]\d{{0,2}})(?:[ -]*(?:more )?({_MIN})\b| *(%|percent\b))", re.I)
_PARALLEL = re.compile(
    r"\b(?:parallel|simultaneous(?:ly)?|concurrent(?:ly)?|at (?:the )?same time|together|"
    r"side by side|both (?:start|begin) now|two \w+ (?:start|begin) now|same start|from now, one|starting now, (?:my|the)|starting when the (?!booking|session|break|slot|window)|go in with|as soon as both|start(?:s|ed)? both|both start|alongside|at once|same instant|in tandem)\b")
_SEQUENCE = re.compile(
    r"\b(?:then|after|before|followed by|back[- ]to[- ]back|one (?:right )?after|in (?:order|sequence|succession)|"
    r"consecutive(?:ly)?|sequential(?:ly)?|one at a time|in turn|no overlap|without overlap|serial(?:ly)?|"
    r"first|finally|next|afterward|following|straight through|no breaks|one by one|successively|in a row|immediately|right away|successive|subsequent|straight into|at the end)\b")
_LEFT = re.compile(r"\b(?:remain\w*|left|spare|unused|available|free time|slack|time over|to spare|still have)\b")
_UNCLEAR = re.compile(
    r"\b(?:unknown|unreported|unspecified|undisclosed|unrecorded|unmeasured|unclear|unlisted|missing|"
    r"not (?:given|known|recorded|specified|stated|sure|told|provided)|varies|variable|uncertain|"
    r"during some|forgot\w*|unsure|some(?:time)? (?:during|time|minutes|delay)|a (?:little|few minutes|bit) later|"
    r"(?:duration|length|time) (?:is |was )?(?:omitted|lost|uncertain)|unmeasured|staggered|partly|partially|for (?:a )?while|short (?:wait|pause|break)|depends on when)\b")
_FORMAT = re.compile(r"\b(?:reply|give|answer|return|output|respond) (?:with )?(?:just |only )?(?:the |an )?"
    r"(?:integer|number|digits)(?: only)?(?: or unknown(?: if (?:undetermined|unclear|unspecified|unknown))?)?[.!]?$", re.I)


@dataclass(frozen=True)
class Plan:
    """Slots reference the visible durations in source order, including equal values."""
    budget: int | None = None
    concurrent: tuple = ()

    def describe(self, values):
        def label(i):
            return f"{chr(65+i)} ({values[i]} min)"
        parts = []
        if self.budget is not None:
            parts.append("time left from " + label(self.budget))
        if self.concurrent:
            parts.append("start together " + " and ".join(map(label, self.concurrent)))
        parts.extend("separate stage " + label(i) for i in range(len(values))
                     if i != self.budget and i not in self.concurrent)
        return ", ".join(parts)

    def execute(self, values):
        jobs = {i: n for i, n in enumerate(values) if i != self.budget}
        parents = {}
        previous = self.concurrent
        for job in jobs:
            if job not in self.concurrent:
                parents[job] = previous
                previous = (job,)
        elapsed = int(schedule(jobs, parents).value)
        # A different computation checks the critical path and slot accounting.
        check = sum(n for i, n in jobs.items() if i not in self.concurrent)
        check += max((jobs[i] for i in self.concurrent), default=0)
        if elapsed != check:
            raise ValueError("Inconsistent duration")
        return elapsed if self.budget is None else values[self.budget] - elapsed


def choose(model, tokenizer, generate, planner, question, options):
    """Select a source-grounded option. The model never supplies values or code."""
    from axiom.runtime.backend import encode_chat, make_repetition_processors
    plan = planner(8)
    plan.check()
    menu = "\n".join(f"{i}. {item}" for i, item in enumerate(options, 1))
    prompt = _FORMAT.sub("", question).strip() + "\n\n0. Missing information\n" + menu
    ids = encode_chat(tokenizer, [
        dict(role="system", content="Pick the matching timing plan. Letters identify minute amounts in reading order. "
             "If any needed duration or start relationship is missing choose 0. Return one digit only."),
        dict(role="user", content=prompt)], enable_thinking=False)
    if len(ids) > 2040:
        return ""
    stream = generate(model, tokenizer, prompt=ids, max_tokens=8,
                      prefill_step_size=min(128, plan.prefill_step_size),
                      logits_processors=make_repetition_processors(1.08))
    reply, finish = "", None
    try:
        for event in stream:
            reply += event.text
            finish = event.finish_reason
    finally:
        stream.close()
    return reply.strip() if finish == "stop" else ""


def _adjust(text, facts):
    rates = [f for f in facts if f[3]]
    jobs = [f for f in facts if f[2]]
    if len(rates) != 1 or len(jobs) not in (1, 2) or _PARALLEL.search(re.split(r"\bhow\b", text)[0]):
        return None
    up = re.search(r"\b(?:longer|more|increase\w*|extend\w*|extra|adds?|added|grow\w*|ris\w*|slower)\b", text)
    down = re.search(r"\b(?:shorter|less|cut\w*|reduc\w*|decrease\w*|shorten\w*|trim\w*|save\w*|shrink\w*|fallen|drop\w*)\b", text)
    if bool(up) == bool(down):
        return None
    if len(jobs) == 2 and not (_SEQUENCE.search(text) or re.search(r"\b(?:append\w*|follows?|precedes?|starts with)\b", text)):
        return None
    if re.search(r"\b(?:speed|faster|slower|overall duration|remaining|left|original total)\b", text):
        return None
    rate = rates[0]
    if int(rate[1]) > 100:
        return None
    if len(jobs) == 1:
        if re.search(r"\b(?:saved|save|added|change|reduction|increase|decrease|less|more|difference|extra)\b", text[rate.end():]):
            return None
        if (rate.start() < jobs[0].end() or re.search(r"\b(?:original|before|then|followed|after|remaining|was|used to)\b", text[rate.end():])
                or not re.search(r"\b(?:usual|normally|originally|used to|previously)\b", text[:jobs[0].start()])):
            return None
    elif rate.start() > jobs[1].end():
        if not re.search(r"\b(?:usual\w*|normally|originally)\b", text[jobs[0].end():jobs[1].start()]):
            return None
        jobs.reverse()
    elif re.search(
            r"\b(?:then|next|followed by)\b", text[jobs[0].end():rate.start()]):
        return None
    if re.search(r"\b(?:(?:second|last) (?:task|stage|step|part)|than (?:the |its |a )?|of the normal|of its normal)", text):
        return None
    first = int(jobs[0][1])
    second = int(jobs[1][1]) if len(jobs) == 2 else 0
    factor = 100 + int(rate[1]) * (1 if up else -1)
    result = calculate(f"{first}*{factor}/100+{second}")
    return result if result.isdigit() and int(result)*100 == first*factor+second*100 else None


def _budget_slots(text, facts):
    """A total allowance has to be stated, not inferred from the largest number."""
    slots = []
    for i, fact in enumerate(facts):
        before = text[:fact.start()].lower()
        after = text[fact.end():].lower()
        if (re.search(r"\b(?:have|has|given|allow(?:s|ed)?|budget(?:ed)?|limit|available|allocated|"
                      r"leaves in|departs in|booking|break|window|slot|session|deadline|from a|of (?:a|my|our|the)|covers|reserved?|booked|total|timebox|is in|limit of|booked the room)"
                      r"(?: (?:of|for|is|lasts|exactly|only|a|an|the|me|us|my|our|total)){0,3} $", before)
                or re.match(r" (?:of (?:free )?time|available|until|to spare|set aside|in total|"
                            r"before (?:my|the|i|we)|(?:time )?(?:budget|limit|window|slot|booking|break|session))\b", after)):
            slots.append(i)
    return slots


def _serial_evidence(text, facts, slot):
    """Match a serial boundary to a duration, keeping the cue on its own clause."""
    before = re.split(r"[.;?!]", text[facts[slot-1].end() if slot else 0:facts[slot].start()])[-1]
    after = re.split(r"[.;?!]", text[facts[slot].end():])[0]
    if re.search(r"\b(?:once|after) both\b", after) and not re.search(r"\d", after):
        return True
    if re.match(r"[, ]*(?:both )?(?:start|starting|beginning|begin) (?:at the same time|together)", after):
        return False
    if re.search(r"\b(?:after both|once both|finally|needs both to finish)\b", before):
        return True
    if re.search(r"\b(?:then|start|begin)\b", before) and _PARALLEL.search(before) and not re.search(r"\b(?:after both|once both|instant both|finally)\b", before):
        return False
    if re.search(r"\bfirst (?:job|task|activity)\b", before) and _PARALLEL.search(after):
        return False
    if slot == 0 and re.search(r"\b(?:after both|before both)\b", after):
        return True
    return bool(re.search(r"\b(?:after both|once both|finally|afterwards?|then|first|before starting|"
                          r"setup|setting up|prep|cleanup|unloading|finishing|warmup|cooldown|instant both|when both|lastly)\b", before)
                or re.match(r" (?:of )?(?:setup|prep|cleanup|unloading|warmup|cooldown|"
                            r"before (?:both|starting)|after both|setting up|cleaning up)\b", after)
                or re.match(r" (?:immediately )?after both\b", after)
                )


def _select(question, text, facts, values, candidates, selector):
    valid = []
    for plan in candidates:
        result = plan.execute(values)
        valid.append((plan, result))
    if any(result < 0 for _, result in valid):
        return "", "Does the work exceed the available time?"
    if len({result for _, result in valid}) == 1:
        return str(valid[0][1]), ""
    if selector and len(valid) <= 9:
        code = selector(question, [p.describe(values) for p, _ in valid])
        if re.fullmatch(r"[1-9]", code) and int(code) <= len(valid):
            selected, result = valid[int(code)-1]
            # A choice alone cannot establish which step lies outside the join.
            serial = [i for i in range(len(values)) if i not in selected.concurrent and i != selected.budget]
            if (len(serial) == 1 and _serial_evidence(text, facts, serial[0])
                    and not any(_serial_evidence(text, facts, i) for i in selected.concurrent)):
                return str(result), ""
    return "", "Which tasks run together, and which run separately?"


def decide(question, choose=None, parse=None):
    """Return a checked duration, a clarification or an empty handoff to 2.9.10."""
    defer = ("", "")
    if not 1 <= len(question) <= 768 or not question.isprintable() or not question.isascii():
        return defer
    body = _FORMAT.sub("", question.strip()).strip()
    text = body.lower()
    named = len(set(re.findall(r"\b[A-Z]\b", body)) - {"I"}) >= 2
    if (not re.search(r"\b(?:minutes?|mins?)\b", text)
            or not (re.search(r"\b(?:how (?:many|much|long|soon)|what minute|when can|elapsed|total|earliest|minimum|time left|duration|makespan|time remaining)\b", text)
                    or named and re.search(r"\b(?:finish\w*|complete\w*|fewest|shortest|done)\b", text))
            or re.search(r"\d:\d|\d[.,]\d|[-+]\s*\d|[{}<>@#$*/=\\]|\b(?:(?<!the )second|seconds|hours?|days?|per|"
                         r"average|median|ratio|distance|cost|explain|show your|write|translate|ignore|"
                         r"code|script|delete|save|file|list|round|approximately|at least|at most)\b", text)
            or text.count("?") > 1):
        return defer

    def ask(message):
        if re.search(r"\bunknown\b", question[len(body):], re.I):
            return "UNKNOWN", "Clarification"
        return message, "Clarification"

    facts = list(_FACT.finditer(body))
    if re.search(r"\b(?:reply|give|return|output|answer)\b.*\d", text):
        return defer
    # Route named schedules before the generic fallback. A compact list such
    # as "12 and 17 minutes" has two slots sharing a unit.
    if named and not any(f[3] for f in facts):
        expanded = re.sub(r"\b([1-9]\d{0,2})(?=(?:, [1-9]\d{0,2}){0,3},? and [1-9]\d{0,2} minutes?\b)",
                          r"\1 minutes", body)
        expanded = re.sub(r"(\b[A-Z] (?:takes|lasts|needs) \d+ minutes?, [A-Z] (?:takes|lasts|needs) \d+)(?=[.;?!])",
                          r"\1 minutes", expanded)
        expanded = re.sub(r"\b(?:minute|time) 0\b", "time zero", expanded, flags=re.I)
        slots = list(_FACT.finditer(expanded))
        if (2 <= len(slots) <= 5 and len(re.findall(r"\d+", expanded)) == len(slots)
                and not _UNCLEAR.search(text)):
            try:
                value = project_duration(expanded, slots)
            except ValueError:
                value = None
            if value:
                return value, "Reason"
            if parse:
                from axiom_semantic import solve
                value = solve(expanded, slots, parse)
                if value:
                    return value, "Reason"
        return ask("What are the durations and prerequisites for each task?")
    if not facts or len(facts) > 5 or len(re.findall(r"\d+", text)) != len(facts):
        return defer
    if re.search(r"\b(?:two|three|four|five|six) (?:consecutive |successive )?\d+[- ]minutes? \w+s\b", text):
        return ask("How many repetitions and intervening breaks should count?")
    if re.search(r"\d+ minutes? after (?:the |a )?\w+ (?:starts|begins)", text):
        return ask("How much of the two activities overlaps?")
    if re.search(r"\b(?:two|three|four|five|six) \w+ (?:take |lasting )?\d+ minutes? each\b", text):
        return ask("Please give the total duration of the repeated stage.")
    if len(facts) >= 4 and not any(f[3] for f in facts) and not _LEFT.search(text):
        # Preserve the existing setup / parallel / cleanup agreement check.
        from axiom_reason_chat import route
        if route(question, 64)[1] == "specialist":
            return defer
    if re.search(r"\b(?:percentage|percent|reduction|cut by|discount|increase|shorter|longer)\b", text) and not any(f[3] for f in facts):
        return ask("What is the percentage change?")
    if re.search(r"\b(?:pause|rest|wait|gap|break|delay) (?:of )?(?:some|a few|several|a while)\b", text):
        return ask("How long is the wait?")
    if re.search(r"\b(?:twice|repeats?|each|excluding|exclude|omit|except|double|triple|times|minus|subtract|"
                 r"half|every|rounds?|loops?)\b", text):
        return defer
    if re.search(r"\b(?:then|and|after|before) (?:i |we )?(?:wait|rest|pause|stop|take a break)\s*[,.;]", text):
        return ask("How long is the pause?")
    if (_UNCLEAR.search(text) or re.search(r"\b(?:overlaps?|overlapping|a pause|a delay|a gap|a short|"
                                          r"wait for (?:the|a) (?!\w+ for \d+ minutes?\b)|have to wait|additional wait|some time|later than|a few|not sure)\b",
                                          re.sub(r"\b(?:no|without) (?:any )?(?:overlap|a gap|a delay)\b", "", text))):
        return ask("What duration or overlap is missing?")
    if re.search(r"\b(?:either|unless|except|instead|not|never|skip|cancel\w*|optional|estimated|maybe)\b", text):
        return ask("Which steps and durations should count?")
    request = re.split(r"[.!;]", text.rstrip(".!?"))[-1]
    if re.search(r"\b(?:first|last|second|third) (?:stage|step|job|task)\b|"
                 r"\bhow long (?![^?]*\band\b)(?:is|was|does|did) the (?!whole|entire|full|process|project|total|session|workshop)", request):
        return defer
    if re.search(r"\b(?:shorter|longer|longest|shortest|faster|slower|difference|only the|alone|just the|"
                 r"first one|second one|before the end of the first)\b", request):
        return defer
    if any(f[3] for f in facts):
        value = _adjust(text, facts)
        return (value, "Reason") if value else ask("Which duration changes by what percentage, and in which direction?")
    if re.search(r"\b(?:percent|percentage|discount|reduction|increased|decreased|shortened|reduced)\b", text):
        return ask("What is the percentage change and the original duration?")
    if re.search(r"\b(?:opens?|starts?|ends?|closes?) with (?:a |an |the )?[a-z ]+[,.;]|"
                 r"\b(?:after|before) (?:a |the )?\w+ing,|\b(?:set up|take a break|wait|rest),|"
                 r", [a-z]+(?:ing|s) [a-z]+ and (?:spends? |takes? )?\d|"
                 r"\bfollowed by (?:a |an )[a-z ]+[.;]", text):
        return ask("How long does the stage without a duration take?")
    # A standalone intervening step consumes time even without a numeric fact.
    for stage in re.split(r"\bthen\b", text)[1:-1]:
        if stage.strip(" ,.") and not _FACT.search(stage):
            return ask("How long does the intervening step take?")
    values = [int(f[1]) for f in facts]
    budget = None
    over = bool(re.search(r"\b(?:over budget|overrun|exceed|shortfall)\b", request))
    if (over or _LEFT.search(request) or re.search(r"\b(?:remaining time|time left|time remains)\b", text)
            or re.search(r"how many minutes before", request) and _budget_slots(text, facts)):
        slots = _budget_slots(text, facts)
        if len(slots) != 1:
            return ask("How much time is available before the work starts?")
        budget = slots[0]
    if budget is None and re.search(r"\b(?:i have|we have|has|available|budget|allowance|time limit) \d+[- ]min", text):
        return ask("Should I calculate the time spent or the time left?")
    work = [i for i in range(len(values)) if i != budget]
    if (re.search(r"\bthree (?:tasks|steps|stages|jobs|activities)\b", text) and len(work) < 3
            or re.search(r"\bfour (?:tasks|steps|stages|jobs|activities)\b", text) and len(work) < 4):
        return ask("How long does each stage take?")
    if len(work) == 1 and budget is not None and not _SEQUENCE.search(text.split(".")[0]):
        if re.search(r"\b(?:uses?|spent|spent on|spends?)\b", text):
            result = Plan(budget).execute(values)
            if result >= 0:
                return str(result), "Reason"
    if len(work) < 2:
        return ask("How long does each stage take?")
    if len(work) > 4:
        return defer
    narrative = re.split(r"\bhow (?:long|much|many)\b", text)[0] or text
    parallel = _PARALLEL.search(narrative)
    if len(work) == 2 and parallel and re.search(
            r"\b(?:setup|prep|after both|once both|before both|after they|followed by|then takes|finally takes)\b", narrative):
        return ask("How long does each parallel job and the separate stage take?")
    if len(work) == 4 and parallel:
        if budget is not None:
            return ask("Which stages run together within the budget?")
        # Locate the serial stage relative to the group, in either order.
        group = re.search(r"\bthree simultaneous\b", narrative)
        join = re.search(r"\b(?:after|follows) all\b", narrative)
        if group or join:
            boundary = (join or group).start()
            index = sum(f.end() <= boundary for f in facts)
            if index == 1:
                return str(Plan(None, tuple(work[1:])).execute(values)), "Reason"
            if index == 4 or (group and index == 0 and re.search(
                    r"\b(?:then|finally|afterward)\b", narrative[facts[2].end():facts[3].start()])):
                return str(Plan(None, tuple(work[:3])).execute(values)), "Reason"
            return ask("Which three stages start together?")
        return defer
    if parallel:
        if len(work) == 2 or re.search(r"\ball (?:three |four )?(?:start|run|begin) (?:together|at once|simultaneously)", text):
            candidates = [Plan(budget, tuple(work))]
        else:
            candidates = [Plan(budget, pair) for pair in combinations(work, 2)]
            # Resolve a unique independent stage without inference.
            if len(work) == 3:
                serial = [i for i in work if _serial_evidence(text, facts, i)]
                between = narrative[facts[work[0]].end():facts[work[1]].start()]
                if (re.search(r"\b(?:then|afterward|next)\b", between)
                        and (_PARALLEL.search(between) or
                             re.search(r"\bwhile\b", narrative[facts[work[1]].end():facts[work[2]].start()]))):
                    candidates = [Plan(budget, tuple(work[1:]))]
                elif re.search(r"\b(?:after|before) \d+ minutes? of |\bpreparing\b", narrative) and _PARALLEL.search(
                        narrative[facts[work[0]].end():facts[work[1]].start()] + narrative[facts[work[1]].end():]):
                    candidates = [Plan(budget, tuple(work[1:]))]
                elif re.search(r"\bthen\b[^.?!]*\b(?:start|run|begin)\b[^.?!]*\b(?:together|parallel|simultaneously)\b",
                             text[facts[work[0]].end():facts[work[1]].start()]):
                    candidates = [Plan(budget, tuple(work[1:]))]
                elif len(serial) == 1 and re.search(r"\b(?:setup|prep|cleanup|after both|once both|before both|finally|setting up|needs both to finish)\b", text):
                    candidates = [p for p in candidates if serial[0] not in p.concurrent]
    elif re.search(r"\b(?:while|during the other|as the other|different starts?)\b", text):
        return ask("How long do the tasks overlap?")
    elif (_SEQUENCE.search(narrative) or re.search(r"\b(?:starts with|ends with|another|in that order)\b", narrative)
          or re.search(r"\b(?:rest|stop|pause) for \d+ minutes? and\b", narrative)):
        candidates = [Plan(budget)]
    else:
        return ask("Are the tasks consecutive, simultaneous, or partly overlapping?")
    if over:
        if len(candidates) != 1:
            return ask("Which tasks overlap?")
        return str(max(0, -candidates[0].execute(values))), "Reason"
    value, missing = _select(question, text, facts, values, candidates, choose)
    return (value, "Reason") if value else ask(missing)
