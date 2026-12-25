"""Bounded duration plans for opt-in Reason 3.0. No generated expressions."""
from dataclasses import dataclass
from itertools import combinations
import re

from axiom_calculator import calculate
from axiom_plans import schedule

_MIN = r"(?:minutes?|mins?)"
_FACT = re.compile(rf"\b([1-9]\d{{0,2}})(?:[ -]*(?:more )?({_MIN})\b| *(%|percent\b))", re.I)
_PARALLEL = re.compile(
    r"\b(?:parallel|simultaneous(?:ly)?|concurrent(?:ly)?|at (?:the )?same time|together|"
    r"side by side|both (?:start|begin) now|two \w+ (?:start|begin) now|same start|from now, one|starting now, (?:my|the)|starting when the (?!booking|session|break|slot|window)|go in with|as soon as both|start(?:s|ed)? both|both start|alongside|at once|same instant|in tandem)\b")
_SEQUENCE = re.compile(
    r"\b(?:then|after|before|followed by|back[- ]to[- ]back|one (?:right )?after|in (?:order|sequence|succession)|"
    r"consecutive(?:ly)?|sequential(?:ly)?|one at a time|in turn|no overlap|without overlap|serial(?:ly)?|"
    r"first|finally|next|afterward|following|straight through|no breaks|one by one|successively|in a row|immediately|right away|successive)\b")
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


def _project(text, facts):
    """Resolve named durations, then consume each dependency clause once."""
    if not re.search(r"\b(?:earliest|minimum|concurrent\w*|parallel|unlimited|independent\w*)\b", text, re.I):
        return None
    if re.search(r"\b(?:or|except|unless|single worker|one worker|cannot|not|only one|delay|slack|idle|latest)\b",
                 text, re.I):
        return None
    # Replace durations with inert markers so numbers cannot be mistaken for names.
    for i, fact in reversed(list(enumerate(facts))):
        text = text[:fact.start()] + f"@{i}" + text[fact.end():]
    durations, needs = {}, {}

    def bind(name, index):
        if name in durations:
            raise ValueError
        durations[name] = int(facts[int(index)][1])

    def pair(m):
        bind(m[1], m[3])
        bind(m[2], m[4])
        return f"{m[1]} and {m[2]}"

    text = re.sub(r"\b([A-Z]) and ([A-Z]) (?:can |may )?run in parallel after ([A-Z]) ends, taking "
                  r"@(\d) and @(\d) respectively", r"Once \3 ends, \1 and \2 take @\4 and @\5 respectively", text)
    text = re.sub(r"\b([A-Z]) and ([A-Z]) (?:can |may )?(?:start together and |run (?:in parallel|concurrently) for )?"
                  r"(?:(?:take|last|need) )?@(\d) and @(\d),? respectively", pair, text)
    for match in re.finditer(r"@(\d)", text):
        prefix = text[:match.start()]
        left = re.search(r"\b([A-Z])\b\s*(?:[(:=]|,? (?:which )?(?:takes|lasts|needs|runs for|requires|is))?\s*$", prefix)
        if not left:
            left = re.search(r"\b([A-Z]) (?:needs|requires|waits for) (?:both )?[A-Z](?: and [A-Z])?"
                             r"(?: finished| complete| to finish)? and (?:takes|lasts) $", prefix)
        if not left:
            left = re.search(r"\b([A-Z]) (?:needs both complete|follows [A-Z]) and (?:takes|lasts) $", prefix)
        if not left:
            return None
        bind(left[1], match[1])
    if len(durations) != len(facts) or not set(re.findall(r"\b[A-Z]\b", text)) <= durations.keys():
        return None
    text = re.sub(r"\s*(?:\(@\d\)|(?:takes|lasts|needs|runs for|requires|is|:) @\d|@\d)", "", text)
    target = re.search(r"\b(?i:what|how|when)\b[^?!.]*\b([A-Z])\b", text)
    if target and re.search(r"\b(?:all tasks|whole project)\b", text[target.start():], re.I):
        text = text[:target.start()]
        target = None
    if target:
        text = text[:target.start()]
    # Separate independent edge assertions before extracting their subjects.
    text = re.sub(r" and (?=[A-Z] (?:after|follows|depends on|requires|waits for|must follow) )", ". ", text)
    text = text.replace("must follow ", "follows ")
    previous = []
    for clause in re.split(r"[.;?!]", text):
        labels = re.findall(r"\b[A-Z]\b", clause)
        if not labels:
            continue
        fork = re.fullmatch(r"\s*(?:Once|After) ([A-Z]) (?:ends|finishes), ([A-Z]) and ([A-Z])", clause)
        if fork:
            for job in fork[2], fork[3]:
                needs.setdefault(job, set()).add(fork[1])
            previous = labels[1:]
            continue
        if (not re.match(r"\s*(?:only )?after it (?:ends|finishes)", clause, re.I)
                and re.search(r"\b[A-Z] and [A-Z] (?:both )?(?:follow|depend|start|begin|wait|need|require)\b", clause)):
            return None
        if len(re.findall(r"\b(?:after|before|precedes|depends on|follows|requires|needs|waits for)\b", clause)) > 1:
            return None
        if re.search(r"\b(?:before|precedes)\b", clause):
            if len(labels) != 2 or not re.search(r"\b[A-Z] (?:and )?(?:must finish )?(?:before|precedes) (?:task )?[A-Z]\b", clause):
                return None
            needs.setdefault(labels[1], set()).add(labels[0])
        elif re.match(r"\s*(?:only )?after it (?:ends|finishes)", clause, re.I):
            if len(previous) != 1:
                return None
            for job in labels:
                needs.setdefault(job, set()).add(previous[0])
        elif re.search(r"\b(?:depends on|requires|needs|waits for|follows|after)\b", clause):
            if len(labels) == 1 and re.search(r"\b(?:needs|requires|waits for) both\b", clause) and len(previous) == 2:
                parents = previous
            elif len(labels) >= 2 and re.search(
                    r"\b[A-Z] (?:and )?(?:(?:can |must )?(?:starts?|begins?|runs?) )?"
                    r"(?:depends on|requires|needs|waits for|follows|after) (?:both )?(?:task )?[A-Z]\b", clause):
                relation = re.search(r"\b(?:depends on|requires|needs|waits for|follows|after)\b", clause)
                if len(re.findall(r"\b[A-Z]\b", clause[:relation.start()])) != 1:
                    return None
                parents = labels[1:]
            else:
                return None
            needs.setdefault(labels[0], set()).update(parents)
        if re.search(r"\b(?:until|prerequisite|following|later than|subsequent|blocked|once|when|prior|"
                     r"immediately|start together)\b", clause, re.I):
            return None
        previous = labels
    if not needs:
        return None
    if target:
        # Only answer a named target if the target requires every other job.
        ancestors = {target[1]}
        for _ in durations:
            ancestors.update(p for job in tuple(ancestors) for p in needs.get(job, ()))
        if ancestors != set(durations):
            return None
    return schedule(durations, needs).value


def _adjust(text, facts):
    rates = [f for f in facts if f[3]]
    jobs = [f for f in facts if f[2]]
    if len(rates) != 1 or len(jobs) != 2 or _PARALLEL.search(re.split(r"\bhow\b", text)[0]):
        return None
    up = re.search(r"\b(?:longer|more|increase\w*|extend\w*|extra|added|grow\w*|ris\w*|slower)\b", text)
    down = re.search(r"\b(?:shorter|less|cut\w*|reduc\w*|decrease\w*|shorten\w*|trim\w*|save\w*|shrink\w*|drop\w*)\b", text)
    if bool(up) == bool(down) or not (_SEQUENCE.search(text) or re.search(r"\b(?:append\w*|follows?|precedes?|starts with)\b", text)):
        return None
    if re.search(r"\b(?:speed|faster|slower|overall duration|remaining|left|original total)\b", text):
        return None
    rate = rates[0]
    if int(rate[1]) > 100:
        return None
    if rate.start() > jobs[1].end():
        if not re.search(r"\b(?:usual\w*|normally|originally)\b", text[jobs[0].end():jobs[1].start()]):
            return None
        jobs.reverse()
    elif re.search(
            r"\b(?:then|next|followed by)\b", text[jobs[0].end():rate.start()]):
        return None
    if re.search(r"\b(?:(?:second|last) (?:task|stage|step|part)|than (?:the |its |a )?|of the normal|of its normal)", text):
        return None
    first, second = (int(j[1]) for j in jobs)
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
                      r"booking|break|window|slot|session|deadline|from a|of a|covers|reserved?|booked|total|timebox|is in|limit of|booked the room)"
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


def decide(question, choose=None):
    """Return a checked duration, a clarification or an empty handoff to 2.9.10."""
    defer = ("", "")
    if not 1 <= len(question) <= 768 or not question.isprintable() or not question.isascii():
        return defer
    body = _FORMAT.sub("", question.strip()).strip()
    text = body.lower()
    if (not re.search(r"\b(?:minutes?|mins?)\b", text)
            or not re.search(r"\b(?:how (?:many|much|long)|elapsed|total|earliest|minimum|time left|duration|makespan|time remaining)\b", text)
            or re.search(r"\d:\d|\d[.,]\d|[-+]\s*\d|[{}<>@#$*/=\\]|\b(?:seconds?|hours?|days?|per|"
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
    if not facts or len(facts) > 5 or len(re.findall(r"\d+", text)) != len(facts):
        return defer
    if len(facts) >= 4 and not any(f[3] for f in facts) and not _LEFT.search(text):
        # Preserve the existing setup / parallel / cleanup agreement check.
        from axiom_reason_chat import route
        if route(question, 64)[1] == "specialist":
            return defer
    if re.search(r"\b(?:percentage|percent|reduction|cut|discount|increase|shorter|longer)\b", text) and not any(f[3] for f in facts):
        return ask("What is the percentage change?")
    if re.search(r"\b(?:pause|rest|wait|gap|break|delay) (?:of )?(?:some|a few|several|a while)\b", text):
        return ask("How long is the wait?")
    if re.search(r"\b(?:twice|repeats?|each|excluding|exclude|omit|except|double|triple|times|minus|subtract|"
                 r"half|every|rounds?|loops?)\b", text):
        return defer
    if re.search(r"\b(?:then|and|after|before) (?:i |we )?(?:wait|rest|pause|stop|take a break)\s*[,.;]", text):
        return ask("How long is the pause?")
    named = len(set(re.findall(r"\b[A-Z]\b", body)) - {"I"}) >= 2
    if named:
        text = re.sub(r"\b(?:can|may) overlap\b", "may run concurrently", text)
    if (_UNCLEAR.search(text) or re.search(r"\b(?:overlaps?|overlapping|a pause|a delay|a gap|a short|"
                                          r"wait for the|wait for a|have to wait|additional wait|some time|later than|a few|not sure)\b",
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
    if named:
        try:
            value = _project(body, facts)
        except ValueError:
            value = None
        return (value, "Reason") if value else ask("What are the durations and prerequisites for each task?")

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
        if re.search(r"\b(?:after|follows) all\b", narrative):
            return str(Plan(None, tuple(work[:3])).execute(values)), "Reason"
        if re.search(r"\bthree simultaneous\b", narrative):
            return str(Plan(None, tuple(work[1:])).execute(values)), "Reason"
        return defer
    if parallel:
        if len(work) == 2 or re.search(r"\ball (?:three |four )?(?:start|run|begin) (?:together|at once|simultaneously)", text):
            candidates = [Plan(budget, tuple(work))]
        else:
            candidates = [Plan(budget, pair) for pair in combinations(work, 2)]
            # Resolve a unique independent stage without inference.
            if len(work) == 3:
                serial = [i for i in work if _serial_evidence(text, facts, i)]
                if re.search(r"\b(?:after|before) \d+ minutes? of |\bpreparing\b", narrative) and _PARALLEL.search(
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
