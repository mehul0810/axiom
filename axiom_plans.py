"""Bounded, offline operations used by chat and /solve. No generated code."""

from calendar import monthrange
from dataclasses import dataclass
from datetime import date, timedelta
from graphlib import TopologicalSorter
import re


@dataclass(frozen=True)
class Result:
    value: str
    check: str


def _require(condition):
    if not condition:
        raise ValueError("Ambiguous or inconsistent constraints.")


def _clock(value):
    h, m = map(int, value.split(":"))
    _require(0 <= h < 24 and 0 <= m < 60)
    return h * 60 + m


def _display(minutes):
    h, m = divmod(minutes % 1440, 60)
    return f"{h:02}:{m:02}"


def first_slot(start, length, busy, stop=1440):
    """Check the earliest same-day gap in half-open intervals, including overlaps."""
    _require(0 <= start < stop <= 1440 and 0 < length <= 1440 and len(busy) <= 32)
    _require(all(0 <= a < b <= 1440 for a, b in busy))
    at = start
    for a, b in sorted(busy):
        if at + length <= a:
            break
        at = max(at, b)
    _require(at + length <= stop)
    # A minimum feasible start is the lower bound or a busy interval's end.
    def free(t):
        return t >= start and all(t + length <= a or t >= b for a, b in busy)
    _require(free(at) and not any(free(t) for t in [start, *(b for _, b in busy)] if t < at))
    return Result(_display(at), f"First free interval {_display(at)} to {_display(at + length)} ({length} min).")


def schedule(durations, needs):
    """Earliest finish with unlimited workers and finish-to-start dependencies."""
    _require(0 < len(durations) <= 32 and set(needs) <= durations.keys())
    _require(all(type(v) is int and 0 < v <= 1000000 for v in durations.values()))
    graph = {job: set(needs.get(job, ())) for job in durations}
    _require(all(parents <= durations.keys() for parents in graph.values()))
    finish, parent = {}, {}
    for job in TopologicalSorter(graph).static_order():
        prev = max(sorted(graph[job]), key=finish.get, default=None)
        parent[job] = prev
        finish[job] = durations[job] + finish.get(prev, 0)
    end = max(finish, key=finish.get)
    chain = []
    while end is not None:
        chain.append(end)
        end = parent[end]
    total = max(finish.values())
    # Feasible schedule plus a dependency path of the same duration proves minimality.
    _require(all(finish[p] <= finish[j] - durations[j] for j in graph for p in graph[j]))
    _require(sum(durations[j] for j in chain) == total)
    path = " + ".join(str(durations[j]) for j in reversed(chain))
    return Result(str(total), f"Critical path: {path} = {total}.")


def ordered(edges):
    """Decline partial orders with more than one valid linear extension."""
    _require(0 < len(edges) <= 64)
    graph = TopologicalSorter()
    for left, right in edges:
        graph.add(right, left)
    graph.prepare()
    result = []
    while graph.is_active():
        ready = graph.get_ready()
        _require(len(ready) == 1)
        result.append(ready[0])
        graph.done(ready[0])
    _require(all(result.index(a) < result.index(b) for a, b in edges))
    return result


def count_progression(start, end, step, inclusive=True):
    _require(step > 0 and start <= end)
    stop = end + int(inclusive)
    count = max(0, (stop - start + step - 1) // step)
    _require(count == len(range(start, stop, step)))
    return Result(str(count), f"Start {start}, stride {step}, exclusive stop {stop}.")


def threshold(fixed, rate, other_fixed, other_rate, strict):
    """Smallest nonnegative integer where the first total falls below the second."""
    gap, saving = fixed - other_fixed, other_rate - rate
    _require(saving > 0)
    n = max(0, (gap + int(strict) + saving - 1) // saving)

    def fits(x):
        a, b = fixed + x * rate, other_fixed + x * other_rate
        return a < b if strict else a <= b

    _require(fits(n) and (n == 0 or not fits(n - 1)))
    return Result(str(n), f"At {n} units the totals are {fixed + n * rate} and {other_fixed + n * other_rate}."
                  + (f" At {n - 1} the condition fails." if n else ""))


_DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
_DAY = "(?:" + "|".join(_DAYS) + ")"
_DATE = r"\b\d{4}-\d\d-\d\d\b"
_TIME = r"\b\d{1,2}:\d\d\b"
_CARDINALS = "zero one two three four five six seven eight nine ten eleven twelve".split()
_ORDINALS = "first second third fourth fifth sixth seventh eighth ninth tenth".split()
_NUM = r"(?:\d{1,7}|" + "|".join(_CARDINALS + _ORDINALS) + ")"


def number(token):
    word = token.lower()
    if word in _CARDINALS:
        return _CARDINALS.index(word)
    if word in _ORDINALS:
        return _ORDINALS.index(word) + 1
    return int(word)


_MONTHS = ("january february march april may june july august september october november december").split()
_MONTH = "(?:" + "|".join(_MONTHS) + ")"


def _named_date(match):
    month, day, year = match.groups()
    return date(int(year), _MONTHS.index(month) + 1, int(day)).isoformat()


def _monthly(q):
    rule = re.search(rf"\b(first|second|third|fourth|fifth|last) ({_DAY}) (?:in|of) ({_MONTH}) (\d{{4}})\b", q, re.I)
    if not rule:
        return
    ordinal, weekday, month, year = rule.groups()
    month, year = _MONTHS.index(month) + 1, int(year)
    first, size = monthrange(year, month)
    target = _DAYS.index(weekday.title())
    occurrences = range(1 + (target - first) % 7, size + 1, 7)
    day = occurrences[-1 if ordinal == "last" else _ORDINALS.index(ordinal)]
    result = date(year, month, day)
    _require(result.weekday() == target)
    return Result(result.isoformat(), f"{ordinal.title()} {weekday.title()} of {year}-{month:02d}.")


def _calendar(q):
    q = re.sub(rf"\b({_MONTH}) (\d{{1,2}}),? (\d{{4}})\b", _named_date, q)
    q = q.replace(" calendar days", " days").replace(" calendar day ", " day ")
    _require(not re.search(r"\b(?:working|workdays?|fortnightly)\b", q))
    dates = re.findall(_DATE, q)
    if dates:
        days = [date.fromisoformat(x) for x in dates]
        if len(days) == 1:
            start = end = days[0]
            offsets = list(re.finditer(rf"\b({_NUM}) (days?|weeks?) (before|after|later|earlier|from)\b", q))
            _require(len(offsets) <= 1 and len(re.findall(rf"\b{_NUM} (?:days?|weeks?)\b", q)) == len(offsets))
            offset = offsets[0] if offsets else None
            if offset:
                delta = number(offset[1]) * (7 if offset[2].startswith("week") else 1)
                if offset[3] in ("before", "earlier"):
                    delta *= -1
                end += timedelta(days=delta)
                _require((end - start).days == delta)
            if re.search(r"\b(?:day of (?:the )?week|weekday name|what weekday|which weekday)\b", q):
                return Result(_DAYS[end.weekday()], f"Calendar date {end.isoformat()}.")
            if offset:
                return Result(end.isoformat(), f"{(end-start).days:+d} days relative to {start.isoformat()}.")
        if len(days) == 2 and re.search(r"\b(?:how many|number of|count|elapsed)\b", q):
            start, end = days
            _require(start <= end)
            span = (end - start).days
            both = bool(re.search(r"\binclusive\b|including both|count both", q))
            _require(both or re.search(r"\belapsed\b|days (?:after|until)|difference", q))
            n = span + int(both)
            if "weekdays" in q:
                weeks, rest = divmod(n, 7)
                n = weeks * 5 + sum((start.weekday() + i) % 7 < 5 for i in range(rest))
            else:
                _require("days" in q)
            return Result(str(n), f"Calendar span {span} days. Both endpoints counted: {both}.")
        return
    if re.search(_MONTH, q):
        return _monthly(q)
    start = re.search(rf"\b(?:start(?:s|ing)?|begins?)(?: on)? (?:a )?({_DAY})\b", q, re.I)
    repeat = re.search(rf"\bevery ({_DAY})\b", q, re.I)
    length = re.search(rf"\b(?:lasts?|for|over) ({_NUM}) days\b", q)
    if start and repeat and length and re.search(r"\b(?:count|how many)\b", q):
        offset = (_DAYS.index(repeat[1].title()) - _DAYS.index(start[1].title())) % 7
        n = number(length[1])
        hits = len(range(offset, n, 7))
        _require(hits == n // 7 + int(offset < n % 7))
        return Result(str(hits), f"First matching weekday offset {offset} days, then every 7 days for {n} days.")


def _times(q):
    interval = rf"({_TIME})\s*(?:-|–|to)\s*({_TIME})"
    intervals = re.findall(interval, q)
    clocks = re.findall(_TIME, q)
    if intervals and len(clocks) == 2 * len(intervals) and "minutes" in q and "in total" in q:
        _require(not re.search(r"\b(?:free|busy|break|overlap|unavailable|except)\b", q))
        spans = sorted((_clock(a), _clock(b)) for a, b in intervals)
        _require(all(a < b for a, b in spans))
        _require(all(b <= c for (_, b), (c, _) in zip(spans, spans[1:])))
        minutes = sum(b - a for a, b in spans)
        return Result(str(minutes), f"{len(spans)} disjoint same-day intervals in minutes.")
    if intervals and ("earliest" in q or "first free" in q):
        _require(re.search(r"\b(?:busy|booked|appointments|meetings|blocked|occupied)\b", q)
                 and not re.search(r"\b(?:available|availability|buffer|break)\b", q))
        bounds = re.sub(interval, " ", q)
        minutes = re.search(r"\b(\d{1,4})[- ]min(?:ute)?s?\b", q)
        start = re.search(rf"(?:at or after|from|starting at|no earlier than)\s+({_TIME})", bounds)
        end = re.search(rf"(?:end by|finish by|no later than)\s+({_TIME})", bounds)
        _require(minutes and start and len(clocks) == len(intervals) * 2 + 1 + bool(end))
        return first_slot(_clock(start[1]), int(minutes[1]), [(_clock(a), _clock(b)) for a, b in intervals],
                          _clock(end[1]) if end else 1440)
    if len(clocks) == 2 and re.search(r"\b(?:elapsed|how many minutes|duration|minutes between)\b", q):
        a, b = map(_clock, clocks)
        _require(not re.search(r"\b(?:break|pause|exclude|excluding|subtract)\b", q))
        repeat = re.search(rf"\bevery ({_NUM}) minutes\b", q)
        if repeat:
            _require(a <= b and "until the next" in q and "starting" in q)
            step = number(repeat[1])
            _require(step > 0 and (b - a) % step != 0)
            wait = (a - b) % step
            _require((b + wait - a) % step == 0 and 0 < wait < step)
            return Result(str(wait), f"Every {step} minutes from {_display(a)}, next at {_display(b + wait)}.")
        _require(not re.search(r"\b(?:every|until|gap|each|remaining|free|longest)\b", q))
        delta = (b - a) % 1440
        _require(delta and "minutes" in q)
        return Result(str(delta), f"{_display(a)} plus {delta} minutes reaches {_display(b)}.")
    if len(clocks) == 1:
        _require(not re.search(r"\d[.]\d|\b(?:plus|minus|then)\b", q))
        parts = re.findall(rf"\b({_NUM})[- ](hours?|hrs?|minutes?|mins?)\b(?! (?:clock|format))", q)
        if parts and re.search(r"\b(?:start\w*|end\w*|arriv\w*|finish\w*|after|before|later|earlier|leaves)\b", q):
            _require(len(parts) <= 2 and len(set(unit[0] for _, unit in parts)) == len(parts))
            delta = sum(number(n) * (60 if unit.startswith("h") else 1) for n, unit in parts)
            if re.search(r"\b(?:before|earlier)\b", q) or re.search(
                    rf"\b(?:ends?|finishes?|arrives?) at {_TIME}", q):
                delta *= -1
            start = _clock(clocks[0])
            end = _display(start + delta)
            _require((_clock(end) - delta) % 1440 == start)
            return Result(end, f"{_display(start)} with a {delta:+d} minute offset, modulo 24 hours.")


def _dependencies(q):
    # A duration table plus explicit dependencies defines a critical-path problem.
    if re.search(r"\btakes? \d+ minutes? after\b", q):
        q = re.sub(r"\band (?=\w+ takes? \d+ minutes?)", ";", q)
        q = re.sub(r"\b(\w+) takes? (\d+) minutes? after (?:both )?([^.;?!]+)",
                   r"\1 takes \2 minutes. \1 needs \3", q)
        q = re.sub(r"\bboth start at minute zero\.", "", q)
        q = q.replace("with enough workers, ", "")
    if not re.search(r"\b(?:needs?|requires?|depends? on|waits? for)\b", q):
        return
    durations, needs = {}, {}
    parallel = []
    for line in re.split(r"[.;?!]\s*", q):
        line = line.strip()
        if not line:
            continue
        requires = re.fullmatch(r"(\w+) (?:needs?|requires?|depends? on|waits? for) (.+)", line)
        if requires:
            deps = re.split(r",\s*(?:and )?| and | \+ ", requires[2])
            _require(all(re.fullmatch(r"\w+", dep) for dep in deps))
            needs.setdefault(requires[1], set()).update(deps)
            continue
        together = re.fullmatch(r"(\w+) runs? (?:in parallel|concurrently) with (\w+)", line)
        if together:
            parallel.append(together.groups())
            continue
        if re.search(r"\d", line):
            for part in re.split(r",\s*(?:and )?| and ", line):
                entry = re.fullmatch(r"(\w+)(?: takes?| lasts?|:| =)? (\d{1,6})(?: min(?:ute)?s?)?", part)
                _require(entry and entry[1] not in durations)
                durations[entry[1]] = int(entry[2])
        else:
            _require(re.match(r"(?:minimum|total|how|when|what|at what|give|reply|return|answer)\b", line))
    if durations and needs and re.search(r"\b(?:minimum|earliest|total|how long|makespan)\b", q):
        _require(not re.search(r"\b(?:start|begin|starts|begins|slack|idle|delay|latest)\b", q))
        plan = schedule(durations, needs)
        ancestors = {}
        for job in TopologicalSorter({j: needs.get(j, ()) for j in durations}).static_order():
            parents = needs.get(job, set())
            ancestors[job] = parents.union(*(ancestors[p] for p in parents))
        _require(all(a in durations and b in durations and a != b and
                     a not in ancestors[b] and b not in ancestors[a] for a, b in parallel))
        target = re.search(r"\bdoes (\w+) finish\b", q)
        if target:
            _require(target[1] in ancestors and len(ancestors[target[1]]) == len(durations) - 1)
        return plan


def _sequence(text):
    retain = re.search(rf"\b(?:keep|retain|include) (?:the )?({_NUM}) (newest|oldest|latest) "
                       r"\w+ (?:plus|and|along with) all (tagged|marked|flagged|starred)\b", text, re.I)
    if retain:
        count, direction, tag = number(retain[1]), retain[2].lower(), retain[3].lower()
        listing = re.search(rf"\b(oldest to newest|newest to oldest): "
                            rf"([a-z](?: {tag})?(?:, *[a-z](?: {tag})?)+)(?=[.?!]|$)", text, re.I)
        _require(listing and not re.search(r"\b(?:only if|without|except|unless|not|discard|remove)\b", text, re.I))
        rows = re.split(r", *", listing[2])
        _require(len({item[0] for item in rows}) == len(rows))
        if listing[1].lower().startswith("newest"):
            rows.reverse()
        selected = rows[:count] if direction == "oldest" else rows[len(rows)-min(count, len(rows)):]
        kept = [item[0] for item in rows if item in selected or " " in item]
        if re.search(r"\bnewest first\b", text, re.I):
            kept.reverse()
        _require(kept and re.search(r"\b(?:oldest|newest) first\b", text, re.I))
        return Result("".join(kept), f"Union of the {direction} {count} and all {tag} items.")
    if re.search(r"\b(?:not|except|unless|either|or)\b", text, re.I):
        return
    # Preserve case in the labels. Only single-letter identifiers enter a result.
    relations = re.sub(r"\bimmediately ", "", text, flags=re.I)
    edges = re.findall(r"\b([a-z])\s+(?:(?:is|comes?|arrives?|finishes?|runs?|goes?) )?"
                       r"(before|after|precedes|follows)\s+([a-z])\b", relations, re.I | re.ASCII)
    if edges:
        _require(len(edges) == len(re.findall(r"\b(?:before|after|precedes|follows)\b", text, re.I)))
        names = ordered([(b, a) if rel.lower() in ("after", "follows") else (a, b) for a, rel, b in edges])
        _require(set(re.findall(r"\b[A-Z]\b", text)) <= set(names))
        if "immediately" in text.lower():
            adjacent = re.findall(r"\b([A-Z]) (?:comes |is )?immediately (before|after|precedes|follows) ([A-Z])\b", text)
            _require(len(adjacent) == text.lower().count("immediately"))
            _require(all(abs(names.index(a) - names.index(b)) == 1 for a, _, b in adjacent))
        if (re.search(r"\b(?:left to right|in order)\b", text, re.I)
                and re.search(r"\bletters\b[^.?!]*\bwithout spaces\b", text, re.I)
                and not re.search(r"\b(?:reverse|right to left|first \d|last \d)\b", text, re.I)):
            return Result("".join(names), "Unique ordering consistent with all parsed edges.")
        query = re.search(r"\b(?:which|what|who)\b[^.?!]*?\b(first|second|third|fourth|fifth|last)\b", text, re.I)
        if query:
            pos = query[1].lower()
            return Result(names[-1 if pos == "last" else _ORDINALS.index(pos)], f"Unique order: {', '.join(names)}.")
    if not re.search(r"\bconcatenate\b", text, re.I):
        return
    pairs = re.findall(r"\b([a-z])\s*=\s*(\d{1,6})\b", text, re.I | re.ASCII)
    if pairs and re.search(r"\b(?:alphabetical\w*|lexicographic\w*)\b", text, re.I):
        scores = {name: int(n) for name, n in pairs}
        _require(len(scores) == len(pairs) == text.count("="))
        direction = re.search(r"\b(highest|lowest|descending|ascending)\b", text, re.I)
        _require(direction and not re.search(r"\b(?:only|top|bottom) \d", text, re.I))
        sign = -1 if direction[1].lower() in ("highest", "descending") else 1
        names = sorted(scores, key=lambda k: (sign * scores[k], k))
        return Result("".join(names), "Sorted by numeric score, then by label.")
    sequence = re.search(r"\b[a-z](?:,\s*[a-z]\b){2,}", text, re.I | re.ASCII)
    policy = re.search(r"\b(first|last) occurrence\b", text, re.I)
    if sequence and policy:
        values = re.split(r",\s*", sequence[0])
        reverse = policy[1].lower() == "last"
        out = list(dict.fromkeys(reversed(values) if reverse else values))
        if reverse:
            out.reverse()
        return Result("".join(out), f"Keep each {policy[1].lower()} occurrence in input order.")


def _counts(q):
    step = re.search(rf"\bevery ({_NUM})(?:st|nd|rd|th)?\b", q)
    if step and re.search(r"\b(?:inclusive|through|at or before|exclusive)\b", q):
        bounds = re.findall(r"\b\d{1,7}\b", q[:step.start()] + " " + q[step.end():])
        _require(len(bounds) == 2 and not re.search(r"\b(?:except|excluding|skip|backward)\b", q))
        return count_progression(*map(int, bounds), number(step[1]), "exclusive" not in q)
    retry = re.search(rf"\b({_NUM}) retr(?:y|ies)\b", q)
    if retry and re.search(r"\ball fail\b|\bevery attempt fails\b", q):
        tasks = re.search(rf"\b({_NUM}) (?:tasks|jobs|requests|items|files|operations)\b", q)
        _require(tasks and re.search(r"\b(?:total|all) attempts\b", q))
        count, extra = number(tasks[1]), number(retry[1])
        return Result(str(count * (extra + 1)), f"{count} initial attempts plus {count * extra} retries.")
    if re.search(r"\b(?:smallest|least|minimum)\b", q):
        costs = re.findall(r"\b(?:plan|option|package) ([a-z]) (?:costs?|charges?) "
                           r"(?:(\d{1,7}) (?:\w+ )?plus )?(\d{1,7}) (?:\w+ )?per (\w+)", q)
        compare = re.search(r"\b([a-z]) (?:is|becomes) (strictly cheaper|cheaper|less expensive|no more expensive)\b", q)
        if len(costs) == 2 and compare:
            (a, fixed, rate, unit), (b, base, price, other) = costs
            _require(unit == other and a != b and compare[1] in (a, b))
            _require(len(re.findall(r"\d+", q)) == 2 + bool(fixed) + bool(base))
            args = (int(fixed or 0), int(rate), int(base or 0), int(price))
            if compare[1] == b:
                args = args[2:] + args[:2]
            return threshold(*args, strict=compare[2] != "no more expensive")


def solve(text):
    """Compute a candidate from a single short question or decline unsupported input."""
    if len(text) > 1024 or not text.replace("–", "-").isascii():
        return None
    text = " ".join(text.split())
    q = text.lower()
    if re.search(r"\b(?:unless|except|holiday\w*|dst|time zones?|business days?|excluding|not|am|pm|weekends?|months?|years?|seconds|single worker|one worker)\b", q):
        return None
    try:
        if re.search(_DATE, q) or re.search(rf"\b{_MONTH}\b", q) or re.search(rf"\bevery {_DAY}\b", text, re.I):
            return _calendar(q)
        if re.search(_TIME, q):
            return _times(q)
        return _dependencies(q) or _counts(q) or _sequence(text)
    except (ValueError, IndexError, OverflowError):
        return None
