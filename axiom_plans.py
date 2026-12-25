"""Bounded, offline operations used by chat and /solve. No generated code."""

from calendar import monthrange
from dataclasses import dataclass
from datetime import date, timedelta
from math import isqrt, lcm
from graphlib import TopologicalSorter
import re

from axiom_constraints import ordered, rank_table, solve_order, transform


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
    q = re.sub(rf"\bin (\d{{4}}), ({_MONTH}) (\d{{1,2}})\b", r"\2 \3, \1", q)
    q = re.sub(rf"\b(\d{{1,2}}) ({_MONTH}) (\d{{4}})\b", r"\2 \1, \3", q)
    q = re.sub(rf"\b({_MONTH}) (\d{{1,2}}),? (\d{{4}})\b", _named_date, q)
    q = q.replace(" calendar days", " days").replace(" calendar day ", " day ")
    q = re.sub(rf"\b(?:count(?:ing)?|go(?:ing)?|move|moving) back ({_NUM}) (days?|weeks?) from\b",
               r"\1 \2 before", q)
    weekdays = re.search(rf"\b({_NUM}) (?:working days?|workdays?|business days?) (after|before)\b", q)
    if weekdays:
        _require(len(re.findall(_DATE, q)) == 1 and number(weekdays[1]) <= 3660)
        _require(not re.search(r"\b(?:then|including|plus|additional|holiday\w*)\b", q))
        start = date.fromisoformat(re.search(_DATE, q)[0])
        direction = 1 if weekdays[2] == "after" else -1
        end = start
        remaining = number(weekdays[1])
        while remaining:
            end += timedelta(days=direction)
            remaining -= end.weekday() < 5
        return Result(end.isoformat(), f"Count Monday to Friday only, omitting the starting date {start}.")
    _require(not re.search(r"\b(?:working|workdays?|business days?)\b", q))
    q = re.sub(rf"\b(?:add|advance (?:the calendar )?by) ({_NUM}) (days?|weeks?)\b", r"\1 \2 later", q)
    q = re.sub(rf"\bsubtract ({_NUM}) (days?|weeks?) from\b", r"\1 \2 before", q)
    dates = re.findall(_DATE, q)
    if dates:
        days = [date.fromisoformat(x) for x in dates]
        if len(days) == 1:
            start = end = days[0]
            duration = re.search(r"\b(\d{1,5})-day\b", q)
            if duration and re.search(r"\bas day (?:one|1)\b", q) and re.search(r"\b(?:last|final) day\b", q):
                _require(int(duration[1]) > 0)
                end = start + timedelta(days=int(duration[1])-1)
                return Result(end.isoformat(), f"Include {start} in the {duration[1]} days.")
            numbered = re.search(r"\b(?:is|as) day 1\b.*\bdate is day (\d{1,6})\b", q)
            if numbered and int(numbered[1]) > 0:
                end = start + timedelta(days=int(numbered[1]) - 1)
                return Result(end.isoformat(), f"Count {start} as day one.")
            cycle = re.search(rf"\bevery ({_NUM}) days\b", q)
            if cycle and number(cycle[1]) > 0:
                stride = number(cycle[1])
                year = re.search(r"\bfirst [a-z ]*date in (\d{4})\b", q)
                which = re.search(r"\b(first|second|third|fourth|fifth) \w+ date\b", q)
                if year:
                    bound = date(int(year[1]), 1, 1)
                    n = max(0, ((bound-start).days + stride-1)//stride)
                    end = start + timedelta(days=n*stride)
                    _require(end.year == bound.year)
                elif which and "as the first" in q:
                    end = start + timedelta(days=(number(which[1])-1)*stride)
                else:
                    return
                return Result(end.isoformat(), f"Every {stride} days from {start}.")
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
                if re.search(r"\bmonth d{1,2}, yyyy\b", q):
                    return Result(f"{_MONTHS[end.month-1].title()} {end.day}, {end.year:04d}",
                                  f"{delta:+d} days relative to {start.isoformat()}.")
                return Result(end.isoformat(), f"{(end-start).days:+d} days relative to {start.isoformat()}.")
        if len(days) == 2 and re.search(r"\b(?:how many|number of|count|elapsed)\b", q):
            start, end = days
            _require(start <= end)
            span = (end - start).days
            if "how many nights" in q and not re.search(r"\b(?:extra|excluding|plus|minus)\b", q):
                return Result(str(span), f"Number of midnights between {start} and {end}.")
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
    day_number = re.search(r"\bweekday is day (\d{1,6})\b", q)
    if start and day_number and not repeat:
        n = int(day_number[1])
        _require(n > 0 and "after" not in q)
        return Result(_DAYS[(_DAYS.index(start[1].title()) + n-1) % 7], f"Day one is {start[1].title()}.")
    if start and repeat and length and re.search(r"\b(?:count|how many)\b", q):
        offset = (_DAYS.index(repeat[1].title()) - _DAYS.index(start[1].title())) % 7
        n = number(length[1])
        hits = len(range(offset, n, 7))
        _require(hits == n // 7 + int(offset < n % 7))
        return Result(str(hits), f"First matching weekday offset {offset} days, then every 7 days for {n} days.")


def _availability(q, clocks, intervals):
    """Compute free windows inside explicit opening hours, clipping and merging bookings."""
    window = re.search(rf"(?:between|opens at|available) ({_TIME}) (?:and closes at|and|to) ({_TIME})", q)
    duration = re.findall(r"\b(\d{1,4})[- ]minutes?\b", q)
    if "latest" in q and "finish by" in q and "otherwise free" in q:
        deadline = re.search(rf"finish by ({_TIME})", q)
        _require(deadline and len(duration) == 1 and len(clocks) == 1 + 2 * len(intervals))
        stop, length = _clock(deadline[1]), int(duration[0])
        # Mirror time around midnight to reuse the earliest-slot proof.
        busy = [(1440 - _clock(b), 1440 - _clock(a)) for a, b in intervals]
        mirrored = first_slot(1440-stop, length, busy)
        start = 1440 - _clock(mirrored.value) - length
        return Result(_display(start), f"Latest {length}-minute slot ending by {_display(stop)}.")
    if window and re.search(r"\b(?:calls|bookings|reserved|busy|blocked|appointments)\b", q):
        opening, closing = map(_clock, window.groups())
        _require(opening < closing and not re.search(r"\b(?:buffer|before|after|break|gap|tomorrow)\b", q))
        busy = re.findall(rf"({_TIME})\s*(?:-|–|to)\s*({_TIME})", q[window.end():])
        _require(busy and len(clocks) == 2 + 2 * len(busy))
        spans = sorted((_clock(a), _clock(b)) for a, b in busy)
        _require(all(opening <= a < b <= closing for a, b in spans))
        if "earliest" in q and len(duration) == 1:
            return first_slot(opening, int(duration[0]), spans, closing)
        _require(not duration and "minutes" in q and "free" in q)
        free = []
        cursor = opening
        for a, b in spans:
            free.append(max(0, a - cursor))
            cursor = max(cursor, b)
        free.append(closing - cursor)
        occupied = set().union(*(range(a, b) for a, b in spans))
        _require(sum(free) + len(occupied) == closing - opening)
        _require("longest" in q or "total" in q)
        value = max(free) if "longest" in q else sum(free)
        return Result(str(value), f"Free intervals in minutes: {[n for n in free if n]}.")
    if len(intervals) == 1 and len(clocks) == 2 and "gap" in q and "between" in q and "maximum" in q:
        gap = re.search(r"\b(\d+)[- ]minute gap\b", q)
        _require(gap and len(duration) == 2 and "only" in q and gap[1] == duration[1])
        start, end = map(_clock, clocks)
        size, rest = map(int, duration)
        _require(size > 0 and start < end)
        n = (end - start + rest) // (size + rest)
        _require(n * size + max(n-1, 0) * rest <= end-start < (n+1)*size + n*rest)
        return Result(str(n), f"Fit {size}-minute sessions with {rest} minutes only between sessions.")


def _times(q):
    q = re.sub(r"\b(?:12|24)[- ]hour (?=(?:time|clock|format|hh:mm)\b)", "", q)
    q = re.sub(r"\((?:12|24)-hour\)", "", q)
    q = re.sub(rf"\b({_NUM}) and a half hours?\b", r"\1 hours 30 minutes", q)
    q = re.sub(r"\b(?:one|an?) hour and a half\b", "90 minutes", q)
    q = re.sub(r"\bhalf an hour\b", "30 minutes", q)
    q = re.sub(r"\b(?:a )?quarter of an hour\b", "15 minutes", q)
    _require(not re.search(r"\b(?:half|quarter|third) (?:an? )?(?:hour|minute)", q))
    _require(not re.search(r"\b(?:dst|time zone|days later|days earlier)\b", q))
    if re.search(r"\b(?:utc|gmt)[+-]", q):
        zones = re.findall(r"\b(?:utc|gmt)([+-])(\d\d:\d\d)", q)
        _require(len(zones) == 2 and len(re.findall(_TIME, q)) == 3 and ("local" in q or "what time" in q))
        local = re.findall(_TIME, re.sub(r"(?:utc|gmt)[+-]\d\d:\d\d", "", q))
        _require(len(local) == 1 and q.index(local[0]) < q.index(zones[1][0] + zones[1][1]))
        a, b = [_clock(t) * (1 if sign == "+" else -1) for sign, t in zones]
        _require(max(abs(a), abs(b)) <= 840)
        return Result(_display(_clock(local[0]) - a + b), f"Change of UTC offset: {b-a:+d} minutes.")
    interval = rf"({_TIME})\s*(?:-|–|to)\s*({_TIME})"
    intervals = re.findall(interval, q)
    clocks = re.findall(_TIME, q)
    available = _availability(q, clocks, intervals)
    if available:
        return available
    if intervals and len(clocks) == 2 * len(intervals) and "minutes" in q and (
            "distinct minutes" in q or "work together" in q or "overlap" in q):
        spans = [(_clock(a), _clock(b)) for a, b in intervals]
        _require(len(spans) in range(2, 33) and all(a < b for a, b in spans))
        _require(not re.search(r"\b(?:breaks?|except|free|excluding)\b", q))
        if "distinct minutes" in q:
            covered = set().union(*(range(a, b) for a, b in spans))
            return Result(str(len(covered)), "Count each occupied minute once.")
        _require(len(spans) == 2)
        overlap = max(0, min(b for a, b in spans)-max(a for a, b in spans))
        return Result(str(overlap), "Intersection of both time windows, in minutes.")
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
    if len(clocks) == 1 and re.search(r"\b(?:coincide|together again)\b", q):
        periods = re.findall(r"\bevery (\d{1,4}) minutes\b", q)
        _require(len(periods) == 2 and "together" in q)
        offset = lcm(*map(int, periods))
        _require(offset > 0)
        return Result(_display(_clock(clocks[0])+offset), f"Next common multiple is {offset} minutes.")
    if len(clocks) == 2 and "break" in q and "how many minutes" in q:
        breaks = re.findall(r"\bbreaks? (?:total |of )?(\d{1,4}) minutes\b", q)
        _require(len(breaks) == 1 and len(re.findall(r"\d+", q)) == 5 and "working" in q)
        a, b = map(_clock, clocks)
        _require(0 <= int(breaks[0]) <= b-a)
        return Result(str(b-a-int(breaks[0])), f"Subtract {breaks[0]} break minutes from {b-a}.")
    if len(clocks) == 2 and "halfway between" in q:
        a, b = map(_clock, clocks)
        if "next day" in q or b < a:
            b += 1440
        _require((b - a) % 2 == 0)
        return Result(_display((a+b)//2), f"Half of {b-a} minutes after {_display(a)}.")
    if len(clocks) == 2 and "at or after" in q and "every" in q:
        step = re.search(r"\bevery (\d{1,4}) minutes\b", q)
        _require(step and int(step[1]) and re.search(r"\b(?:beginning|starting|starts)\b", q))
        a, b = map(_clock, clocks)
        _require(a <= b)
        end = b + (a-b) % int(step[1])
        return Result(_display(end), f"First multiple of {step[1]} minutes from {_display(a)} reaching {_display(b)}.")
    if len(clocks) == 3 and clocks[0] == clocks[1] and "every" in q and "including both" in q:
        clocks = clocks[1:]
    if len(clocks) == 2 and "every" in q and re.search(r"\b(?:including both|inclusive)\b", q):
        step = re.search(rf"\bevery ({_NUM}) minutes?\b", q)
        _require(step and re.search(r"\b(?:how many|count)\b", q))
        start, end = map(_clock, clocks)
        return count_progression(start, end, number(step[1]))
    if len(clocks) == 2 and re.search(r"\b(?:elapsed|how many minutes|duration|minutes between)\b", q):
        a, b = map(_clock, clocks)
        _require(not re.search(r"\b(?:breaks?|pause|exclude|excluding|subtract|fraction|quarter|half|per|third|consecutive|fit)\b", q))
        repeat = re.search(rf"\bevery ({_NUM}) minutes\b", q)
        if repeat:
            _require(a <= b and "until the next" in q and "starting" in q)
            step = number(repeat[1])
            _require(step > 0 and (b - a) % step != 0)
            wait = (a - b) % step
            _require((b + wait - a) % step == 0 and 0 < wait < step)
            return Result(str(wait), f"Every {step} minutes from {_display(a)}, next at {_display(b + wait)}.")
        _require(not re.search(r"\b(?:every|until|gap|each|remaining|free|longest)\b", q))
        # An explicit next day can put the end more than 24 hours away.
        tomorrow = bool(re.search(r"\b(?:next day|following day|tomorrow|day later|next morning)\b", q))
        same = "same day" in q
        _require(not (tomorrow and same) and not (same and b < a))
        _require(not re.search(r"\b(?:yesterday|previous day|day after tomorrow)\b", q))
        delta = b + 1440 - a if tomorrow else (b - a) % 1440
        _require(_display(a + delta) == _display(b))
        _require(delta and "minutes" in q)
        return Result(str(delta), f"{_display(a)} plus {delta} minutes reaches {_display(b)}"
                      + (" the next day." if a + delta >= 1440 else "."))
    if len(clocks) == 1 and "in sequence" in q and "finish by" in q and "latest start" in q:
        steps = list(map(int, re.findall(r"\b(\d{1,4}) minutes?\b", q)))
        _require(len(steps) >= 2 and len(steps)+2 == len(re.findall(r"\d+", q)))
        return Result(_display(_clock(clocks[0])-sum(steps)), f"Sequential duration: {sum(steps)} minutes.")
    if len(clocks) == 1 and "normal speed" in q:
        from fractions import Fraction
        playback = re.search(r"\b(\d{1,3}(?:\.\d{1,3})?) times normal speed\b", q)
        parts = re.findall(r"\b(\d{1,4}) (hours?|minutes?)\b", q)
        _require(playback and parts and not re.search(r"\b(?:break|pause|skip|before)\b", q))
        speed = Fraction(playback[1])
        _require(speed > 0)
        elapsed = sum(int(n)*(60 if unit.startswith("h") else 1) for n,unit in parts)/speed
        _require(elapsed.denominator == 1)
        return Result(_display(_clock(clocks[0])+int(elapsed)), f"At {speed} times speed, duration is {elapsed} minutes.")
    if len(clocks) == 1:
        _require(not re.search(r"\d[.]\d|\b(?:plus|minus|then)\b", q))
        parts = re.findall(rf"\b({_NUM})[- ](hours?|hrs?|minutes?|mins?)\b(?! (?:clock|format))", q)
        _require(not re.search(r"\b(?:breaks?|pause|gap|times|speed|every|interval|repeat)\b", q))
        if parts and re.search(r"\b(?:start\w*|end\w*|arriv\w*|finish\w*|after|before|later|earlier|leaves|ago|begins?|lasts?|departs?|runs?)\b", q):
            _require(len(parts) <= 2 and len(set(unit[0] for _, unit in parts)) == len(parts))
            delta = sum(number(n) * (60 if unit.startswith("h") else 1) for n, unit in parts)
            backward = bool(re.search(r"\b(?:before|earlier|ago)\b", q))
            _require(not (backward and re.search(r"\b(?:after|later)\b", q)))
            known_end = re.search(
                rf"\b(?:ends?|ended|finishes|finish|finished|arrives?|arrived|reached|completed)"
                rf"(?: the \w+)? at {_TIME}", q)
            if backward or known_end:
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
    q = re.sub(r"\bseparately, ", "", q)
    q = re.sub(r"\b(\w+) takes? (\d+) minutes? starting alongside (\w+)",
               r"\1 takes \2 minutes. \1 runs in parallel with \3", q)
    if not re.search(r"\b\w+ (?:needs?|requires?|depends? on|waits? for) (?!to\b)", q):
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
    if durations and needs and re.search(r"\b(?:minimum|earliest|total|how long|how many minutes until|makespan)\b", q):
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
    parsed = transform(text) or rank_table(text) or solve_order(text)
    if parsed:
        return Result(*parsed)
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


def _integer_bounds(q):
    """Invert a monotone integer change, checking both sides of the boundary."""
    if not re.search(r"\b(?:fewest|least|smallest|largest|maximum|minimum)\b", q):
        return
    if re.search(r"[-.]\d|\b(?:except|unless|but|bonus|discount|negative)\b", q):
        return
    nums = list(map(int, re.findall(r"\b\d{1,7}\b", q)))
    if len(nums) != len(re.findall(r"\d+", q)):
        return
    if len(nums) == 2 and "percent" in q and "at least" in q:
        pct, total = nums
        _require(re.search(r"\bat least \d+ percent\b", q) and pct <= 100 and total)
        n = (pct * total + 99) // 100
        _require((n - 1) * 100 < pct * total <= n * 100)
        return Result(str(n), f"Round up {pct}% of {total}.")
    if len(nums) == 1 and "square" in q and "rows" in q and "columns" in q and "one" in q:
        n = isqrt(nums[0])
        _require(n*n <= nums[0] < (n+1)**2 and "number of rows" in q)
        if re.search(r"\b(?:minimum|fewest|least|smallest)\b", q):
            n += int(n*n < nums[0])
            _require((n-1)**2 < nums[0] <= n*n)
        return Result(str(n), f"Side {n} uses {n*n} cells, side {n+1} needs {(n+1)**2}.")
    if len(nums) == 2 and "doubles" in q and "at least" in q:
        start, target = nums
        _require(start and re.search(r"\bstarts? (?:with|at) \d+", q))
        n = 0
        while start * (1 << n) < target:
            n += 1
        return Result(str(n), f"First doubling count with {start} times 2^{n} >= {target}.")
    if len(nums) == 4 and nums[-1] == nums[0] and re.search(r"\bstrictly below \d+", q):
        nums[0] -= 1
        nums.pop()
    if len(nums) != 3:
        return
    start, step, limit = nums
    if re.search(r"\b(?:starts? (?:with|at)|has) \d+", q) and step:
        if re.search(r"\b(?:earns?|adds?|gains?|increases?)\b", q):
            if re.search(r"\b(?:at most|no more than) \d+", q):
                _require("maximum" in q and limit >= start)
                n = (limit - start) // step
                _require(start + n * step <= limit < start + (n+1) * step)
                return Result(str(n), f"Maximum count without exceeding {limit} from {start} by {step}.")
            if re.search(r"\b(?:exceed|more than|at least|reach) \d+", q):
                return threshold(limit, 0, start, step, bool(re.search(r"\b(?:exceed|more than)\b", q)))
        if re.search(r"\b(?:uses?|loses?|spends?)\b", q) and re.search(r"\b(?:fewer|less) than \d+", q):
            return threshold(start, 0, limit, step, True)
    if re.search(r"\b(?:holds|capacity of) \d+", q) and "already" in q and "whole" in q:
        _require(start >= step and limit and re.search(r"\b(?:adds|holds) \d+", q))
        return count_progression(step + limit, start, limit) if start >= step + limit else Result("0", "No full unit fits.")


def _counts(q):
    step = re.search(rf"\bevery ({_NUM})(?:st|nd|rd|th)?\b", q)
    span = re.search(r"\b(\d{1,7}) (?:through|to) (\d{1,7}) inclusive\b", q)
    if span and not step and re.search(r"\bhow many\b", q):
        divisor = re.search(r"\bdivisible by (\d{1,7})\b", q)
        parity = re.search(r"\b(even|odd)\b", q)
        if divisor or parity:
            _require(len(re.findall(r"\d+", q)) == 2 + bool(divisor) and not (divisor and parity))
            lo, hi = map(int, span.groups())
            stride = int(divisor[1]) if divisor else 2
            _require(stride and lo <= hi and not re.search(r"\b(?:and|or|only if|but|also)\b", q))
            residue = int(bool(parity and parity[1] == "odd"))
            start = lo + (residue - lo) % stride
            return count_progression(start, hi, stride)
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
    # These clauses affirm the default, rather than introducing an exception.
    q = re.sub(r"\b(?:unless (?:otherwise stated|stated otherwise)|no (?:clock|time) changes except as stated)\b", "", q)
    q = re.sub(r"\bexcept for (?=bookings\b)", "", q)
    if re.search(r"\d\s*(?:am|pm)\b", q):
        # Only convert paired 12-hour clock readings. Do not guess a missing meridiem.
        stamps = re.findall(rf"({_TIME})\s+(am|pm)\b", q)
        if len(stamps) != 2 or len(re.findall(_TIME, q)) != 2:
            return None
        for stamp, suffix in stamps:
            h, m = map(int, stamp.split(":"))
            if not 1 <= h <= 12 or m >= 60:
                return None
            hour = h % 12 + (12 if suffix == "pm" else 0)
            q = re.sub(rf"\b{stamp}\s+{suffix}\b", f"{hour:02}:{m:02}", q, count=1)
    q = q.replace("excluding the start date", "")
    if re.search(r"\b(?:unless|except|holiday\w*|dst|time zones?|excluding|not|pm|weekends?|months?|years?|seconds|single worker|one worker)\b", q):
        return None
    try:
        if (re.search(_DATE, q) or re.search(rf"\b{_MONTH} \d", q)
                or re.search(rf"\b(?:starts?|begins?|every) (?:on )?(?:a )?{_DAY}\b", q, re.I)):
            return _calendar(q)
        if re.search(_TIME, q):
            # A clock is not a duration. Avoid adding parallel task lengths.
            if re.search(r"\b(?:parallel|overlap|simultaneously|concurrently|independent work)\b", q) and len(re.findall(_TIME,q)) == 1:
                return None
            return _times(q)
        return _counts(q) or _integer_bounds(q) or _dependencies(q) or _sequence(text)
    except (ValueError, IndexError, OverflowError):
        return None
