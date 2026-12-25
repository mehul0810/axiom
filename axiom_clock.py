"""Small, whole-question grammar for unambiguous clock arithmetic."""
import re

CLOCK = re.compile(r"\b([01][0-9]|2[0-3]):([0-5][0-9])\b")
MINUTES = r"(?:minutes?|mins?)"
_DURATION = rf"([1-9][0-9]?)[ -]+{MINUTES}"
_FORMAT = re.compile(
    r"(?:^|(?<=[.?!]))\s*(?:(?:reply|answer|return|give|output)(?: only)?(?: with| in)?)?\s*"
    r"(?:(?:24[- ]hour )?hh:mm(?:,? (?:in )?24[- ]hour(?: time| format)?)?)(?: only)?[.!]?$", re.I)


def shifted(clock, shifts):
    minutes = int(clock[1]) * 60 + int(clock[2]) + sum(shifts)
    hour, minute = divmod(minutes % 1440, 60)
    return f"{hour:02d}:{minute:02d}"


def operands(question):
    """A trailing display instruction is not a duration or part of the time."""
    return _FORMAT.sub("", question.strip()) if CLOCK.search(question) else question


def direct(question):
    """Bind every duration locally. Decline extra clauses, unknown offsets and inverse requests."""
    if question.count("?") > 1:
        return ""
    text = operands(question).lower().rstrip(" .?!")
    clock = CLOCK.search(text)
    if not clock:
        return ""
    prefix, suffix = text[:clock.start()], text[clock.end():]
    if not suffix:
        for verb, link, sign in (("add", "to", 1), ("subtract", "from", -1), ("take", "off", -1)):
            match = re.fullmatch(rf"{verb} {_DURATION} {link} ", prefix)
            if match:
                return shifted(clock, [sign * int(match[1])])
    if prefix == "from ":
        match = re.fullmatch(
            rf" go (back|forward) {_DURATION}(?:,? then (?:go )?(back|forward) {_DURATION})?"
            r"(?:\. what time is that)?", suffix)
        if match:
            return shifted(clock, [int(n) if direction == "forward" else -int(n)
                                   for direction, n in ((match[1], match[2]), (match[3], match[4])) if n])
    if re.fullmatch(r"(?:what time (?:is|was|will it be) |what is )?", prefix):
        match = re.fullmatch(rf" (plus|minus) {_DURATION}", suffix)
        if match:
            return shifted(clock, [int(match[2]) * (1 if match[1] == "plus" else -1)])
    match = re.fullmatch(rf"(?:what time (?:is|was|will it be) |what is )?{_DURATION} (before|after) ", prefix)
    if match and not suffix:
        return shifted(clock, [int(match[1]) * (1 if match[2] == "after" else -1)])
    match = re.fullmatch(rf"(?:i need |set )?(?:an alarm|a reminder) {_DURATION} before (?:my |the )?", prefix)
    if match and re.fullmatch(r"(?: (?:pickup|train|flight|meeting|appointment))?(?:\. what time should i set it for)?", suffix):
        return shifted(clock, [-int(match[1])])
    match = re.fullmatch(rf"(?:i start |start )?a {_DURATION} timer at ", prefix)
    if match and re.fullmatch(r"\. (?:when|what time) (?:will|does) it (?:ring|end|finish|go off)", suffix):
        return shifted(clock, [int(match[1])])
    match = re.fullmatch(rf"(?:the )?(?:doors|gates) open {_DURATION} before (?:the )?", prefix)
    if match and re.fullmatch(r" (?:screening|show|event|concert)\. (?:when|what time) do they open", suffix):
        return shifted(clock, [-int(match[1])])
    if re.fullmatch(r"(?:move (?:the )?|start at |at |it is |it's |the time is |the meeting is at )?", prefix):
        match = re.fullmatch(
            rf"(?: (?:start|meeting|appointment))?[.,]? (?:what time (?:is|was|will it be) )?"
            rf"{_DURATION} (earlier|later|ago)(?:,? (?:and )?then {_DURATION} (earlier|later))?"
            r"(?:\. what is the new (?:start )?time)?", suffix)
        if match:
            return shifted(clock, [int(n) if direction == "later" else -int(n)
                                   for n, direction in ((match[1], match[2]), (match[3], match[4])) if n])
    if re.fullmatch(r"(?:a|the|my) [a-z]+ (?:starts|begins|leaves|departs) at ", prefix):
        match = re.fullmatch(
            rf" and (?:takes|lasts) {_DURATION}\. (?:when|what time) (?:does|will) it (?:dock|arrive|finish|end)", suffix)
        if match:
            return shifted(clock, [int(match[1])])
        match = re.fullmatch(
            rf"\. we [a-z]+ for {_DURATION} then ([a-z]+) for {_DURATION}\. when does the \2 end", suffix)
        if match:
            return shifted(clock, [int(match[1]), int(match[3])])
    if not re.fullmatch(r"(?:it is |it's |the time is |at |start at |start with )?", prefix):
        return ""
    match = re.fullmatch(
        rf"(?: now)?[.,] (?:what time (?:will it be|is it) )?(?:in|after) {_DURATION}"
        rf"(?:(?:,? (?:and )?then (?:another )?| and another ){_DURATION})?", suffix)
    if match:
        return shifted(clock, [int(n) for n in match.groups() if n])
    return ""
