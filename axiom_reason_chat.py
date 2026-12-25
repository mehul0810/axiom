"""One-question local Reason assistance. Only a checked final value may enter chat."""
from contextlib import contextmanager
import re

from axiom_models import check_snapshot, resolve_model_path
from axiom_resources import Planner, model_session
from axiom.runtime.backend import encode_chat, make_mlx_backend, make_repetition_processors
from tuning import adapters, recovery, roles

MAX_PLAN = 24
_UNSUPPORTED = re.compile(
    r"\b(?:no|not|never|neither|nor|cancelled|canceled|maybe|possibly|instead|except|unless|"
    r"either|or|if|ignore|skip|without|remaining|extra|including|"
    r"at least|at most|only one|one of|each day|every|twice|half|between|simultaneous start times|"
    r"breaks?|pauses?|overlaps?|sequential(?:ly)?|hours?|hrs?|days?|seconds?|secs?|am|pm|"
    r"zones?|utc|gmt|dst|yesterday|tomorrow|previous|above|following day|"
    r"explain|show|write|code|script|command|file|translate|email|delete|save|run tool|"
    r"percent|per|average|median|difference|ties|tied|omit|exclude|reverse|filter|top|bottom)\b", re.I)
_MIN = r"(?:minutes?|mins?)"
_DURATION = re.compile(rf"\b([1-9][0-9]?)[ -]*{_MIN}\b", re.I)
_CLOCK = re.compile(r"\b([01][0-9]|2[0-3]):([0-5][0-9])\b")
_LATER = r"(?:plus|add|delayed|delay|postponed|later|late|after|extended)"
_EARLIER = r"(?:minus|subtract|earlier|early|before|ago|advanced|sooner)"


def _clock_value(text, clock, numbers):
    shifts = numbers[2:]
    if not 1 <= len(shifts) <= 2 or clock.groups() != tuple(numbers[:2]):
        return ""
    if re.search(r"\b(?:forward|back|elapsed|duration|how many|how long|deadline|by when|until)\b", text, re.I):
        return ""
    if re.search(r"\b(?:original(?:ly)?|scheduled time|on time|should have|was due to|"
                 r"arrived|departed|actual|would have|was supposed|should it have)\b", text, re.I):
        return ""
    rest = text[clock.end():]
    if _DURATION.findall(rest) != shifts:
        return ""
    cues = re.findall(rf"\b(?:{_LATER}|{_EARLIER})\b", rest, re.I)
    if len(cues) != len(shifts):
        return ""
    minute = int(clock[1]) * 60 + int(clock[2])
    for cue, amount in zip(cues, shifts):
        minute += int(amount) * (1 if re.fullmatch(_LATER, cue, re.I) else -1)
    hour, minute = divmod(minute % 1440, 60)
    return f"{hour:02d}:{minute:02d}"


def _parallel_value(text, numbers):
    if len(numbers) not in (4, 5) or any(not re.fullmatch("[1-9][0-9]?", n) for n in numbers):
        return ""
    if re.search(r"\b(?:first|earliest|fastest|shortest|combined|sum|worker|person|labor|"
                 r"longer|shorter|varies|unknown|unspecified|missing|separately|individually|"
                 r"aggregate|each|before both|before all)\b", text, re.I):
        return ""
    request = re.split(r"[.!;]", text.rstrip(" .!?"))[-1]
    if re.search(
            r"\b(?:how long|how many|what)\b.*\b(?:setup|cleanup|prep|wrap|single|alone)\b", request, re.I):
        return ""
    if not re.search(r"\b(?:elapsed|total|overall|how long|how many minutes)\b", text, re.I):
        return ""
    if len(numbers) == 4 and re.search(r"\bthree\b", text, re.I):
        return ""
    positions = list(re.finditer(r"[0-9]+", text))
    setup = text[:positions[1].start()]
    final = text[positions[-2].end():]
    if not re.search(r"\b(?:setup|set up|prep|preparation|prepar\w+|setting up|warmup|boot|brief|load|initial\w*|starting up)\b",
                     setup, re.I):
        return ""
    if not re.search(r"\b(?:parallel|concurrently|simultaneous(?:ly)?|together|same (?:start|time)|all (?:[a-z]+ )?at once)\b",
                     text[positions[0].end():positions[-1].start()], re.I):
        return ""
    if not re.search(r"\b(?:then|after|once|finally|followed by|cleanup|wrap|follows)\b", final, re.I):
        return ""
    for i, match in enumerate(positions):
        if _DURATION.match(text, match.start()):
            continue
        # Permit a shared unit only inside a list such as "6, 8 and 11 minutes".
        if i == 0 or i >= len(numbers) - 2 or not re.fullmatch(
                r"\s*(?:,|,?\s*and)\s*", text[match.end():positions[i + 1].start()], re.I):
            return ""
    times = list(map(int, numbers))
    return str(times[0] + max(times[1:-1]) + times[-1])


# Only promote explicit label/value pairs and complete binary clues. The
# surrounding words may describe the list and its format, not additional rules.
_SCORE = re.compile(r"\b[A-Z](?:\s*[:=]\s*|\s+(?:(?:scored|got|earned|has|with|at)\s+)?)[1-9][0-9]?\b")
_FRAME = set("""
a the these those this here are is was were came in as our my for from by on of at with and to
please can you help me we need give list sort order rank put appear arrange reconstruct return reply output
answer only just all full whole final complete correct exact unique sequence ranking lineup
them print chapter relay run what what's which how should did do they be ordered line up goes go when who speaks
letters labels codes ids teams players entries items tasks steps scores points votes totals score
amount bids leaderboard penalty error quiz squads samples sample team judges gave golf rally choirs
dance finals contest results marks places positions acts running slides stops route arrivals parcels
arrive pieces display workshop sessions printer finished tasting queue tracks playlist events
joined together unbroken concatenated concatenate uppercase string single continuous uninterrupted
""".split())


_OTHER_OUTPUT = re.compile(
    r"\b(?:only|just) (?:the )?(?:highest|lowest|scores?|points?|votes?|totals?)\b"
    r"|\b(?:give|list|return|output|reply|answer|print|what are) (?:me )?(?:with )?"
    r"(?:(?:all|the|these|those) ){0,2}(?:scores?|points?|votes?|totals?)\b"
    r"|\b(?:and|with) (?:the )?(?:scores|points|votes|totals)\b"
    r"|(?:^|[.!?;])\s*(?:is|was|are|were|did|does|do|should)\b"
    r"|\b(?:who|which) (?:goes|is|was|comes|has|got|scored)\b", re.I)


def _label_value(text):
    # Explicit cardinality must agree with the complete label set.
    count = len(set(re.findall(r"\b[A-Z]\b", text)))
    if 4 <= count <= 6:
        word = ("four", "five", "six")[count - 4]
        text = re.sub(rf"\ball {word}\b", "all", text, flags=re.I)
    if _OTHER_OUTPUT.search(text):
        return ""
    text = re.sub(r"\b(?:came|played|ran|belongs|must happen) (before|after)\b", r"\1", text)
    if re.search(r"[0-9]", text):
        text = re.sub(r"\b(highest|lowest) (?:score|points?) to (lowest|highest)\b",
                      r"\1 to \2", text, flags=re.I)
        text = re.sub(r"\bmost (?:points )?to (?:fewest|least)\b", "highest to lowest", text, flags=re.I)
        text = re.sub(r"\bfewest (?:points )?to most\b", "lowest to highest", text, flags=re.I)
        # A rank qualifier must describe the measured value.
        for match in recovery._RANK.finditer(text):
            words = match.group().lower().split()
            if len(words) == 3 and words[-1] == "first" and words[1] not in {"score", "points", "value", "votes"}:
                return ""
        remainder = recovery._RANK.sub(" ", _SCORE.sub(" ", text))
    else:
        text = re.sub(r"\bfrom (?:first to last|front to back)\b", " ", text, flags=re.I)
        remainder = recovery._PAIR.sub(" ", text)
        # Allow a concrete plural object in a list request (e.g. "Arrange the books").
        remainder = re.sub(r"\b(?:arrange|order|sort|list|schedule) (?:the|these) [a-z]{3,20}s\b",
                           " ", remainder, flags=re.I)
    if re.search(r"[^a-zA-Z\s.,?!:;']|\b[A-Z]\b", remainder):
        return ""
    if not set(re.findall(r"[a-z']+", remainder.lower())) <= _FRAME:
        return ""
    return recovery.recover(text)


def candidate(question):
    """Conservative eligibility check. Empty means defer to the normal chat model."""
    if not 1 <= len(question) <= 768 or not question.isascii() or not question.isprintable():
        return ""
    text = recovery._FORMAT.sub(" ", question)
    if (_UNSUPPORTED.search(text) or text.count("?") > 1
            or re.search(r"[<>{}\[\]@#$%/\\|*+]|-\s*[0-9]|[0-9]\.[0-9]|n't\b", text)):
        return ""
    numbers = re.findall(r"[0-9]+", text)
    clocks = list(_CLOCK.finditer(text))
    if clocks:
        return _clock_value(text, clocks[0], numbers) if len(clocks) == 1 else ""
    if _DURATION.search(text):
        return _parallel_value(text, numbers)
    if re.search(r"\b(?:the|just|only) (?:very )?(?:first|last|best|worst|highest|lowest) (?:letter|label|item|entry|player|team|bid|score(?! first\b))\b"
                 r"|\b(?:second|third|fourth|fifth|sixth|runner[- ]up|who wins|one label|one letter)\b", text, re.I):
        return ""
    if re.search(r"\b(?:who|which|what) (?:\w+ )?(?:first|last|second|third|next|winner|highest|lowest)\b"
                 r"|\b(?:alphabetic\w*|by (?:letter|label|name|id)s?|position|index|only the first|winner)\b",
                 text, re.I):
        return ""
    return _label_value(text)


def route(question, limit):
    """Label orders are complete locally. Numeric answers still need a plan."""
    value = candidate(question)
    if not value or len(value) > limit:
        return "", "fallback"
    return value, "rule" if value.isalpha() else "specialist"


def predict(question, expected, model, tokenizer, generate, planner, limit):
    """The model sees only the current question. Agreement is a rule, not a probability."""
    cap = min(MAX_PLAN, limit)
    plan = planner(cap)
    plan.check()
    ids = encode_chat(tokenizer, [{"role": "system", "content": roles.SYSTEM},
                                  {"role": "user", "content": question}], enable_thinking=False)
    if len(ids) + cap > 2048:
        return ""
    stream = generate(model, tokenizer, prompt=ids, max_tokens=cap,
                      prefill_step_size=min(128, plan.prefill_step_size),
                      logits_processors=make_repetition_processors(1.08))
    line = ""
    finish = None
    try:
        for event in stream:
            line += event.text
            if len(line) > 128:
                return ""
            finish = event.finish_reason
    finally:
        stream.close()
    if finish != "stop" or not expected or roles.solve(question, line) != expected:
        return ""
    return expected


@contextmanager
def specialist(run, *, device="gpu", power="balanced"):
    """Use an isolated model and release it before ordinary chat can load."""
    key, path, spec = resolve_model_path(adapters.BASES["reasoning"], capability="chat")
    if not spec.get("pinned_eval") or not spec.get("revision"):
        raise ValueError("Reason needs the pinned Qwen3.5 4B base.")
    weights, digest = adapters.verified_adapter(run, "reasoning", key, spec["revision"], profile=roles.PROFILE)
    planner = Planner(power)
    with model_session("reason", planner=planner):
        check_snapshot(path, spec)
        load, release, generate = make_mlx_backend(path, device=device)
        try:
            model, tokenizer = load()
            adapters.attach(model, "reasoning", weights)

            def ask(question, expected, limit=MAX_PLAN):
                return predict(question, expected, model, tokenizer, generate, planner, limit)

            yield ask, digest
        finally:
            model = tokenizer = None
            release()
