"""Prompt-only instruction reader. Accept a complete, unambiguous request or abstain."""
import json
import re

_FLAGS = re.I | re.ASCII
_COUNT = {"one": 1, "two": 2, "three": 3, "four": 4, "1": 1, "2": 2, "3": 3, "4": 4}
_KEY = r'[A-Za-z_][A-Za-z_0-9-]{0,47}'
_TOKEN = r'(?:[A-Za-z][A-Za-z-]{0,47}|-?(?:0|[1-9][0-9]{0,15}))'
_WORD = re.compile(r'[A-Za-z][A-Za-z-]{0,47}')
_QUOTED = r'''(?:"[^"\\\n]{1,320}"|'[^'\\\n]{1,320}')'''
_END = re.compile(r'(?:[.]? (?:return|give|output) (?:only |just )(?:the )?(?:answer|result)'
                  r'|[.]? no (?:other text|explanation|commentary))$', _FLAGS)
_SPLIT = re.compile(r'(?:, *|\. +| +(?:and |then ))(?:and )?(?:then )?', _FLAGS)


def _request(text):
    """Preserve the user's work item, action and deadline in a single polite question."""
    hit = re.fullmatch(
        r'(?:(?:in (?:just )?(?:one|a single) (?:polite )?sentence,? )?politely ask'
        r'|(?:write|draft|give me) (?:a|one|a single) polite (?:sentence|request|message) asking'
        r'|(?:write|draft) (?:a|one) sentence politely asking)'
        r'(?: (?:my |a |the |your )?(?:colleague|co-worker|coworker|teammate|team|manager))? '
        r'(?:for|to (send|share|provide|forward|resend|review|confirm)(?: (me|us))?) '
        r'((?:the|a|an|your) (?:(?:updated|revised|new|latest|final|current|draft|meeting|project) ){0,2}'
        r'(?:schedule|timetable|agenda|report|proposal|plan|budget|notes|minutes|timeline|slides|'
        r'presentation|availability|feedback|summary|document|invitation|link|file|estimate))'
        r'( (?:by|before|on) (?:next )?(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|'
        r'tomorrow|noon|this afternoon|the end of the day))?'
        r'(?: in (?:one|a single) sentence)?[.?]?', text, _FLAGS)
    if not hit:
        return
    action = (hit[1] or "share").lower()
    if hit[2] and action not in ("send", "resend", "forward"):
        return
    recipient = f" {hit[2].lower()}" if hit[2] else ""
    return f"Could you please {action}{recipient} {hit[3]}{hit[4] or ''}?"


# Authored practical guidance for a small set of supported topics. No topics
# are inferred from format constraints alone.
_TIPS = {
    "prepare for a meeting": (
        "Write down the decision the group needs to make.",
        "Share a short agenda with the attendees.",
        "Send any background material ahead of time.",
        "Check the meeting link or room booking.",
    ),
    "organize a desk": (
        "Clear the surface and put away anything you no longer use.",
        "Keep everyday supplies within reach.",
        "Group loose papers by the next action they need.",
        "Label one tray for incoming documents.",
    ),
    "proofread a document": (
        "Read the text aloud to catch missing words.",
        "Check names, numbers and dates against the source.",
        "Review headings and captions separately.",
        "Read the final version after making corrections.",
    ),
    "write clearer instructions": (
        "Start by explaining the intended outcome.",
        "Put the steps in the order the reader should follow.",
        "Use a concrete example for the hardest step.",
        "Explain how the reader can check the result.",
    ),
}


def _tips(text):
    hit = re.fullmatch(
        r'(?:give(?: me)?|list|write|suggest|provide) (?:exactly )?([1-4]|one|two|three|four) (?:practical )?'
        r'(bullet points?|tips|ways|steps) (?:on how to|to|for) ([a-z ]{3,48}?)'
        r'(?: (?:as|in|using) (?:a )?(bullet points|bulleted list|numbered list))?\.?', text, _FLAGS)
    if not hit:
        return
    count, kind, topic, style = (v.lower() if v else "" for v in hit.groups())
    topic = {"preparing for a meeting": "prepare for a meeting", "organizing a desk": "organize a desk",
             "proofreading a document": "proofread a document",
             "writing clearer instructions": "write clearer instructions"}.get(topic, topic)
    lines = _TIPS.get(topic)
    if not lines or (kind.startswith("bullet") and style == "numbered list"):
        return
    return _lines(lines[:_COUNT[count]], numbered=style == "numbered list")


def _lines(values, numbered=False):
    return "\n".join((f"{i}. " if numbered else "- ") + str(v) for i, v in enumerate(values, 1))


def _unique(fields):
    if len(dict(fields)) != len(fields):
        raise ValueError("Duplicate key")
    return dict(fields)


def _source(value):
    """Keep data literal. No evaluation, interpolation or type guessing for JSON."""
    if value.startswith(("{", "[")):
        if value.count("{") + value.count("[") != 1:
            return
        data = json.loads(value, object_pairs_hook=_unique)
        if not isinstance(data, (dict, list)) or not 1 <= len(data) <= 32:
            return
        if isinstance(data, dict):
            if any(not re.fullmatch(_KEY, k) or k == "tool" for k in data):
                return
            values = data.values()
        else:
            values = data
        for item in values:
            if type(item) is str and item.isprintable() and 0 < len(item) <= 96:
                continue
            if (type(item) is int and abs(item) < 10**16) or item is None or type(item) is bool:
                continue
            return
        return data
    if re.fullmatch(_QUOTED, value):
        return value[1:-1]
    if re.fullmatch(rf'{_TOKEN}(?: *, *{_TOKEN}){{1,31}}', value):
        parts = re.split(r' *, *', value)
        if all(_WORD.fullmatch(w) for w in parts):
            return parts
        if all(w != "-0" and re.fullmatch(r'-?\d+', w) for w in parts):
            return list(map(int, parts))


def _project(command, data):
    hit = re.fullmatch(
        r'(?:return|extract|output|give me|show) (?:only |just )?(?:the )?'
        r'(?:(value of|value for|fields?|keys?) )?'
        r'([A-Za-z_0-9" ,\-]{1,200}?)(?: in (?:that|this) order)?( as (?:compact )?json)?',
        command, _FLAGS)
    if not hit:
        return
    keys = []
    for name in re.split(r', *(?:and )?| +and +', hit[2], flags=_FLAGS):
        if not re.fullmatch(rf'{_KEY}|"{_KEY}"', name):
            return
        key = name.strip('"')
        if key not in data or key in keys:
            return
        keys.append(key)
    kind = (hit[1] or "").lower()
    if kind.startswith("value") or (not kind and len(keys) == 1):
        if len(keys) != 1:
            return
        value = data[keys[0]]
        if not hit[3] and type(value) is str:
            return value if value.strip() else None
    elif hit[3] and kind.startswith("field"):
        value = {k: data[k] for k in keys}
    else:
        return
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


_SEPARATORS = {"commas": ",", "a comma": ",", "commas and spaces": ", ",
               "a comma and a space": ", ", "spaces": " ", "a space": " ",
               "hyphens": "-", "a hyphen": "-", "semicolons": ";", "newlines": "\n"}
_JOIN = re.compile(r'\b(?:join|separate)(?: them| the (?:words|items|results))? (?:with|by|using) '
                   r'''("[^\w"\\\n]{1,5}"|'[^\w'\\\n]{1,5}'|''' +
                   "|".join(_SEPARATORS) + r')$', _FLAGS)
_FORMAT = re.compile(r'(?:return|give me|show|output|write|format) (?:only )?'
                     r'(?:(?:them|the (?:words|items|result|results)) )?(?:as )?'
                     r'(?:a |an )?(bulleted list|numbered list|json array|bullet points|'
                     r'one (?:word|item) per line|comma-separated list)', _FLAGS)
_CASE = {"uppercase": str.upper, "lowercase": str.lower}
_DATA_FIRST = re.compile(
    r'''(?:using|given|from|for|take) (?:the )?(?:following )?(?:(?:words|list|items|numbers|text|json object|record) )?'''
    r'''(\[[^\n]+\]|\{[^\n]+\}|''' + _QUOTED + r''')(?:, *|\. +|\n)(.+)''', _FLAGS)
_PLAIN_FIRST = re.compile(r'(?:words|items|list|numbers|input|text|data|record) *: *([^\n]+)\n(.+)', _FLAGS)


def _change(step, data):
    if isinstance(data, str):
        if step in ("trim whitespace", "strip leading and trailing spaces", "trim the text"):
            return data.strip()
        if step in ("reverse the characters", "reverse the text"):
            return data[::-1]
        if step in ("split into words", "split on whitespace"):
            return data.split()
        replace = re.fullmatch(r'replace (?:all )?spaces with (underscores|hyphens)', step)
        if replace:
            return data.replace(" ", "_" if replace[1] == "underscores" else "-")
        word = re.fullmatch(r'(?:extract|return|give me|take) (?:only )?(?:the )?(first|last) word', step)
        if word and data.split() and all(_WORD.fullmatch(w) for w in data.split()):
            return data.split()[0 if word[1] == "first" else -1]
    strings = isinstance(data, list) and all(type(x) is str for x in data)
    case = re.fullmatch(r'(?:change|convert|turn|make|put)(?: it| them| the (?:words|text))? '
                        r'(?:(?:to|into|in) )?(uppercase|lowercase)', step)
    if case:
        op = _CASE[case[1]]
        if isinstance(data, str):
            return op(data)
        if strings:
            return [op(x) for x in data]
        return
    if not isinstance(data, list):
        return
    numbers = all(type(x) is int for x in data)
    if not (strings or numbers):
        return
    if step in ("reverse the list", "reverse the order", "reverse them"):
        return data[::-1]
    if step in ("remove duplicates", "drop duplicates", "keep the first occurrence of each item"):
        if strings and len(set(x.casefold() for x in data)) < len(set(data)):
            return
        return list(dict.fromkeys(data))
    order = re.fullmatch(r'sort(?: (?:the|these) (?:list|words|numbers)| them)? '
                         r'(alphabetically|in (?:reverse )?alphabetical order|in (?:ascending|descending) order|'
                         r'from (?:smallest to largest|largest to smallest|a to z|z to a))', step)
    if order:
        numeric = any(w in step for w in ("largest", "ascending", "descending"))
        if numeric != numbers or ("words" in step and numbers) or ("numbers" in step and not numbers):
            return
        backwards = any(w in step for w in ("descending", "largest to", "z to a", "reverse"))
        if strings and any(not _WORD.fullmatch(w) for w in data):
            return
        return sorted(data, key=str.lower if strings else None, reverse=backwards)
    keep = re.fullmatch(r'keep (?:only )?words (?:that )?(start|end)(?:ing)? with ([a-z])', step)
    if strings and keep and all(_WORD.fullmatch(w) for w in data):
        return [w for w in data if w.lower()[0 if keep[1] == "start" else -1] == keep[2]]
    where = re.fullmatch(r'keep (?:only )?(?:the )?(?:numbers|values) '
                         r'(greater than|less than|at least|at most) (-?[0-9]{1,16})', step)
    if numbers and where:
        limit = int(where[2])
        return [x for x in data if {"greater than": x > limit, "less than": x < limit,
                                   "at least": x >= limit, "at most": x <= limit}[where[1]]]


def _transform(command, data):
    """Compose at most five literal operations, then apply one output contract."""
    if isinstance(data, dict):
        return _project(command, data)
    if not isinstance(data, (list, str)):
        return
    sep = None
    out = ""
    join = _JOIN.search(command)
    if join:
        token = join[1]
        sep = token[1:-1] if token.startswith(('"', "'")) else _SEPARATORS[token.lower()]
        command = command[:join.start()] + "join"
    steps = _SPLIT.split(command.lower())
    if sep is not None:
        if steps.pop() != "join":
            return
    elif format_match := _FORMAT.fullmatch(steps[-1]):
        out = format_match[1]
        steps.pop()
    if len(steps) > 5 or {"uppercase", "lowercase"} <= {step.split(" ")[-1] for step in steps}:
        return
    for step in steps:
        data = _change(step, data)
        if data is None:
            return
    if isinstance(data, str):
        return data if steps and not out and sep is None and data.strip() and data.isprintable() else None
    if out == "json array":
        return json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    if not data or any(type(x) not in (int, str) or not str(x).strip() for x in data):
        return
    if sep is not None:
        return sep.join(map(str, data))
    if out in ("bulleted list", "bullet points", "numbered list"):
        return _lines(data, numbered=out == "numbered list")
    if out == "comma-separated list":
        return ", ".join(map(str, data))
    if out.startswith("one "):
        if out.startswith("one word") and not all(type(v) is str and _WORD.fullmatch(v) for v in data):
            return
        return "\n".join(map(str, data))


def predict(text):
    """Return a grounded answer, or defer if any instruction remains unparsed."""
    if (not isinstance(text, str) or not 1 <= len(text) <= 2048 or
            any(not c.isprintable() and c != "\n" for c in text)):
        return
    text = re.sub(r'^please ', '', text.strip(), flags=_FLAGS)
    answer = _request(text) or _tips(text)
    if answer:
        return answer
    match = _DATA_FIRST.fullmatch(text) or _PLAIN_FIRST.fullmatch(text)
    if match:
        source, command = match.groups()
    else:
        command, delimiter, source = text.rpartition(":")
        if not delimiter:
            item = re.fullmatch(rf'(.{{1,200}}?) (?:of|in|from) ({_QUOTED})[.?]?', text)
            if not item:
                return
            command, source = item.groups()
        source = source.strip()
        if source.endswith(".") and not source.startswith(('"', "'")):
            source = source[:-1]
    command = _END.sub("", command.strip().removesuffix(".")).strip()
    if not 1 <= len(command) <= 480:
        return
    try:
        return _transform(command, _source(source))
    except (ValueError, RecursionError):
        return
