"""Learn whole-clause operations by agreement on checking examples. No eval or exec."""
from collections import defaultdict
import json
import re

_OPERATIONS = {
    "list": {
        "reverse": lambda a: a[::-1],
        "firsts": lambda a: list(dict.fromkeys(a)),
        "ascending": sorted,
        "descending": lambda a: sorted(a, reverse=True),
        "unique": lambda a: [v for v in a if a.count(v)==1],
        "first": lambda a: a[0], "last": lambda a: a[-1],
        "second": lambda a: a[1], "length": len,
    },
    "number": {
        "total": sum, "min": min, "max": max, "range": lambda a:max(a)-min(a),
        "even": lambda a:[v for v in a if v%2==0], "odd": lambda a:[v for v in a if v%2],
        "positive": lambda a:[v for v in a if v>0], "negative": lambda a:[v for v in a if v<0],
        "nonnegative": lambda a:[v for v in a if v>=0], "nonzero": lambda a:[v for v in a if v],
        "double": lambda a:[2*v for v in a],
    },
    "word": {
        "lower": lambda a:[s.lower() for s in a], "upper": lambda a:[s.upper() for s in a],
        "initials": lambda a:[s[0] for s in a], "finals": lambda a:[s[-1] for s in a],
        "short": lambda a:sorted(a,key=len),
        "long": lambda a:sorted(a,key=len,reverse=True),
    },
}
_OUTPUT = {"as a json array":"json", "as json":"json", "one per line":"\n", "one item per line":"\n",
           "separated by commas":",", "joined by commas":",", "joined with commas":",",
           "comma-separated":",", "separated by commas and spaces":", ", "separated by spaces":" ",
           "joined by spaces":" ", "joined with a hyphen":"-", "with no separator":""}
_ONLY = r"(?:return|output|write|give|show|print|list|provide|reply with|answer with)"
_VALUE = r"(?:-?[0-9]{1,12}|[A-Za-z]{1,40})"
_SERIES = re.compile(r"\[[^\[\]\n]{1,480}\]|"+_VALUE+r"(?: *, *"+_VALUE+r"){1,31}")
_LITERAL = re.compile(r"""(?:joined|separated|delimited) (?:with|by|using) (["'])([^a-zA-Z0-9"'\n]{0,4})\1$""")


def split(text):
    if (not isinstance(text,str) or not 5 <= len(text) <= 900
            or not text.replace("\n"," ").isprintable()):
        return
    text = text.strip().removesuffix(".")
    # Prefer a complete trailing payload over incidental commas in the instruction.
    suffix = text.rpartition(":")[2].lstrip()
    source = (_SERIES.fullmatch(text,len(text)-len(suffix)) if ":" in text else None) or _SERIES.search(text)
    if not source:
        return
    left, right = text[:source.start()], text[source.end():]
    marker = r"(?:(?:given|from|using|for|take|here (?:is|are)) )?(?:the |this |these )?(?:following )?(?:(?:list of )?(?:input|numbers|values|words|items|list|array|data))?"
    if re.fullmatch(marker+r"[: ]*",left,re.I):
        command = right.lstrip(",. \n:")
    elif not right.strip():
        command = re.sub(r"(?i)(?: (?:in|from|of|for)(?: this| the)?(?: list| values| numbers| words)?)?[: ]+$","",left)
    else:
        return
    if not command:
        return
    raw = source[0]
    if raw.startswith("["):
        try:
            values = json.loads(raw)
        except (ValueError, RecursionError):
            return
    else:
        fields = re.split(r" *, *",raw)
        if any(re.fullmatch(r"-?0[0-9]+",s) for s in fields):
            return
        values = [int(s) if s.lstrip("-").isdigit() else s for s in fields]
    if not 1 <= len(values) <= 32:
        return
    if all(type(v) is int and abs(v)<10**12 for v in values):
        kind = "number"
    elif all(isinstance(v,str) and re.fullmatch("[a-zA-Z]{1,40}",v) for v in values):
        kind = "word"
    else:
        return
    command = command.strip().lower()
    command = re.sub(r"(?:\. |, )(?:no explanation|return only the result|output only the answer|answer only)$","",command)
    style = None
    match = _LITERAL.search(command)
    if match:
        style,command = match[2],command[:match.start()].rstrip(" ,")
    else:
        for phrase,separator in _OUTPUT.items():
            if command.endswith(" "+phrase):
                style = separator
                command = command[:-len(phrase)].rstrip(" ,")
                break
    command = " ".join(command.split())
    command = re.sub(r"(?:\. |,? (?:and )?then | and )"+_ONLY+r" (?:only )?(?:the )?(?:result|them|remaining values|results)$","",command)
    # Require explicit sequencing for compound filters. A bare 'and' can mean union.
    parts = re.split(r",? (?:and )?then |\. (?:next, )?",command)
    steps = [re.sub(r"^(?:please )?(?:"+_ONLY+r" )?(?:(?:just|only) )?(?:the )?","",p) for p in parts]
    if 1 <= len(steps) <= 4 and all(steps):
        return kind, values, steps, style


def render(value, style):
    if not isinstance(value,list):
        return str(value) if style is None else None
    if style == "json":
        return json.dumps(value,separators=(",",":"))
    if style is not None:
        return style.join(map(str,value)) or None


def fit(rows):
    evidence = {}
    counts = defaultdict(int)
    for _,q,a in rows:
        kind, values, steps, style = split(q)
        phrase, = steps
        key = kind+" "+phrase
        ops = _OPERATIONS["list"] | _OPERATIONS[kind]
        choices = {name for name,fn in ops.items() if render(fn(values),style)==a}
        evidence[key] = choices & evidence.get(key,choices)
        counts[key] += 1
        if not evidence[key]:
            raise ValueError("No operation explains these labels")
    return {k:next(iter(v)) for k,v in evidence.items() if len(v)==1 and counts[k]>=3}


def predict(state,text):
    parsed = split(text)
    if not parsed:
        return
    kind, value, steps, style = parsed
    for part in steps:
        op = state.get(kind+" "+part)
        if not op or not value or not isinstance(value,list):
            return
        if (kind=="word" and op in ("ascending","descending")
                and not all(w.islower() for w in value) and not all(w.isupper() for w in value)):
            return
        try:
            value = (_OPERATIONS["list"] | _OPERATIONS[kind])[op](value)
        except IndexError:
            return
    return render(value,style)
