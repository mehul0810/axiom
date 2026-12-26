"""A small listwise linear reader for literal, single-detail questions.

The model learns a score for each span relative to abstaining (score zero).
Features describe the question/span relationship, never an answer vocabulary.
"""

from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache


_MAX_LENGTH = 1536
_REQUEST = re.compile(
    r"(?i)^(?:please\s+)?(?:who(?:m|se)?|what|which|when|where|how\s+"
    r"(?:much|many|long|far|wide|tall|high|old)|give|tell|find|identify|"
    r"return|provide|extract|name|list|copy|report|show|state|in which|"
    r"on (?:what|which)|at (?:what|which))\b"
)
_UNSUPPORTED = re.compile(
    r"(?i)\b(?:summari[sz]e|summary|explain|rewrite|translate|reverse|reversing|"
    r"uppercase|lowercase|upper case|lower case|convert|calculate|compute|multiply|"
    r"subtract|divide|add up|difference between|combined|compare|count the|sort|"
    r"alphabetical|json|csv|markdown|html|python|javascript|function|algorithm|"
    r"write (?:me |a |an |the )?(?:story|code|script|program|poem|email)|"
    r"ignore (?:the |all |previous )*(?:requests?|instructions?|directions?))\b"
)
_DIRECTIVE = re.compile(
    r"(?i)^(?:please )?(?:(?:answer|reply|respond|copy|give|return|use|write|"
    r"provide|output|say)\b.{0,35}\b(?:only|just|exact|unknown|answer|"
    r"words?|verbatim|nothing else|no explanation)\b|if\b|read\b|"
    r"(?:use|using|based on|according to|from) (?:the |this )?(?:text|passage|"
    r"note|report|story|excerpt|context|following)\b)"
)
_LABEL = re.compile(
    r"(?i)\b(?:question|passage|excerpt|context|source|text|story|request|"
    r"instruction|prompt|answer|q)\s*:\s*"
)


def _split(text):
    if not isinstance(text, str) or not 0 < len(text) <= _MAX_LENGTH:
        return None
    # Explicit labels, line breaks and sentence endings can all separate a
    # question from the source. Preserve punctuation within a source sentence.
    parts = re.split(r"\n+|(?<=[.!?])\s+|\s*\|\s*", _LABEL.sub("\n", text))
    parts = [s.strip() for s in parts if s.strip()]
    if len(parts) < 2 or text.count("?") > 1:
        return None
    if any(_UNSUPPORTED.search(s) for s in parts):
        return None
    indices = [i for i, s in enumerate(parts) if s.endswith("?")]
    if not indices:
        indices = [i for i,s in enumerate(parts) if _REQUEST.search(s) and not _DIRECTIVE.match(s)]
    if not indices:
        # "Return only the author" names a detail. "Return only the answer"
        # is a formatting directive, and cannot be the sole question.
        indices = [i for i, s in enumerate(parts) if re.match(
            r"(?i)^(?:give|extract|copy|provide|return|show) (?:only |just )?(?:the )?"
            r"(?:exact )?(?:author|name|date|time|year|price|cost|amount|location|"
            r"city|venue|title|number|day|address|colou?r|age|weight)\b", s)]
    if not indices:
        return None
    i = indices[-1]
    question = parts[i]
    if "?" in question:
        question = re.sub(r"(?i)^.{0,65}?,\s*(?=(?:who|which|where|when|what|how)\b)", "", question)
    if not _REQUEST.match(question) or re.search(
        r"(?i)\b(?:and|or) (?:when|which|where|what|how|who)\b|"
        r"\b(?:both|all the|two answers|in your own words|step by step|"
        r"and (?:the )?(?:date|time|location|age|price|name|day|place|year)|"
        r"why|total|sum|average|ratio|more than|less than)\b", question
    ):
        return None
    if re.search(r"(?i)\b(?:give|copy|return|extract|show|tell|provide|find)\b.*\b(?:program|code for|example|instructions?|steps|advice|solution)\b", question):
        return None
    other = [s for k,s in enumerate(parts) if k != i and not _DIRECTIVE.match(s)]
    # Single short formatting requests after an interrogative belong to it.
    suffix = []
    if i > 0 and parts[i].endswith("?"):
        for s in parts[i + 1:]:
            if re.match(r"(?i)^(?:give|include|keep|use|omit|just|only|answer|reply|return|write|respond|no)\b", s):
                suffix.append(s)
    # Keep introductory context on the question line, e.g. "I ordered tea.
    # What was its price?", out of the answer candidates.
    if i and re.match(r"(?i)^i(?: |'m )", parts[i-1]) and "\n" + parts[i-1] + " " + parts[i] in text:
        suffix.append(parts[i-1])
    source = "\n".join(s for s in other if s not in suffix)
    if not source or len(source.split()) < 3 or len(_TOKEN.findall(text)) > 220:
        return None
    return source, " ".join([question] + suffix)


_TOKEN = re.compile(
    r"(?:(?:[+\-−] ?)?[$€£¥₹] ?|[$€£¥₹]?[+\-−] ?)?"
    r"\d+(?:[.,:/\-]\d+)*(?: ?%| ?°[CF]|[a-zA-Z]+)?"
    r"|[^\W\d_]+(?:[\w'’\-]*\w)?", re.UNICODE
)
_UNITS = set(("am pm kg g mg lb lbs oz kg km m cm mm miles mile feet foot ft inches inch "
              "yards yard ml l cups cup tsp tbsp meters metres hours minutes seconds days "
              "weeks months years hour minute second day week month year percent dollars "
              "euros pounds degrees people items tickets").split())
_COLORS = set(("red blue grey gray green black white orange yellow brown purple gold silver "
               "navy pink teal violet indigo beige turquoise amber crimson coral maroon lime "
               "ivory lavender cyan magenta olive tan copper scarlet").split())
_DAYS = set("monday tuesday wednesday thursday friday saturday sunday".split())
_STOP = set(("the a an this that these those their his her its my our your me we us i you he "
             "him she they them it there here some one is was were be am been being do does "
             "did are will would shall should could can had has have for in on at from to "
             "under with by and or if but as of into through between without over who whose "
             "whom when what where which how many much long only give name answer full exact "
             "show get please tell need use include just about").split())
_BREAK = _STOP | set(("then instead after until before during now also still already while "
                     "again since beside behind near via called named next each either "
                     "ask try call see meet read put give need look get bring scatter mix pack "
                     "find keep made make use take took next move go sell start end three two four "
                     "both out up down off more last most first second new old").split())
_CONNECTORS = {"of", "the", "at", "on", "in", "and", "for"}
_EQUIV = {}
for group in (
    "old earlier former previous initial original originally first previously before initially",
    "now new latest currently current revised updated instead replacement recent recently later",
    "end ends finish ending finally final", "begin begins starting start starts rise rises",
    "got received receive", "send sent", "brought bring", "left leave",
    "held hold", "write wrote written writer author authored", "took take taken", "make made",
    "choose chose selected", "go goes went", "pay paid cost costs price",
    "children child son daughter", "named name called", "asked ask",
    "show shown demonstrate", "ride lift", "back return returned", "colour color",
    "adjust adjustment adjusted", "provide supply", "approved approve approval signed",
    "change changed correction corrected", "problem issue", "serve serving served",
    "visitor guest", "rain rains wet",
    "lend loan loans", "fine good passed pass",
    "damaged cracked broke broken", "talk speech presentation", "arrive reach",
    "place location venue", "lost missing", "suggest recommend", "buy purchase",
    "collected collect pick picked pickup", "lead led", "route path", "build built",
):
    for word in group.split():
        _EQUIV[word] = group.split()[0]


@lru_cache(maxsize=4096)
def _stem(word):
    if word in _EQUIV:
        return _EQUIV[word]
    word = re.sub(r"(?<=\w)['’]s$", "", word)
    if len(word) >= 5:
        word = re.sub(r"(?:ing|ed|s)$", "", word)
        word = re.sub(r"(\w)\1$", r"\1", word)
        word = word.removesuffix("e")
    return _EQUIV.get(word, word)


def _kind(q):
    for kind, pattern in (
        ("color", "colou?r|shade"),
        ("when", "when"),
        ("number", "how (?:many|much|long|wide|tall|high|far|old)|weight|"
                   "length|amount|quantity|price|number|cost|year|unit|duration|distance"),
        ("time", "time|hour"),
        ("day", "weekday|day"),
        ("when", "date"),
        ("person", "who|whom|whose|person|full name|name of the .{1,25}er|author|student|teacher|worker|speaker"),
        ("place", "where|city|country|town|venue|location|building"),
        ("title", "title|book|route"),
    ):
        if re.search(r"\b(?:" + pattern + r")\b", q):
            return kind
    return "other"


def _candidates(source, tokens, lower):
    """Enumerate complete units, names and short phrases, preserving raw offsets."""
    n = len(tokens)
    j = 0
    while j < n:
        t = tokens[j].group()
        w = lower[j]
        j += 1
        if any(c.isdigit() for c in t):
            if j < n and lower[j] in _UNITS and source[tokens[j-1].end():tokens[j].start()] == " ":
                j += 1
                yield j-2, j, "numeric"
            else:
                yield j-1, j, "numeric"
            continue
        if w in _BREAK or "'" in w or "’" in w:
            continue
        start = j-1
        proper = t[0].isupper()
        yield start, j, "proper" if proper else "common"
        for k in range(j, min(n, start + 5)):
            if source[tokens[k-1].end():tokens[k].start()] != " ":
                break
            word = tokens[k].group()
            if any(c.isdigit() for c in word):
                break
            if proper and lower[k] in _CONNECTORS:
                continue
            if lower[k] in _BREAK or word[0].isupper() != proper or "'" in word:
                break
            if not proper and k - start > 2:
                break
            yield start, k+1, "proper" if proper else "common"


def _features(source, question):
    q = question.lower()
    kind = _kind(q)
    tokens = list(_TOKEN.finditer(source))
    lower = [t.group().lower() for t in tokens]
    stems = [_stem(w) for w in lower]
    keys = {_stem(t.group()) for t in _TOKEN.finditer(q) if t.group() not in _STOP}
    # A measurement of length is not evidence of width, nor is an opening
    # time an answer to a question about closing. Preserve the requested role.
    for role in ("wide", "width", "height", "depth", "close", "closed", "closing"):
        if kind in {"number", "time"} and role in q.split() and not any(
            w.startswith(role[:3]) for w in lower
        ):
            return
    hits = [i for i, s in enumerate(stems) if s in keys]
    freq = Counter(stems)
    strong = [i for i in hits if freq[stems[i]] == 1]
    # Separating a nearby match by a clause or sentence boundary weakens it.
    boundaries = [0.0]
    for i in range(1, len(tokens)):
        gap = source[tokens[i-1].end():tokens[i].start()]
        cost = (5 if re.search(r"[.!?\n]", gap) else 2 if re.search(r"[,;]", gap)
                or lower[i] in {"but", "and", "while", "then"} else 0)
        boundaries.append(boundaries[-1] + cost)
    caps = [t.group()[0].isupper() and w not in _BREAK for t,w in zip(tokens,lower)]
    # A named entity or qualifier separates alternatives more reliably than
    # a repeated event word. Ignore generic formatting vocabulary here.
    focuses = [k for k in hits if lower[k] in _COLORS or caps[k] or
               lower[k] in {"today", "yesterday", "tomorrow", "only", "previous", "instead"}]
    changes = bool(re.search(r"\b(now|latest|new|current|recently|after|instead|replacement|finally)\b", q))
    original = bool(re.search(r"\b(original|originally|old|earlier|previous|before|initial|first)\b", q))
    # When a question ends with a known object (e.g. "the red parcel"),
    # candidates in its own clause should outrank nearby parallel clauses.
    named = re.findall(r"\b(?:the|for|with|of|about) ([a-z]+)\b", q)
    objects = {_stem(x) for x in named}
    anchors = {k for k in hits if stems[k] in objects}
    for i, j, shape in _candidates(source, tokens, lower):
        start, end = tokens[i].start(), tokens[j-1].end()
        raw = source[start:end]
        w = lower[i]
        number = shape == "numeric"
        color = w in _COLORS and j == i + 1
        day = w.rstrip("s") in _DAYS
        clock = number and (":" in raw or lower[j-1] in ("am","pm"))
        proper = shape == "proper" and not day
        if kind in {"number", "time"} and not number and w not in {"noon","midnight"}:
            continue
        if kind in {"person","color","day"} and number:
            continue
        if kind == "color" and any(x in _COLORS for x in lower) and not color:
            continue
        if kind == "day" and any(x.rstrip("s") in _DAYS for x in lower) and not day:
            continue
        if kind == "title" and i and lower[i-1] == "by":
            continue
        if kind == "person" and not proper:
            continue
        if "one word" in q and j-i != 1:
            continue
        left = lower[i-1] if i else ""
        right = lower[j] if j < len(tokens) else ""
        lsep = not i or source[tokens[i-1].end():start] != " "
        rsep = not right or source[end:tokens[j].start()] != " "
        inside = len(keys.intersection(stems[i:j]))
        def affinity(indices):
            return max((1 / (1 + .24 * (abs(k-edge) - 1 +
                       abs(boundaries[k]-boundaries[edge])))
                       for k in indices if k < i or k >= j
                       for edge in [i if k < i else j-1]), default=0)
        compatible = (
            (kind == "color" and color) or
            (kind == "day" and day) or
            (kind == "when" and (day or number or w in {"noon","midnight"})) or
            (kind in {"time","number"} and number) or
            (kind in {"person","place","title"} and proper) or
            (kind == "other" and not (number or day or color))
        )
        near = [k for k in hits if (k < i or k >= j) and
                abs(boundaries[k] - boundaries[i if k < i else j-1]) <= 2]
        same = [k for k in near if boundaries[k] == boundaries[i if k < i else j-1]]
        after = [k for k in same if k >= j]
        before = [k for k in same if k < i]
        agent = kind == "person" and not re.search(r"\b(?:to|by|for)\??$", q)
        locative = left in {"at","in","to","from","inside","outside","on","near","via"}
        role = left in {"to","for","by","with","ask","from","call","see"}
        ordinal = i / max(1, len(tokens) - 1)
        feat = (
            1, bool(hits), bool(strong), affinity(hits), affinity(strong), inside,
            inside > 0, compatible, not compatible and kind != "other",
            number and kind not in {"time", "number", "when"},
            day and kind not in {"day", "when"}, color and kind != "color",
            proper and kind == "person", kind == "color" and color,
            kind == "day" and day, kind == "time" and clock,
            proper and kind == "place", proper and kind == "title",
            lsep, rsep, left in _BREAK, right in _BREAK,
            left in {"a","an","the"}, left in {"in","on","at","by","to","from"},
            proper and not lsep and caps[i-1], proper and not rsep and caps[j],
            not proper and not number and not rsep and right not in _BREAK,
            not proper and not number and not lsep and left not in _BREAK,
            j-i > 1, j-i > 2, j-i > 3,
            proper and (lsep or left in _BREAK) and (rsep or right in _BREAK),
            any(lower[k] in _CONNECTORS for k in range(i,j)),
            bool(j < len(tokens) and lower[j] in {"is","are","was","were","will","has"}),
            bool(i and left in {"is","was","were","are","named","called"}),
            not proper and not number and w.endswith(("ing","ed","ly")),
            bool(keys) and not hits, bool(inside) and j-i == 1,
            len(near), len(same), bool(near), affinity(same), affinity(focuses),
            agent and bool(after), kind == 'person' and locative,
            kind == 'person' and role, kind == "place" and locative,
            kind == "place" and not locative and not lsep,
            kind == "other" and proper, proper and right in {"at","on","in"},
            kind == "other" and number, proper and right in {"will", "has", "is"},
            changes and left == "to", changes and right == "instead",
            changes * ordinal, original * ordinal,
            original and left == "from", original and left == "to",
            changes and left == "from", day and "that day" in q,
            not proper and not number and left in _BREAK and (rsep or right in _BREAK),
            kind == "other" and not proper and not number and bool(before),
            affinity(after) if kind == "person" else 0.0,
            affinity(before) if kind == "place" else 0.0,
            len([k for k in same if k in focuses]),
            bool(near) and len(near) == len(hits),
            len([k for k in same if freq[stems[k]] == 1]),
            kind == "person" and bool(after) and not before,
            kind == "place" and left in {"in","at","inside"},
            kind == "other" and right in {"has","will","is"} and proper,
            bool(anchors.intersection(after)) and agent,
        )
        yield raw, feat


def fit(rows):
    """Minimize regularized conditional log loss over spans plus a null choice."""
    import numpy as np

    groups = []
    targets = []
    offsets = [0]
    for _, text, answer in rows:
        parts = _split(text)
        if not parts:
            raise ValueError("Expected a passage and a literal question")
        candidates = list(_features(*parts))
        if not candidates:
            if answer == "unknown":
                continue
            raise ValueError("No candidates")
        group = [(0,) * len(candidates[0][1])] + [feat for _, feat in candidates]
        labels = ["unknown"] + [s for s, _ in candidates]
        if answer not in labels:
            raise ValueError(f"Missing candidate for {parts[1]!r}: {answer!r}")
        targets.append(offsets[-1] + labels.index(answer))
        groups.extend(group)
        offsets.append(len(groups))
    if not groups:
        raise ValueError("Expected at least one training row")
    x = np.asarray(groups, dtype=np.float64)
    starts = np.array(offsets[:-1])
    lengths = np.diff(offsets)
    weights = np.zeros(x.shape[1])
    grad_sq = np.ones_like(weights) * 1e-8
    for _ in range(100):
        scores = np.einsum("ij,j->i", x, weights)
        scores -= np.repeat(np.maximum.reduceat(scores, starts), lengths)
        probabilities = np.exp(scores)
        probabilities /= np.repeat(np.add.reduceat(probabilities, starts), lengths)
        probabilities[targets] -= 1
        gradient = np.einsum("ij,i->j", x, probabilities) / len(targets) + .0005 * weights
        grad_sq += gradient**2
        weights -= 1.2 * gradient / np.sqrt(grad_sq)
    return {"weights": weights.tolist()}


def predict(params, text):
    """Return a source span, or None for a missing or unsupported answer."""
    parts = _split(text)
    if not parts:
        return None
    source, question = parts
    q = question.lower().split("?")[0]
    words = [t.group().lower() for t in _TOKEN.finditer(source)]
    stems = {_stem(w) for w in words}
    request = [_stem(t.group()) for t in _TOKEN.finditer(q) if t.group() not in _STOP]
    kind = _kind(question.lower())
    if request and kind != "title" and not stems.intersection(request):
        if len(request) >= 3 or (kind == "number" and
                sum(any(c.isdigit() for c in w) for w in words) > 1):
            return None
    # A qualifier absent from the source can change the requested fact
    # even when the main verb is present.
    if kind == "person" and re.search(r"\bthe (?:[a-z]+ )?[a-z]+(?:s|er)\s*$", q):
        if request and request[-1] not in stems and request[-1] not in {"author", "person"}:
            return None
    weights = params["weights"]
    best, score = None, 0.0
    for raw, features in _features(*parts):
        value = sum(w * f for w, f in zip(weights, features, strict=True))
        if value > score:
            best, score = raw, value
    return best
