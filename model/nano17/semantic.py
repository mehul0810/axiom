"""Learned predicate emissions and question-conditioned evidence path selection."""
from collections import defaultdict
import re

_WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")
_WH = {"where", "who", "what", "which", "whom", "whose"}
_ARTICLES = {"a", "an", "the"}
_TIME = {"then", "next", "now", "later", "afterwards", "afterward", "finally",
         "initially", "originally", "first", "subsequently", "eventually", "lastly"}
_NOISE = _ARTICLES | _TIME | set(
    "is was are were did does do would can of to for on in at as by from with that "
    "this please tell return name answer reply give me only just now currently "
    "still end beginning previous previously earlier currently final originally".split())
_UNSUPPORTED = re.compile(
    r"\d|[{}\[\]=<>_/@\\]|\b(?:not|no|none|except|never|neither|without|or|unless|if|might|"
    r"maybe|perhaps|possibly|would|will|could|should|either|beforehand|why|how|"
    r"json|csv|xml|uppercase|lowercase|capitalized|reverse|backwards|letters?|initials?|"
    r"spell|translate|explain|explanation required|sentence|alphabetical|sorted|all|both|"
    r"second|third|fourth|other|else|count|many|different|same)\b|n['’]t\b", re.I)
_INSTRUCTION = re.compile(
    r"(?:(?:please |just |only )*(?:answer|reply|respond|return|give|output|provide)"
    r"(?: (?:with|in|a|the|only|one|single|just|briefly|short|word|name|item|object|"
    r"person|city|country|place|location|team|color|colour|answer|itself|text|please|directly))*"
    r"|(?:the |just |only )*(?:name|answer|one word|one name|city|item|color|colour|"
    r"location|person|place|object|country|team)(?: only| please)*"
    r"|(?:read |use |given |from |based on |according to )?(?:the |these |this |following )*"
    r"(?:story|facts|text|clues|passage|information|question|context|notes|data|details)(?: below)?)", re.I)


def _partition(text):
    """Retain evidence on either side of the question. Reject unknown directives."""
    if len(text) > 3072 or text.count("?") != 1 or _UNSUPPORTED.search(text):
        return
    text = re.sub(r"['’]s\b", " 's", text)
    if len(_WORD.findall(text)) > 220:
        return
    left, right = text.split("?")
    parts = re.split(r"[.;:!\n]", left.strip())
    question = parts.pop().strip()
    if not question:
        return
    facts = []
    for piece in parts + re.split(r"[.;:!\n]", right):
        s = " ".join(piece.split()).strip(" ,")
        if not s or _INSTRUCTION.fullmatch(s):
            continue
        # Coordinated subjects of an exchange stay in one clause.
        s = re.sub(r",?\s+(?:and\s+)?(?:then|while|but|whereas)\s+", ";", s, flags=re.I)
        s = re.sub(r",\s+who\s+", ";@ ", s, flags=re.I)
        s = re.sub(r"\s+and\s+(?=\S+\s+(?!swap|exchang|trad|switch))", ";", s, flags=re.I)
        s = re.sub(r",\s+(?!(?:then|now|next)\b)", ";", s, flags=re.I)
        for part in s.split(";"):
            part = part.strip()
            if not part or part.casefold() in _TIME | {"at first", "in the end", "at the start"}:
                continue
            facts.append(part)
    ask = [w.casefold() for w in _WORD.findall(question)]
    if len(facts) > 25 or not facts or not ask or len(ask) > 38:
        return
    starts = [i for i, w in enumerate(ask) if w in _WH]
    if not starts or len(starts)>1 and ask[starts[1]-1] not in {"person","one","company","team"}:
        return
    i = starts[0]
    if set(ask[:i]) - _NOISE - {"according", "based", "story", "facts", "passage", "text",
                              "given", "these", "using", "information", "following"}:
        return
    return facts, ask


def _entity(words):
    while words and words[0].casefold() in _ARTICLES:
        words = words[1:]
    if (not 1 <= len(words) <= 4 or any(w.casefold() in {
            "and", "that", "which", "who", "from", "to", "at", "in", "on", "of", "by",
            "is", "was", "were", "are", "has", "had", "with", "his", "her", "their",
            "she", "he", "they", "it", "s", "but", "also", "while", "until", "before",
            "after", "than", "into", "near", "instead", "when"} for w in words)):
        raise ValueError("Unresolved noun phrase")
    return " ".join(words)


def _parse(weights, fact, subject, previous):
    words = _WORD.findall(fact)
    while words and words[0].casefold() in _TIME | {"and"}:
        words.pop(0)
    words = [w for w in words if w.casefold() not in {"now", "also", "later", "then", "currently"}]
    if not words:
        raise ValueError("Empty evidence")
    if fact.startswith("@") and previous:
        words = previous.split() + words
    lower = [w.casefold() for w in words]
    if lower[0] in {"he", "she", "they"} and subject and not previous:
        words[0] = subject
    for i in range(min(6, len(words))):
        for k in range(min(len(words), i + 6), i, -1):
            phrase = " ".join(lower[i:k])
            tag = weights["verbs"].get(phrase)
            if not tag:
                continue
            head = words[:i] or ([subject] if subject else [])
            tail = words[k:]
            role = tag[0]
            if role == "swap":
                if "and" in lower[:i]:
                    j = lower.index("and")
                    a, b = _entity(words[:j]), _entity(words[j+1:i])
                    if set(lower[k:]) - {"their", "the", "items", "objects", "things", "possessions"}:
                        raise ValueError("Partial exchange")
                elif "with" in lower[k:]:
                    a, b = _entity(head), _entity(words[lower.index("with")+1:])
                else:
                    raise ValueError("Unknown exchange")
                return a, role, b, None
            a = _entity(head)
            if role in {"give", "receive"}:
                prep = "to" if role == "give" else "from"
                if prep in lower[k:]:
                    j = lower.index(prep, k)
                    item, b = words[k:j], _entity(words[j+1:])
                elif role == "give" and len(tail) >= 2 and tail[0][:1].isupper():
                    b, item = _entity(tail[:1]), tail[1:]
                elif role == "receive":
                    return a, "own", _entity(tail), None
                else:
                    raise ValueError("No recipient")
                ref = " ".join(w.casefold() for w in item)
                obj = None if ref in {"it", "the item", "the object", "the thing"} else _entity(item)
                return a, role, b, obj
            if role == "move" and lower[k:k+1] == ["from"] and "to" in lower[k:]:
                j = lower.index("to", k)
                return a, role, _entity(words[j+1:]), _entity(words[k+1:j])
            if role == "move" and lower[k:k+1] in (["to"], ["into"]):
                tail = tail[1:]
            return a, role, _entity(tail), None
    raise ValueError("No supported predicate")


class _World:
    def __init__(self):
        self.edges = set()
        self.history = defaultdict(list)
        self.names = {}

    def record(self, entity, relation, value, changed=False):
        key = entity, relation
        prior = self.history[key]
        if prior and prior[-1] != value:
            if not changed:
                raise ValueError("Conflicting evidence")
            self.edges.remove((entity, relation, prior[-1]))
        if not prior or prior[-1] != value:
            prior.append(value)
        self.edges.add((entity, relation, value))

    def apply(self, a, role, b, obj):
        for name in (a, b, obj):
            if name:
                self.names.setdefault(name.casefold(), name)
        a, b = a.casefold(), b.casefold()
        obj = obj and obj.casefold()
        if a == b:
            raise ValueError("Self reference")
        if role.startswith("-"):
            a, role, b = b, role[1:], a
        # Single-valued relations point from the item to its current holder.
        if role == "own":
            self.record(b, "holder", a)
        elif role == "move":
            if obj:
                self.record(a, "place", obj)
            self.record(a, "place", b, True)
        elif role in {"give", "receive", "swap"}:
            if role == "receive":
                a, b = b, a
            def single(person):
                item, = [x for x, edge, y in self.edges if edge == "holder" and y == person]
                return item
            if role == "swap":
                first, second = single(a), single(b)
                self.record(first, "holder", b, True)
                self.record(second, "holder", a, True)
            else:
                obj = obj or single(a)
                if obj in {a, b}:
                    raise ValueError("Invalid object")
                self.record(obj, "holder", a)
                self.record(obj, "holder", b, True)
        else:
            self.record(a, role, b)


def paths(edges, origin):
    """Enumerate only short simple paths. Keep polarity in both directions."""
    graph = defaultdict(list)
    for a, edge, b in sorted(edges):
        graph[a].append((edge, b))
        graph[b].append(("-"+edge, a))
    stack = [(origin, (), (origin,))]
    count = 0
    while stack:
        node, route, visited = stack.pop()
        for role, end in graph[node]:
            if end in visited:
                continue
            count += 1
            if count > 96:
                raise ValueError("Dense evidence graph")
            trail = (*route, role)
            yield trail, end
            if len(trail) < 4:
                stack.append((end, trail, (*visited, end)))


def features(question, route):
    """Back off from full routes to shared endpoint evidence and local links."""
    path = "/".join(route)
    cues = sorted(set(question) - _NOISE - {"s", "at", "after", "before"})
    for label in ("end:"+route[-1], "path:"+path, "length:"+str(len(route))):
        yield label
        for cue in cues:
            yield label+" "+cue
    for role in sorted(set(route[:-1])):
        for cue in cues:
            yield "via:"+role+" "+cue


def _answer(weights, facts, ask):
    world = _World()
    subject = previous = None
    for fact in facts:
        a, role, b, obj = _parse(weights, fact, subject, previous)
        world.apply(a, role, b, obj)
        subject = a
        previous = b if role in {"give", "receive"} else None
    matches = []
    for name in world.names:
        tokens = name.split()
        for i in range(len(ask)-len(tokens)+1):
            if ask[i:i+len(tokens)] == tokens:
                matches.append((i, i+len(tokens), name))
    matches = [(i,j,n) for i,j,n in matches if not any(
        a <= i and j <= b and b-a > j-i for a,b,_ in matches)]
    if len(matches) != 1:
        return
    i,j,origin = matches[0]
    question = ask[:i] + ask[j:]
    terms = set(question)
    if terms & {"before", "after", "until", "during", "when"}:
        return
    edges = world.edges
    initial = bool(terms & {"first", "initially", "originally", "start", "beginning"})
    prior = bool(terms & {"earlier", "previously", "previous"})
    if initial or prior:
        if initial and prior or terms & {"current", "currently", "now", "end", "finally"}:
            return
        edges = {(x, r, h[0] if initial else h[-2] if len(h)>1 else h[-1])
                 for (x,r),h in world.history.items()}
        if not any(len(h) > 1 and origin in (x, *h) for (x,_),h in world.history.items()):
            return
    cues = terms - _NOISE - {"s"}
    # A specific requested attribute overrides weak correlations with other
    # words. Never answer a city question with the name of an employer.
    attributes = cues & {"city","country","color","colour","room","language","subject",
                         "job","profession","item","object","container"}
    scores = {}
    for route, answer in paths(edges, origin):
        support = set(weights["routes"].get("/".join(route), ()))
        if attributes and not attributes & support:
            continue
        if not cues & _WH & support or cues - _WH and not (cues - _WH) & support:
            continue
        value = sum(weights["rank"].get(k, 0.) for k in features(question, route))
        if value > scores.get(answer, float("-inf")):
            scores[answer] = value
    best = sorted(scores, key=scores.get, reverse=True)
    if not best or scores[best[0]] < -0.5 or len(best)>1 and scores[best[0]] < scores[best[1]]+0.5:
        return
    return world.names[best[0]]


def predict(weights, text):
    parts = _partition(text)
    if parts:
        try:
            return _answer(weights, *parts)
        except ValueError:
            # Unsupported scene, conflict or ambiguous reference.
            return None
