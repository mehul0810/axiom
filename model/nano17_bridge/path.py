"""Conservative span extraction over short, locally bound evidence paths.

The 1.7 predicate model provides known relations and their query vocabulary.
An unknown predicate may connect two spans only when the question itself
supplies the corresponding word. No inferred or generated names are returned.
"""
from collections import defaultdict

from model.nano17 import semantic


_SKIP = semantic._NOISE | {"s", "who", "whom", "which", "that", "person", "one", "object", "and",
                          "current", "also", "currently", "finally", "now"}
_PAST = {"first", "start", "beginning", "initially", "originally"}
_PRIOR = {"previously", "previous", "earlier"}
_EXCLUDE = {"after", "before", "during", "when", "until", "since", "than", "whether",
            "may", "must", "might", "each", "every", "any", "either", "former"}
_AUX = {"is", "are", "was", "were"}
_CHANGE = {"becomes", "became", "replaces", "replaced", "succeeds", "succeeded"}
_IRREGULAR = {"had": "have", "has": "have", "held": "hold", "gave": "give",
              "given": "give", "took": "take", "made": "make", "won": "win",
              "wrote": "write", "written": "write", "built": "build", "ran": "run",
              "taught": "teach", "led": "lead", "sold": "sell", "sent": "send"}


def _stem(word):
    word = word.casefold()
    if word in _IRREGULAR:
        word = _IRREGULAR[word]
    if len(word) > 4 and word.endswith(("ies", "ied")):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("ches", "shes", "xes", "sses")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]
    for ending in ("ing", "ed", "e"):
        if len(word) >= len(ending) + 3 and word.endswith(ending):
            word = word[:-len(ending)]
            if ending != "e" and word[-1] == word[-2] and word[-1] in "ptnmr":
                word = word[:-1]
            break
    return word


def _terms(words):
    return {_stem(w) for w in words if w not in _SKIP | semantic._WH}


def _open(words):
    """Find the boundary of a short NP, then read a repeated lexical predicate."""
    low = [w.casefold() for w in words]
    if "s" in low[1:] and any(w in _AUX for w in low):
        # Possessive field, e.g. "Vale's archivist is Inez".
        i = low.index("s", 1)
        j = next(k for k, w in enumerate(low) if w in _AUX)
        return semantic._entity(words[:i]), " ".join(low[i+1:j]), semantic._entity(words[j+1:])
    start = int(low[0] in semantic._ARTICLES)
    i = start + 1
    while i < len(words) and words[i][0].isupper() and words[start][0].isupper():
        i += 1
    if i >= len(words)-1:
        raise ValueError("Missing predicate")
    a = semantic._entity(words[:i])
    tail = low[i+1:]
    if low[i] in (_AUX | {"became", "becomes"}) and "of" in tail:
        j = low.index("of", i+1)
        return semantic._entity(words[j+1:]), " ".join(low[i+1:j]), a
    if low[i] in _AUX and tail[1:2] == ["by"]:
        return semantic._entity(words[i+3:]), tail[0], a
    if low[i] in _AUX and tail[0] in {"at", "inside", "within", "on", "near", "under"}:
        return a, "place", semantic._entity(words[i+2:])
    if low[i] in _AUX | {"became", "becomes"}:
        return a, "job" if tail[0] in semantic._ARTICLES else "attribute", semantic._entity(words[i+1:])
    j = i + 1
    if tail[0] in {"in", "at", "to", "for", "of", "on", "with", "from", "into"}:
        j += 1
    return a, low[i], semantic._entity(words[j:])


class _Evidence:
    def __init__(self, weights):
        self.weights = weights
        self.history = defaultdict(list)
        self.changes = set()
        self.names = {}
        self.subject = self.recipient = self.item = None

    def bind(self, source, role, target, change=False):
        if not role or source.casefold() == target.casefold() or not _terms(role.split()):
            raise ValueError("Missing link")
        for value in (source, target):
            if set(value.casefold().split()) & (semantic._WH | {"it", "he", "she", "they", "him", "them", "her", "their"}):
                raise ValueError("Unbound pronoun")
            self.names.setdefault(value.casefold(), value)
        key = source.casefold(), role
        values = self.history[key]
        if values and values[-1] != target.casefold() and role in {"place", "holder", "job", "leader", "attribute"} and not change:
            raise ValueError("Inconsistent state")
        if not values or target.casefold() != values[-1]:
            values.append(target.casefold())
        if change and len(values) > 1:
            self.changes.add(key)

    def add(self, fact):
        words = semantic._WORD.findall(fact)
        low = [w.casefold() for w in words]
        if not words or _EXCLUDE.intersection(low):
            raise ValueError("Unsupported clause")
        change = bool(set(low) & (_CHANGE | {"now", "later", "next", "finally", "subsequently"}))
        words = [w for w in words if w.casefold() not in semantic._TIME | {"also", "currently"}]
        if not words:
            raise ValueError("No content")
        if fact.startswith("@") and self.recipient:
            words[:0] = self.recipient.split()
        elif words[0].casefold() in {"she", "he", "they"} and self.subject and not self.recipient:
            words[:1] = self.subject.split()
        elif words[0].casefold() == "it" and self.item:
            words[:1] = self.item.split()
        low = [w.casefold() for w in words]
        obj = None
        try:
            a, role, b, obj = semantic._parse(self.weights, " ".join(words), self.subject, None)
        except ValueError:
            a, role, b = _open(words)
        self.subject, self.recipient, self.item = a, None, None
        # Definite identity has a single occupant. Treat a bare description
        # ("is a ...") as a non-exclusive property instead.
        if role in {"color", "job", "attribute"} and "the" in low[1:]:
            j = low.index("the", 1)
            if low[j-1] in _AUX | {"became", "becomes"}:
                self.bind(b, "occupant", a, change)
                return
        if role in {"succeeds", "succeeded", "replaced", "replaces"}:
            # A substitution is safe only if the outgoing person has one binding.
            (source, field), = [key for key, history in self.history.items()
                                if history[-1] == b.casefold()]
            self.bind(self.names[source], field, a, True)
            self.bind(a, role, b)
            return
        if role.startswith("-"):
            a, role, b = b, role[1:], a
        if role == "move":
            if obj:
                self.bind(a, "place", obj)
            self.bind(a, "place", b, True)
        elif role == "own":
            self.item = b
            self.bind(b, "holder", a, change)
        elif role in {"give", "receive"}:
            if role == "receive":
                a, b = b, a
            if not obj:
                item, = [x for (x, r), vals in self.history.items()
                         if r == "holder" and vals[-1] == a.casefold()]
                obj = self.names[item]
            self.bind(obj, "holder", a)
            self.bind(obj, "holder", b, True)
            self.item, self.recipient = obj, b
        elif role == "swap":
            raise ValueError("Exchange needs the structured reader")
        else:
            self.bind(a, role, b, change)

    def edges(self, mode):
        for (src, role), values in self.history.items():
            if (src, role) in self.changes:
                index = {"first": 0, "previous": -2, "last": -1}[mode]
                if index == -2 and len(values) == 1:
                    continue
                values = [values[index]]
            for dst in values:
                yield src, role, dst


def _resolve(world, ask):
    matches = []
    for name in world.names:
        parts = name.split()
        for i in range(len(ask)-len(parts)+1):
            if ask[i:i+len(parts)] == parts:
                matches.append((i, i+len(parts), name))
    anchors = [(i,j,x) for i,j,x in matches if not any(
        a <= i and j <= b and b-a > j-i for a,b,_ in matches)]
    if not anchors or len(anchors) > 3:
        return
    excluded = {k for i,j,_ in anchors for k in range(i,j)}
    query = [w for i,w in enumerate(ask) if i not in excluded]
    if _EXCLUDE.intersection(query):
        return
    first, prior = bool(_PAST.intersection(query)), bool(_PRIOR.intersection(query))
    if first and prior or (first or prior) and (not world.changes or
            {"current", "currently", "now", "finally"}.intersection(query)):
        return
    edges = set(world.edges("first" if first else "previous" if prior else "last"))
    words = [w for w in query if w not in _PAST | _PRIOR]
    requested = _terms(words)
    wh = next(w for w in words if w in semantic._WH)
    if not requested and wh == "who" and len(anchors) == 1 and _AUX.intersection(words):
        answers = {b for a, role, b in edges if a == anchors[0][2] and role == "occupant"}
        if len(answers) == 1:
            return world.names[answers.pop()]
    if not requested and wh != "where":
        return
    obj = bool({"did", "do", "does"}.intersection(words))
    active = wh == "who" and not obj and not _AUX.intersection(words)
    focus = next((_stem(w) for w in words if _stem(w) in requested), None)
    # Each query anchor must support the same answer. Every hop must be
    # justified, and the union of hops must account for all content words.
    candidates = []
    for _, _, origin in anchors:
        supported = defaultdict(set)
        for path, end in semantic.paths(edges, origin):
            if len(path) > len(requested) + int(wh == "where"):
                continue
            if end in {x for _,_,x in anchors}:
                continue
            covered = set()
            for k, step in enumerate(path):
                labels = world.weights["routes"].get(step, ())
                relation = step.lstrip("-")
                cues = _terms(labels) | _terms(relation.split())
                final = k == len(path)-1
                if final and wh == "where" and "where" not in labels:
                    break
                if final and wh == "who" and labels and "who" not in labels:
                    break
                if final and active and len(anchors) == 1 and focus not in cues:
                    break
                if final and not labels:
                    # Active subject questions traverse an open verb backwards.
                    if obj and step.startswith("-"):
                        break
                    if active and not step.startswith("-"):
                        break
                shared = cues & requested
                if not shared and not (final and wh == "where"):
                    break
                covered.update(shared)
            else:
                supported[end].add(frozenset(covered))
        candidates.append(supported)
    answers = []
    for answer in set.intersection(*(set(c) for c in candidates)):
        coverage = {frozenset()}
        for c in candidates:
            coverage = {prefix | terms for prefix in coverage for terms in c[answer]}
            if len(coverage) > 64:
                return
        if requested in coverage:
            answers.append(answer)
    if len(answers) == 1:
        return world.names[answers[0]]


def predict(weights, text):
    parts = semantic._partition(text)
    if not parts:
        return
    facts, ask = parts
    world = _Evidence(weights)
    try:
        for fact in facts:
            world.add(fact)
        result = _resolve(world, ask)
    except ValueError:
        return
    if result and result in text:
        return result
