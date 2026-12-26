"""Lexical emissions followed by bounded, unique-path structured decoding."""
from collections import defaultdict
import re

_WORD = re.compile(r"\w+")
LIMIT = 256


def _tag(table, word):
    # Abstain on rare or ambiguous observations, including unseen labels.
    record = table.get(word.casefold())
    if record and record[1] >= 8 and record[1] >= .99 * record[2]:
        return record[0]


def _rank(edges, ask, weights):
    # Keep one partial order, rejecting mixed axes, cycles and tied ranks.
    if any(w.casefold() in {"third","fourth","fifth","sixth","seventh","eighth",
                            "ninth","tenth","eleventh","twelfth","penultimate"} for w in ask):
        return None
    next_nodes = defaultdict(set)
    axes = set()
    names = set()
    for words in edges:
        hits = []
        for i, word in enumerate(words):
            context = " ".join(words[max(0, i-1):i+1])
            label = _tag(weights["edge"], context) or _tag(weights["edge"], word)
            if label:
                hits.append((i, label))
        if not hits:
            if sum(w[:1].isupper() and _tag(weights["field"],w) != "skip" for w in words) >= 2:
                return None
            continue
        head = None
        for i, label in hits:
            axis, direction = label.split("/")
            axes.add(axis)
            if head is None or "and" in words[:i]:
                head = next((w for w in reversed(words[:i]) if w[:1].isupper()), None)
            tail = next((w for w in words[i+1:] if w[:1].isupper()), None)
            if not head or not tail or head == tail:
                return None
            a, b = (head, tail) if direction == "high" else (tail, head)
            next_nodes[a].add(b)
            names.update([a, b])
    if not 3 <= len(names) <= 12 or len(axes) != 1:
        return None
    order = []
    while names:
        starts = names.difference(*(next_nodes[x] for x in names))
        if len(starts) != 1:
            return None
        order.append(starts.pop())
        names.remove(order[-1])
    targets = {_tag(weights["rank"], w) for w in ask} - {None}
    if not targets:
        targets = {_tag(weights["edge"], w) for w in ask} - {None}
    # Compose ordinals with a direction ("second shortest").
    second = "*/second" in targets
    if second:
        targets.remove("*/second")
        if not targets:
            targets = {_tag(weights["edge"], w) for w in ask} - {None} or {"*/high"}
    if len(targets) != 1:
        return None
    axis, role = targets.pop().split("/")
    if axis not in axes and axis != "*":
        return None
    subset = [name for name in order if name in ask]
    if subset:
        if len(subset) < 2:
            return None
        order = subset
    if role == "middle":
        return order[len(order)//2] if len(order) % 2 and not second else None
    return order[int(second) if role == "high" else -1-int(second)]


def _inventory(facts, ask, weights):
    # The decoder retains only the final assignment.
    if any(w.casefold() in {"before","initially","originally","first","start","prior",
                            "beginning","earlier","previously","initial"} for w in ask):
        return None
    held = {}
    changes = 0
    for words in facts:
        roles = [_tag(weights["event"], w) for w in words]
        steps = [i for i, label in enumerate(roles) if label]
        if not steps:
            if any(w in held or w in held.values() for w in words):
                return None
            continue
        # A terminal object phrase can itself contain a possession tag.
        if any(roles[j] != "take" for j in steps[1:]):
            return None
        i = steps[0]
        people = [w for w in words if w[:1].isupper() and _tag(weights["field"], w) != "skip"]
        if roles[i] == "take" and len(people) == 1:
            person, = people
            obj = words[-1]
            if changes or person in held or obj in held.values() or obj in people:
                return None
            held[person] = obj
        elif roles[i] == "swap" and len(people) == 2:
            a, b = people
            if a == b or a not in held or b not in held:
                return None
            held[a], held[b] = held[b], held[a]
            changes += 1
        elif roles[i] == "pass" and len(people) == 2:
            a, b = people
            if a not in held or b in held or words.index(a) >= i or words.index(b) <= i:
                return None
            item = words[-3] if words[-2].casefold() == "to" else words[-1]
            if item != held[a] and not _tag(weights["reference"], item):
                return None
            held[b] = held.pop(a)
            changes += 1
        else:
            return None
    if changes:
        results = [y for a, b in held.items() for x, y in ((a, b), (b, a)) if x in ask]
        if len(results) == 1:
            return results[0]


def _cues(words):
    return {w.casefold().removesuffix("ed").removesuffix("s") for w in words
            if len(w)>2 and w.casefold() not in {"the","was","are","does","did","what","who","which"}}


def _link(facts, ask, weights):
    # Traverse an evidence chain only from a named endpoint. A distractor
    # chain can be present, but no branch may offer multiple completions.
    if not any(_tag(weights["query"], w) for w in ask):
        return None
    graph = defaultdict(set)
    cues = {}
    for words in facts:
        fields = [(word, _tag(weights["field"], word)) for word in words]
        entities = [w for w, tag in fields if tag == "slot" or (not tag and w[:1].isupper())]
        if all(tag == "skip" for _, tag in fields):
            continue
        if len(entities) == 1:
            entities = [w for w, tag in fields if tag != "skip"]
        if len(entities) != 2 or not any(tag == "skip" for _, tag in fields):
            return None
        a, b = entities
        if a == b or b in graph[a]:
            return None
        graph[a].add(b)
        graph[b].add(a)
        cues[a,b] = cues[b,a] = _cues(w for w in words if w not in entities)
    origins = set(ask).intersection(graph)
    if len(origins) != 1:
        return None
    current = origins.pop()
    path = set()
    steps = []
    for _ in range(6):
        if current in path:
            return None
        path.add(current)
        possible = graph[current] - path
        if not possible:
            if len(path)<3 or len(graph[current])!=1:
                return None
            # An explicit question about an intermediate relation cannot
            # be answered by blindly following the path to its endpoint.
            target = _cues(ask)
            if ask[0].casefold() in {"what","which"}:
                earlier = set.union(*steps[:-1])
                if (target & earlier) - steps[-1] and not (target & steps[-1]) - earlier:
                    return None
            if "where" in target and not steps[-1] & {"home","locat","live","reside","work","place","destination","city"}:
                return None
            return current
        if len(possible) != 1:
            return None
        following = possible.pop()
        steps.append(cues[current,following])
        current = following


def predict(weights, text):
    if len(text) > 4096 or text.count("?") != 1:
        return None
    # Selecting a raw entity cannot transform its case, spell it out or
    # emit structured output, even when the instruction follows the query.
    if re.search(r"\b(json|xml|letter|letters|uppercase|lowercase|initials|reverse|spell|explain)\b", text, re.I):
        return None
    before, _ = text.split("?")
    words = _WORD.findall(before)
    if len(words) > LIMIT or any(w.isdecimal() or w.casefold() in ("no", "not", "never") for w in words):
        return None
    clauses = [_WORD.findall(s) for s in re.split(r"[.;\n]|,\s*while\b", before) if s.strip()]
    if len(clauses) < 2 or any(not c for c in clauses):
        return None
    *facts, ask = clauses
    # This head selects entities. Polar questions require a different answer type.
    if ask[0].casefold() in {"is","are","was","were","did","do","does","can","has","have","will"}:
        return None
    if any(_tag(weights["edge"], w) for f in facts for w in f):
        return _rank(facts, ask, weights)
    if any(_tag(weights["event"], w) in ("pass", "swap") for f in facts for w in f):
        return _inventory(facts, ask, weights)
    return _link(facts, ask, weights)
