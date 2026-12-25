"""Bounded ordering constraints and position-based list operations."""
from dataclasses import dataclass
from graphlib import TopologicalSorter
from itertools import permutations
import re


POSITIONS = "first second third fourth fifth sixth seventh".split()
POSITION = "(?:" + "|".join(POSITIONS) + "|last)"


def index(word):
    return -1 if word == "last" else POSITIONS.index(word)


@dataclass(frozen=True)
class Constraint:
    left: str
    relation: str
    right: str
    distance: int = 0

    def accepts(self, order):
        a = order.index(self.left)
        if self.relation == "at":
            return order[index(self.right)] == self.left
        if self.relation == "inside":
            return 0 < a < len(order) - 1
        gap = order.index(self.right) - a
        if self.relation == "apart":
            return abs(gap) == self.distance
        return gap == self.distance if self.distance else gap > 0


def _assert_order(condition):
    if not condition:
        raise ValueError("No unique order.")


def ordered(edges):
    """Decline partial orders with more than one valid linear extension."""
    _assert_order(0 < len(edges) <= 64)
    graph = TopologicalSorter()
    for left, right in edges:
        graph.add(right, left)
    graph.prepare()
    result = []
    while graph.is_active():
        ready = graph.get_ready()
        _assert_order(len(ready) == 1)
        result.append(ready[0])
        graph.done(ready[0])
    _assert_order(all(result.index(a) < result.index(b) for a, b in edges))
    return result


def unique_order(labels, constraints):
    """Only return a full order if all parsed constraints have one joint solution."""
    if constraints and all(c.relation == "before" and not c.distance for c in constraints):
        try:
            result = ordered([(c.left, c.right) for c in constraints])
        except ValueError:
            return None
        return result if set(result) == labels else None
    if not 2 <= len(labels) <= 7 or not 1 <= len(constraints) <= 24:
        return None
    match = None
    for order in permutations(sorted(labels)):
        if all(c.accepts(order) for c in constraints):
            if match is not None:
                return None
            match = order
    return match


def solve_order(text):
    labels = set(re.findall(r"\b[A-Z]\b", text))
    if not labels:
        labels = set(re.findall(r"\b[a-z]\b", text))
    if not 2 <= len(labels) <= 26:
        return
    rules = []
    query = None
    full = False
    for clause in re.split(r"[.;?!]\s*", text):
        if not clause:
            continue
        if re.match(r"(?i)^(reply|return|give|write|output|list)\b", clause):
            if re.search(r"\b(reverse|descending|right to left|last to first|except|omit)\b", clause, re.I):
                return
            full |= bool(re.search(r"\b(letters|order|sequence|string|arrangement)\b", clause, re.I))
            continue
        if re.match(r"(?i)^(which|who|what)\b", clause):
            pos = re.search(rf"\b({POSITION})\b", clause)
            if pos:
                query = index(pos[1])
            elif re.search(r"\b(order|sequence|arrangement)\b", clause):
                full = True
            else:
                return
            continue
        if not rules and re.search(r"[A-Z],\s*[A-Z]", clause) and not re.search(
                r"\b(before|after|immediately|except|must|not|precedes|follows)\b", clause):
            continue
        distant = re.fullmatch(r"Exactly (one|two|three|\d) \w+ (?:is|are) between ([A-Z]) and ([A-Z])", clause)
        if distant:
            gap = {"one": 1, "two": 2, "three": 3}.get(distant[1]) or int(distant[1])
            rules.append(Constraint(distant[2], "apart", distant[3], gap + 1))
            continue
        subject = None
        for part in re.split(r",\s*(?:and )?| (?:and|but) ", clause):
            head = re.fullmatch(r"([a-zA-Z]) (.+)", part)
            if head:
                subject, part = head.groups()
            if not subject:
                return
            part = re.sub(r"^(?:is|comes|arrives|goes|finishes|runs|stands|sits) ", "", part)
            if re.fullmatch(POSITION, part):
                rules.append(Constraint(subject, "at", part))
                continue
            if part in ("neither first nor last", "not at either end"):
                rules.append(Constraint(subject, "inside", ""))
                continue
            relation = re.fullmatch(
                r"(?:(immediately|directly) )?(?:to the )?(before|after|earlier than|later than|"
                r"left of|right of|above|below|precedes|follows|next to) ([a-zA-Z])", part)
            if not relation:
                return
            adjacent, rel, other = relation.groups()
            if rel == "next to":
                rules.append(Constraint(subject, "apart", other, 1))
                continue
            a, b = subject, other
            if rel in ("after", "later than", "right of", "below", "follows"):
                a, b = b, a
            rules.append(Constraint(a, "before", b, int(bool(adjacent))))
    if query is None and not full:
        return
    order = unique_order(labels, rules)
    if order:
        return (order[query] if query is not None else "".join(order)), "Unique order: " + ", ".join(order) + "."


def transform(text):
    """Apply a short chain of explicit edits. Never return a partially edited list."""
    start = re.fullmatch(r"Start with ([A-Z0-9]+(?:,\s*\d+)*?)\. (.+?)\. (?:Reply|Return|Give|Write) (.+)", text)
    if not start or len(start[1]) > 128:
        return
    source, instructions, output = start.groups()
    numeric = "," in source
    if numeric:
        if not re.fullmatch(r"\d{1,7}(?:,\s*\d{1,7})+", source) or "comma" not in output:
            return
        items = list(map(int, source.split(",")))
    else:
        items = list(source)
    steps = re.split(r"(?:, (?:then )?|\. (?:Then )?| then )(?=[A-Za-z])", instructions)
    if len(steps) > 10 or re.search(r"\b(?:sorted|except|excluding|reverse|separated by)\b", output):
        return
    for step in steps:
        if not step:
            return
        step = step[0].lower() + step[1:]
        step = step.replace("retained letter", "letter")
        select = re.fullmatch(r"keep (?:letters|digits) at positions ([\d, ]+ and \d+) counting from the left", step)
        swap = re.fullmatch(rf"swap the ({POSITION}) and ({POSITION}) (?:letters|digits|items)(?: of the new string)?", step)
        move = re.fullmatch(rf"move (?:its|the) ({POSITION})( two)? (?:letter|digit|item)s? to the (front|end)(?: in their current order)?", step)
        replace = re.fullmatch(r"replace (?:each|every) ([A-Z]) with ([A-Z])", step)
        change = re.fullmatch(rf"replace the ({POSITION}) (?:letter|digit)(?: of the new string)? with ([A-Z0-9])", step)
        delete = re.fullmatch(rf"(?:delete|remove) the ({POSITION}) (?:letter|digit|item)(?: of the new string)?", step)
        remove = re.fullmatch(r"remove the first ([A-Z])(?: from the result)?", step)
        delta = re.fullmatch(r"(add|subtract) (\d{1,6}) (?:to|from) each(?: result| number)?", step)
        append = re.fullmatch(r"append ([A-Z0-9]+)", step)
        if re.fullmatch(r"reverse (?:the|that) (?:string|result|list)", step):
            items.reverse()
        elif select:
            positions = list(map(int, re.findall(r"\d+", select[1])))
            if not all(1 <= pos <= len(items) for pos in positions):
                return
            items = [items[pos - 1] for pos in positions]
        elif swap:
            a, b = index(swap[1]), index(swap[2])
            items[a], items[b] = items[b], items[a]
        elif move:
            at = index(move[1]) % len(items) if move[1] == "last" else index(move[1])
            if move[2] and move[1] == "last":
                at -= 1
            end = at + (2 if move[2] else 1)
            if at < 0 or end > len(items):
                return
            chunk = items[at:end]
            del items[at:end]
            items = chunk + items if move[3] == "front" else items + chunk
        elif replace and not numeric:
            items = [replace[2] if i == replace[1] else i for i in items]
        elif change and not numeric:
            items[index(change[1])] = change[2]
        elif remove:
            items.remove(remove[1])
        elif delete:
            items.pop(index(delete[1]))
        elif delta and numeric:
            shift = int(delta[2]) * (1 if delta[1] == "add" else -1)
            items = [v + shift for v in items]
        elif numeric and step in ("double each number", "double each item"):
            items = [v * 2 for v in items]
        elif numeric and step == "sum consecutive nonoverlapping pairs from the left" and len(items) % 2 == 0:
            items = [a+b for a,b in zip(items[::2], items[1::2])]
        elif numeric and re.fullmatch(r"keep only (even|odd) results(?: in their original order)?", step):
            items = [v for v in items if v % 2 == int("odd" in step)]
        elif re.fullmatch(r"keep only the first occurrence of each (?:letter|digit)(?: in left-to-right order)?", step):
            items = list(dict.fromkeys(items))
        elif append and not numeric:
            items.extend(append[1])
        else:
            return
        if not items or len(items) > 128:
            return
    return ("," if numeric else "").join(map(str, items)), f"Applied {len(steps)} edits in sequence."


def rank_table(text):
    """Filter labelled two-column records and apply a lexicographic sort."""
    table = re.search(r"\((\w+), *(\w+)\) (?:as|values|are) (.+?)\. (.+)", text)
    if not table or "Sort " not in table[4]:
        return
    fields = [table[1].lower(), table[2].lower()]
    rows = {}
    for entry in re.split(r", *(?=[A-Z]\()", table[3]):
        row = re.fullmatch(r"([A-Z])\(([a-z]+|\d{1,6}), *(\d{1,6})\)", entry)
        if not row or row[1] in rows:
            return
        rows[row[1]] = [int(x) if x.isdigit() else x for x in row.groups()[1:]]
    if not 2 <= len(rows) <= 32 or fields[0] == fields[1]:
        return
    filters, order = table[4].lower().split("sort ", 1)
    order, sep, output = order.partition(". ")
    if not sep or re.search(r"\b(?:reverse|except|last \d|first \d)\b", output):
        return
    if filters:
        drop = re.fullmatch(r"remove ([a-z]+) \w+\. ", filters)
        if drop and any(row[0] == drop[1] for row in rows.values()):
            rows = {k: v for k, v in rows.items() if v[0] != drop[1]}
        else:
            if not filters.startswith("keep "):
                return
            from operator import ge, gt, le, lt
            ops = {"at least": ge, "at most": le, "above": gt, "under": lt}
            for clause in re.split(r" and | with ", filters[5:].rstrip(". ")):
                test = re.fullmatch(r"(?:(\w+) )?(at least|at most|above|under) (\d+)(?: (\w+))?", clause)
                if not test:
                    return
                field = test[4] or test[1]
                if field not in fields:
                    return
                idx = fields.index(field)
                if any(type(v[idx]) != int for v in rows.values()):
                    return
                rows = {k:v for k,v in rows.items() if ops[test[2]](v[idx], int(test[3]))}
    if not rows:
        return
    by_label = order.endswith(", breaking ties by letter a to z")
    order = order.removeprefix("by ").removesuffix(", breaking ties by letter a to z")
    keys = []
    for key in order.split(", then "):
        key = key.removesuffix(" first")
        direction = re.fullmatch(r"(lowest|highest|most|least|shortest|longest|increasing|decreasing)(?: (\w+))?", key)
        suffix = re.fullmatch(r"(\w+(?: \w+)?) (ascending|descending)", key)
        if direction:
            field = direction[2]
            descending = direction[1] in ("highest", "most", "longest", "decreasing")
            if direction[1] in ("shortest", "longest") and field in (None, "duration"):
                options = set(fields) & {"length", "minutes", "duration"}
                if len(options) != 1:
                    return
                field = options.pop()
        elif suffix:
            field = suffix[1]
            descending = suffix[2] == "descending"
        else:
            return
        if not field:
            return
        if field in fields:
            column = [v[fields.index(field)] for v in rows.values()]
        elif field.startswith("total ") and all(type(v[0]) == int for v in rows.values()):
            column = [sum(v) for v in rows.values()]
        else:
            return
        if any(type(n) != int for n in column):
            return
        keys.append([-n if descending else n for n in column])
    scores = dict(zip(rows, zip(*keys)))
    if not by_label and len(set(scores.values())) < len(scores):
        return
    labels = sorted(rows, key=lambda k: (scores[k], k))
    query = re.search(rf"which \w+ is ({POSITION})\?", output)
    if not query and "letters" not in output:
        return
    return (labels[index(query[1])] if query else "".join(labels)), f"Sorted {len(labels)} records by {order}."
