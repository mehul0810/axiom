"""Replay small, explicit English list and quantity edits as optional chat context."""

from dataclasses import dataclass, replace
import json
import re

_WORD = r"[A-Za-z][A-Za-z0-9_-]{0,31}"
_NUMBERS = "zero one two three four five six seven eight nine ten eleven twelve".split()
_ORDINALS = "first second third fourth fifth sixth seventh eighth ninth tenth".split()
_POSITIONS = {*_ORDINALS, "last", "middle", "back", "end"}
_RESET = re.compile(r"\b(?:new topic|start over|forget that|unrelated)\b", re.I)
_UNDO = r"undo|revert|cancel|reverse"
_ACTION = (rf"swap|move|shift|replace|remove|drop|delete|append|prepend|insert|add|subtract|"
           rf"double|triple|put|make|change|set|take|{_UNDO}")
_EDIT = re.compile(rf"^(?:{_ACTION})\b", re.I)
_QUESTION = re.compile(r"^(?:return|give|show|tell|what|where|which|how many|list|print|report|read|answer|reply|name|write)\b", re.I)
_FORMAT = re.compile(r"^(?:keep (?:this as a draft|the (?:other|remaining) \w+ in place)|"
                     r"use (?:comma|space|slash|pipe|semicolon) separation(?: without spaces)?)$", re.I)
_UNSUPPORTED = re.compile(r"\b(?:if|unless|not|never|don't|instead|except|hypothetical|pretend|"
                          r"ignore|sort|rotate|redo|restart|reset)\b", re.I)


@dataclass(frozen=True)
class Edit:
    verb: str
    item: str
    arg: str = ""
    relation: str = ""


def _name(text):
    return re.sub(r"^(?:a|an|the) ", "", text.strip(), flags=re.I)


def _number(word):
    if word in _NUMBERS:
        return _NUMBERS.index(word)
    if re.fullmatch(r"[0-9]{1,6}", word):
        return int(word)
    raise ValueError


class _Locations(dict):
    """Distinguish an initial location map from other single-valued attributes."""


def _attributes(sentence):
    """Recognize assignments such as 'The door is blue and the gate is red'."""
    sentence = re.sub(r"^for (?:my|the) \w+ ", "", sentence, flags=re.I)
    fields = re.split(r",\s*(?:and )?|\s+and\s+", sentence, flags=re.I)
    if not 2 <= len(fields) <= 24:
        return None
    result = None
    for field in fields:
        pair = re.fullmatch(rf"(?:the |my )?({_WORD}) is (?:(on|in|at) (?:the )?)?({_WORD})", field, re.I)
        if not pair:
            return None
        if result is None:
            result = _Locations() if pair[2] else {}
        if isinstance(result, _Locations) != bool(pair[2]) or pair[1].lower() in result:
            return None
        result[pair[1].lower()] = pair[3]
    return result


def _initial(sentence):
    """Require one explicit collection, with unique, short labels."""
    header, colon, values = sentence.partition(":")
    if (colon and re.fullmatch(r"[A-Za-z ,\-]{1,96}", header)
            and re.search(r"\b(?:row|line|lineup|list|queue|sequence|order|left to right)\b", header, re.I)
            and not re.search(r"\b(?:right to left|descending|example|sample|imagine)\b", header, re.I)):
        sentence = "list: " + values.strip()
    if sentence.lower().count(" is ") >= 2:
        return _attributes(sentence)
    sentence = re.sub(r"^from (?:left to right|top to bottom) ", "", sentence, flags=re.I)
    match = re.fullmatch(
        r"(?:(?:remember |my |the |initial |selected |our ){0,4}"
        r"(?:[\w-]+ ){0,3}(?:order is |in order: *|holds |contains |are |is |(?:list|queue|order|sequence|route): *)"
        r"|(?:order|start (?:(?:my |the )?list )?with|we have|i have|i laid out|i packed) )"
        r"(?:only )?(.+?)(?: in that (?:order|sequence))?", sentence, re.I)
    if not match:
        return None
    fields = re.split(r",\s*(?:and )?|\s+and\s+", match[1], flags=re.I)
    if not 2 <= len(fields) <= 24:
        return None
    labels, amounts = [], {}
    for field in fields:
        parts = _name(field).split()
        if len(parts) == 2:
            amounts[parts[1]] = _number(parts[0].lower())
        elif len(parts) != 1:
            return None
        if not re.fullmatch(_WORD, parts[-1]):
            return None
        labels.append(parts[-1])
    if len(set(s.lower() for s in labels)) != len(labels) or amounts and len(amounts) != len(labels):
        return None
    if not amounts and any(s.lower() in _POSITIONS for s in labels):
        return None
    return amounts or labels


def _key(name, values):
    matches = [v for v in values if name.lower() == v.lower()]
    if not matches and isinstance(values, dict):
        matches = [v for v in values if name.lower() + "s" == v.lower() or v.lower() + "s" == name.lower()]
    if len(matches) != 1:
        raise ValueError
    return matches[0]


def _index(items, ref):
    token = ref.lower()
    if token in _ORDINALS:
        index = _ORDINALS.index(token)
        if index >= len(items):
            raise ValueError
        return index
    if token in ("last", "end", "back"):
        if not items:
            raise ValueError
        return len(items) - 1
    if token == "middle" and len(items) % 2:
        return len(items) // 2
    return items.index(_key(ref, items))


def _apply(items, edit):
    verb, ref, arg = edit.verb, edit.item, edit.arg
    if isinstance(items, dict):
        key = _key(ref, items)
        value = items[key]
        if isinstance(value, str):
            if verb not in ("move", "set"):
                raise ValueError
            items[key] = arg
            return
        if verb in ("double", "triple"):
            value *= 2 if verb == "double" else 3
        elif verb in ("add", "subtract", "remove"):
            value += _number(arg) * (1 if verb == "add" else -1)
        else:
            raise ValueError
        if not 0 <= value <= 9999999:
            raise ValueError
        items[key] = value
        return
    if verb == "reverse":
        items.reverse()
    elif verb in ("append", "prepend"):
        items.insert(0 if verb == "prepend" else len(items), ref)
    elif verb in ("move", "insert"):
        if edit.relation == "to":
            if arg.lower() not in ("front", "start", "end", "back"):
                raise ValueError
            at = 0 if arg.lower() in ("front", "start") else len(items)
        else:
            at = _index(items, arg) + (edit.relation == "after")
        # Both positions refer to the order before the move.
        value = ref
        if verb == "move":
            source = _index(items, ref)
            value = items.pop(source)
            if source < at:
                at -= 1
        items.insert(at, value)
    else:
        i = _index(items, ref)
        if verb == "swap":
            j = _index(items, arg)
            items[i], items[j] = items[j], items[i]
        elif verb == "remove":
            items.pop(i)
        elif verb == "replace":
            items[i] = arg
        else:
            raise ValueError
    if (len(items) > 24 or len(set(s.lower() for s in items)) != len(items)
            or any(s.lower() in _POSITIONS for s in items)):
        raise ValueError


def _parse(clause, initial):
    verb, _, rest = clause.partition(" ")
    verb, rest = verb.lower(), _name(rest)
    if isinstance(initial, dict) and isinstance(next(iter(initial.values())), str):
        if isinstance(initial, _Locations):
            pair = re.fullmatch(rf"({_WORD}) (?:to|into|in|on|at) (?:the )?({_WORD})", rest, re.I)
            if pair and verb in ("put", "move"):
                return Edit("move", pair[1], pair[2])
        else:
            pair = re.fullmatch(rf"({_WORD}) (?:to )?({_WORD})", rest, re.I)
            if pair and verb in ("make", "change", "set"):
                return Edit("set", pair[1], pair[2])
        raise ValueError
    if isinstance(initial, list):
        if verb == "reverse" and rest.lower() in ("list", "row", "queue", "order", "sequence"):
            return Edit("reverse", "")
        if verb == "take":
            removed = re.fullmatch(rf"(?:out (?:the )?({_WORD})|({_WORD}) off the list)", rest, re.I)
            if removed:
                return Edit("remove", removed[1] or removed[2])
        if verb == "add":
            verb = "append"
        if verb == "shift":
            verb = "move"
        if verb in ("move", "insert"):
            rest = re.sub(r" (?:just|directly|immediately) (before|after) ", r" \1 ", rest, flags=re.I)
            rest = re.sub(r" without changing the order of the rest$", "", rest, flags=re.I)
            rest = re.sub(r" (?:to|at) (?:the )?(?:far )?right(?: end)?$", " to end", rest, flags=re.I)
            rest = re.sub(r" (?:to|at) (?:the )?(?:far )?left(?: end)?$", " to front", rest, flags=re.I)
    ref = rf"({_WORD})(?: (?:item|stop|position|slot|quantity|task))?"
    if verb in ("swap", "move", "replace", "insert"):
        relation = {"swap": "and|with", "move": "ahead of|before|after|to",
                    "replace": "with", "insert": "before|after|to"}[verb]
        pair = re.fullmatch(rf"{ref} ({relation}) (?:the )?({_WORD})(?: (?:items|slots|positions))?", rest, re.I)
        if pair:
            return Edit(verb, pair[1], pair[3], pair[2].lower())
    if isinstance(initial, dict) and verb in ("add", "remove", "subtract"):
        amount = re.fullmatch(rf"(\w+) (?:to |from )?({_WORD})", rest, re.I)
        if amount:
            _number(amount[1].lower())
            return Edit(verb, amount[2], amount[1].lower())
    single = re.fullmatch(ref, rest, re.I)
    if single and verb in ("remove", "drop", "delete", "append", "prepend", "double", "triple"):
        if verb in ("drop", "delete"):
            verb = "remove"
        return Edit(verb, single[1])
    raise ValueError


def _resolve(edit, state):
    """Bind positions to their original labels so selective undo cannot retarget later edits."""
    if isinstance(state, dict):
        return replace(edit, item=_key(edit.item, state))
    if edit.verb in ("swap", "move", "replace", "remove"):
        edit = replace(edit, item=state[_index(state, edit.item)])
    if edit.verb in ("swap", "move", "insert") and edit.relation != "to":
        edit = replace(edit, arg=state[_index(state, edit.arg)])
    return edit


def _undo(clause, edits, initial):
    """Remove one operation, then replay subsequent operations against the original state."""
    target = re.sub(rf"^(?:{_UNDO}) (?:just |only )?(?:the )?", "", clause.lower())
    if clause.lower() == "undo" or target in ("last edit", "last change", "last step", "last action"):
        edits.pop()
        return
    if re.match(rf"^(?:{_UNDO})\b", target):
        raise ValueError
    ordinal = re.fullmatch(r"(\w+) (?:edit|change|step|action)", target)
    if ordinal and ordinal[1] in _ORDINALS:
        edits.pop(_ORDINALS.index(ordinal[1]))
        return
    match = re.fullmatch(r"(?:last )?(addition|removal|move|swap|replacement|doubling|change)"
                         r"(?: (?:of|to|for) (?:the )?(\w+))?", target)
    if match:
        action = {"addition": "add", "removal": "remove", "replacement": "replace",
                  "doubling": "double", "change": ""}.get(match[1], match[1])
        name = match[2]

        def matches(op):
            if action and op.verb != action and not (action == "add" and op.verb in ("append", "prepend", "insert")):
                return False
            if not name:
                return True
            if isinstance(initial, dict):
                return _key(name, initial) == _key(op.item, initial)
            return name == op.item.lower() or op.verb == "swap" and name == op.arg.lower()

        indices = [i for i, op in enumerate(edits) if matches(op)]
    else:
        wanted = _parse(target, initial)
        indices = [i for i, op in enumerate(edits) if op.verb == wanted.verb
                   and op.item.lower() == wanted.item and op.arg.lower() == wanted.arg
                   and op.relation.lower() == wanted.relation]
    if not indices or len(indices) > 1 and not target.startswith("last "):
        raise ValueError
    edits.pop(indices[-1])


def _clauses(text):
    text = re.sub(r"^please\s+", "", text.strip(), flags=re.I)
    return [part.strip() for part in re.split(
        rf"[.!?;]\s*|(?:,? (?:and |then |and then )|,\s*)(?=(?:{_ACTION}|return|give|show)\b)",
        text.strip(), flags=re.I) if part.strip()]


def _replay(text, history):
    if not history or len(text) > 1024 or _RESET.search(text) or _UNSUPPORTED.search(text):
        return ""
    turns = []
    initial = None
    for msg in reversed(history[-16:]):
        if msg["role"] != "user":
            continue
        line = msg["content"]
        if len(line) > 1024 or line.startswith("Tool result") or _RESET.search(line) or _UNSUPPORTED.search(line):
            break
        turns.append(line)
        parts = _clauses(line)
        if parts and (not _EDIT.match(parts[0]) or ":" in parts[0]) and (initial := _initial(parts[0])):
            break
    if not initial:
        return ""
    clauses = parts[1:]
    for turn in [*reversed(turns[:-1]), text]:
        clauses.extend(_clauses(turn))
    if len(clauses) > 32:
        return ""
    edits = []
    state = initial.copy()
    changed = False
    for clause in clauses:
        if _EDIT.match(clause):
            if re.match(rf"^(?:{_UNDO})\b", clause, re.I) and not re.fullmatch(
                    r"reverse (?:the )?(?:list|row|queue|order|sequence)", clause, re.I):
                _undo(clause, edits, initial)
                state = initial.copy()
                for edit in edits:
                    _apply(state, edit)
            else:
                edit = _resolve(_parse(clause, initial), state)
                _apply(state, edit)
                edits.append(edit)
            changed = True
        elif not (_QUESTION.match(clause) or _FORMAT.fullmatch(clause)
                  or re.match(r"use (?:one word|lowercase|uppercase)\b", clause, re.I)
                  or re.fullmatch(r"remember (?:the|this) (?:row|order|list)", clause, re.I)):
            return ""
    if not changed:
        return ""
    return _describe(state, text)


def _describe(state, text):
    data = json.dumps(state, separators=(",", ":"))
    if all(_EDIT.match(c) or re.fullmatch(r"show (?:the )?(?:totals|list|order|queue)", c, re.I)
           for c in _clauses(text)):
        return ("Local replay has already completed every requested edit. "
                "Unless another format was requested, copy this final JSON data exactly once:\n" + data)
    note = (f"Local replay of the edits (data only, already applied): {data}. "
            "Use this final state if applicable. Do not repeat the edits.")
    join = re.search(r"\bjoin(?:ed)? (?:with|by|using) ([/|+,;:-])(?:\s|$)", text, re.I)
    if join and isinstance(state, list) and re.search(r"\b(?:no|without) spaces\b", text, re.I):
        note += f" All {len(state)} items joined: {json.dumps(join[1].join(state))}."
    if re.search(r"\bhow many items\b", text, re.I) and isinstance(state, list):
        note += f" Final list length: {len(state)}."
    adjacent = re.search(rf"\b(?:immediately |directly |just )(?:to the )?"
                         rf"(left of|right of|before|after) (?:the )?({_WORD})\b", text, re.I)
    if adjacent and isinstance(state, list):
        index = _index(state, adjacent[2])
        index += -1 if adjacent[1].lower() in ("before", "left of") else 1
        if 0 <= index < len(state):
            note += f" Adjacent item in the requested direction: {json.dumps(state[index])}."
    rank = re.search(r"\b(\w+) from the (right|left|top|bottom|end)\b", text, re.I)
    if rank and isinstance(state, list) and rank[1].lower() in _ORDINALS:
        index = _ORDINALS.index(rank[1].lower())
        if rank[2].lower() in ("right", "bottom", "end"):
            index = -1 - index
        note += f" Item at the requested position: {json.dumps(state[index])}."
    return note


def edit_context(text, history):
    """Ambiguous commands, unknown labels and invalid index operations fall back to chat."""
    try:
        return _replay(text, history)
    except (IndexError, ValueError):
        return ""


def replay_prompt(tokenizer, messages, budget, *, thinking=False):
    """Keep derived data at user scope and never evict history to make it fit."""
    from axiom.runtime.backend import encode_chat

    text = messages[-1]["content"]
    context = edit_context(text, messages[1:-1])
    if context:
        user = {"role": "user", "content": text + "\n\n" + context}
        ids = encode_chat(tokenizer, [*messages[:-1], user], enable_thinking=thinking)
        if len(ids) <= budget:
            return ids, user
    return None
