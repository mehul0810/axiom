"""Typed call prediction. Parse data only. No API registry, import or invocation."""
from __future__ import annotations

import ast
import keyword
import math
import re
from dataclasses import dataclass
from typing import NamedTuple

_SIGNATURE = re.compile(r"(?<![.\w])([a-zA-Z_]\w*(?:\.[a-zA-Z_]\w*)*)\s*\(([^()]{1,1024})\)")
_TOKEN = re.compile(
    r'''"(?:\\.|[^"\\\n])*" | (?<!\w)'(?:\\.|[^'\\\n])*'(?!\w) | `[^`\n]+` |
    [+-]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?(?![\w-]) |
    \w+(?:[-.'@/:]\w+)* | [^\s]''', re.X)
_TYPES = {"str": "str", "int": "int", "float": "float", "bool": "bool",
          "integer": "int", "number": "float", "string": "str", "boolean": "bool"}
_NUMBERS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
_BOOL = {"true": True, "false": False, "yes": True, "no": False,
         "enabled": True, "disabled": False, "enable": True, "disable": False,
         "on": True, "off": False, "without": False, "with": True}


class Field(NamedTuple):
    name: str
    kind: str
    optional: bool


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    value: object
    style: str


def _schema(text):
    if len(text) > 4096 or "\x00" in text:
        return None
    matches = [m for m in _SIGNATURE.finditer(text) if ":" in m[2]]
    if len(matches) != 1:
        return None
    match = matches[0]
    if any(keyword.iskeyword(part) or part.startswith("__") for part in match[1].split(".")):
        return None
    try:
        module = ast.parse(f"def f({match[2]}): pass")
        if len(module.body) != 1 or not isinstance(module.body[0], ast.FunctionDef):
            return None
        args = module.body[0].args
        if args.vararg or args.kwarg or args.posonlyargs:
            return None
        fields = []
        defaults = [None] * (len(args.args) - len(args.defaults)) + args.defaults + args.kw_defaults
        for arg, default in zip(args.args + args.kwonlyargs, defaults):
            if not arg.annotation or any(field.name == arg.arg for field in fields):
                return None
            kind = ast.unparse(arg.annotation).lower()
            kind = re.sub(r"^(?:typing\.)?optional\[(\w+)\]$|^(\w+) \| none$", r"\1\2", kind)
            if kind not in _TYPES:
                return None
            if default is not None and not isinstance(ast.literal_eval(default), (int, float, str, type(None))):
                return None
            fields.append(Field(arg.arg, _TYPES[kind], default is not None))
    except (SyntaxError, ValueError, TypeError, RecursionError, OverflowError):
        return None
    if not 1 <= len(fields) <= 8:
        return None
    rest = text[:match.start()] + " ; " + text[match.end():]
    tokens = _TOKEN.findall(rest)
    if not 1 <= len(tokens) <= 160:
        return None
    return match[1], fields, tokens


def _words(value):
    parts = re.findall(r"[a-z0-9]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", value).lower())
    return [p[:-1] if len(p) > 3 and p.endswith("s") else p for p in parts]


def _spans(tokens, kind):
    for i, raw in enumerate(tokens):
        quoted = raw[0] in "'\"`" and len(raw) > 1
        word = raw.lower()
        if quoted:
            try:
                value = ast.literal_eval(raw) if raw[0] != "`" else raw[1:-1]
            except (SyntaxError, ValueError):
                continue
            if kind == "str":
                yield Span(i, i + 1, value, "quoted")
            continue
        if kind == "bool" and word in _BOOL:
            yield Span(i, i + 1, _BOOL[word], "preposition" if word in ("with", "without", "on") else "flag")
        if kind in ("int", "float"):
            try:
                number = _NUMBERS.index(word) if word in _NUMBERS else word.replace(",", "")
                value = int(number) if kind == "int" else float(number)
                if math.isfinite(value):
                    yield Span(i, i + 1, value, "written" if word in _NUMBERS else "number")
            except (ValueError, OverflowError):
                pass
        if kind == "str" and raw[0].isalnum():
            yield Span(i, i + 1, raw, "bare")
            if raw[0].isupper() and i:
                for j in range(i + 1, min(len(tokens), i + 5)):
                    if not tokens[j][0].isupper():
                        break
                    yield Span(i, j + 1, " ".join(tokens[i:j+1]), "name")


def _features(field, span, tokens, labels):
    """Lexical role interactions and shared context/shape features for new names."""
    i, j, _, style = span.start, span.end, span.value, span.style
    left = [t.lower() for t in tokens[max(i - 4, 0):i]][::-1] + ["^"] * 4
    right = [t.lower() for t in tokens[j:j+4]] + ["$"] * 4
    parts = _words(field.name)
    features = ["bias", style, field.kind]
    if field.optional:
        features.append("optional")
    for side, context in (("L", left), ("R", right)):
        marker = context[0]
        if marker in (",", ".", ";", "!", "?", "and", "or", "^", "$"):
            features.append(side + ":boundary")
        if marker in ("from", "to", "for", "at", "by", "in", "with", "as", "is", "of", "=", ":"):
            features.append(side + ":" + marker)

        for k, word in enumerate(context[:3]):
            if word in (",", ".", ";", "!", "?", "and", "^", "$"):
                break
            words = _words(word)
            if words == parts or (set(words) & set(parts) and len(words) == 1):
                features.append(side + str(k) + ":label")
                if len(parts) > 1 and parts[0] in words:
                    features.append(side + str(k) + ":head")
            elif set(words).intersection(labels):
                features.append(side + str(k) + ":other")
            if k == 0 and word.isalpha():
                features.extend(side + ":" + part + "/" + word for part in parts)
    if tokens[i][0].isupper():
        features.append("capital")
        if i > 1 and tokens[i-1][0].isupper():
            features.append("partial-left")
        if j < len(tokens) and tokens[j][0].isupper():
            features.append("partial-right")
    if style == "bare":
        if left[0] in (":", "="):
            features.append("assignment")
        if set(_words(tokens[i])).intersection(labels):
            features.append("field-token")
        if not tokens[i].isalpha():
            features.append("structured")
        if tokens[i].lower() in _BOOL or tokens[i].lower() in _NUMBERS or tokens[i][0].isdigit():
            features.append("non-string")
        if tokens[i].lower() in ("a", "the", "for", "and", "as", "to", "by", "at", "of", "is", "in", "from", "it", "i", "do", "can", "could", "would", "you", "me", "use", "call", "have", "set", "please"):
            features.append("stop")
        if i == 0 or left[0] in (";", ".", "!", "?"):
            features.append("initial")
    return features


def _options(fields, tokens):
    labels = {word for field in fields for word in _words(field.name)}
    candidates = {kind: list(_spans(tokens, kind)) for kind in {f.kind for f in fields}}
    for field in fields:
        numeric = field.kind in ("int", "float")
        peers = [f for f in fields if not f.optional and
                 (f.kind in ("int", "float") if numeric else f.kind == field.kind)]
        spans = candidates[field.kind]
        if numeric:
            positions = [s.start for s in candidates.get("float", spans)]
        else:
            positions = [s.start for s in spans if (s.style == "quoted" or
                         (tokens[s.start][0].isupper() and s.start and
                          not tokens[s.start-1][0].isupper() and
                          tokens[s.start-1] not in (".", "?", "!", ";")))]
            positions = sorted(set(positions))
        options = []
        for span in spans:
            features = _features(field, span, tokens, labels)
            if len(peers) == len(positions) and not field.optional and span.start in positions:
                expected = positions[peers.index(field)]
                features.append("same-order" if span.start == expected else "different-order")
            options.append((span, features))
        yield options


def predict(weights: dict, text: str) -> str | None:
    schema = _schema(text)
    if schema is None or not weights:
        return None
    name, fields, tokens = schema
    # Weighted interval assignment. The mask ensures each field occurs at most once.
    ends = [[] for _ in tokens]
    required = 0
    for index, options in enumerate(_options(fields, tokens)):
        if not fields[index].optional:
            required |= 1 << index
        for span, features in options:
            score = sum(weights.get(key, 0.) for key in features)
            # Grounded numbers and quoted strings have unambiguous boundaries.
            # Require stronger evidence for extracting a word out of prose.
            threshold = -2 if span.style == "bare" and (span.start == 0 or not tokens[span.start][0].isupper()) else -10
            if score > (0 if fields[index].optional else threshold):
                ends[span.end-1].append((index, span, score))
    states = [{0: (0., {})}]
    for candidates in ends:
        current = states[-1].copy()
        for index, span, score in candidates:
            bit = 1 << index
            for mask, (old, values) in states[span.start].items():
                if mask & bit:
                    continue
                if old + score > current.get(mask | bit, (float("-inf"),))[0]:
                    current[mask | bit] = old + score, {**values, index: span.value}
        states.append(current)
    best = max((v for k, v in states[-1].items() if k & required == required),
               key=lambda v: v[0], default=None)
    if not best:
        return None
    args = [f"{fields[i].name}={best[1][i]!r}" for i in sorted(best[1])]
    return f"{name}({', '.join(args)})"
