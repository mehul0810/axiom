"""A supervised clause decoder with a small, typed vocabulary of Python operations.

Only identifiers and simple type names are copied from the request. The trusted
functions below serve both as the implementations on bounded test values and
as the source of the expressions inserted into a new function body.
"""
from __future__ import annotations

import ast
import builtins
import copy
import inspect
import itertools
import math
import re
from collections import Counter
from functools import lru_cache

from model.nano18.programs import valid


class Rules:
    # Input type, output type, operation. A second operand is always an integer.
    trim = 'str', 'str', lambda x: x.strip()
    spaces = 'str', 'str', lambda x: ' '.join(x.split())
    compact = 'str', 'str', lambda x: ''.join(x.split())
    letters = 'str', 'str', lambda x: ''.join(c for c in x if c.isalpha())
    digits = 'str', 'str', lambda x: ''.join(c for c in x if c.isdigit())
    initials = 'str', 'str', lambda x: ''.join(w[0] for w in x.split())
    lower = 'str', 'str', lambda x: x.lower()
    upper = 'str', 'str', lambda x: x.upper()
    title = 'str', 'str', lambda x: x.title()
    distinct = 'str', 'str', lambda x: ''.join(dict.fromkeys(x))
    alphabetize = 'str', 'str', lambda x: ''.join(sorted(x))
    backwards = 'str', 'str', lambda x: x[::-1]
    palindrome = 'str', 'bool', lambda x: x == x[::-1]
    length = 'str', 'int', lambda x: len(x)

    evens = 'list', 'list', lambda x: [v for v in x if v % 2 == 0]
    odds = 'list', 'list', lambda x: [v for v in x if v % 2 != 0]
    positives = 'list', 'list', lambda x: [v for v in x if v > 0]
    negatives = 'list', 'list', lambda x: [v for v in x if v < 0]
    nonzero = 'list', 'list', lambda x: [v for v in x if v != 0]
    above = 'list', 'list', lambda x, k: [v for v in x if v > k]
    below = 'list', 'list', lambda x, k: [v for v in x if v < k]
    unique = 'list', 'list', lambda x: list(dict.fromkeys(x))
    magnitudes = 'list', 'list', lambda x: [abs(v) for v in x]
    squares = 'list', 'list', lambda x: [v ** 2 for v in x]
    doubles = 'list', 'list', lambda x: [2 * v for v in x]
    scale = 'list', 'list', lambda x, k: [v * k for v in x]
    ascending = 'list', 'list', lambda x: sorted(x)
    descending = 'list', 'list', lambda x: sorted(x, reverse=True)
    reverse = 'list', 'list', lambda x: x[::-1]
    count = 'list', 'int', lambda x: len(x)
    total = 'list', 'int', lambda x: sum(x)

    plus = 'int', 'int', lambda x, k: x + k
    times = 'int', 'int', lambda x, k: x * k
    minus = 'int', 'int', lambda x, k: x - k
    increment = 'int', 'int', lambda x: x + 1
    decrement = 'int', 'int', lambda x: x - 1
    absolute = 'int', 'int', lambda x: abs(x)
    negate = 'int', 'int', lambda x: -x
    square = 'int', 'int', lambda x: x ** 2
    double = 'int', 'int', lambda x: x * 2
    triple = 'int', 'int', lambda x: x * 3
    half = 'int', 'int', lambda x: x // 2
    even = 'int', 'bool', lambda x: x % 2 == 0
    positive = 'int', 'bool', lambda x: x > 0


@lru_cache(maxsize=1)
def _expressions():
    tree = ast.parse(inspect.getsource(Rules)).body[0]
    return {stmt.targets[0].id: stmt.value.elts[2].body for stmt in tree.body}


def rule(label):
    if label not in _expressions():
        raise ValueError('unknown operation')
    return getattr(Rules, label)


def binary(label):
    return rule(label)[2].__code__.co_argcount == 2


def apply(chain, args):
    """Call only authored operations, on small plain values."""
    value = args[0]
    for label in chain:
        value = rule(label)[2](value, *args[1:]) if binary(label) else rule(label)[2](value)
    return value


def render(chain, signature, params):
    """Render each step once. Avoid capture of names in comprehensions or builtins."""
    expressions = [copy.deepcopy(_expressions()[label]) for label in chain]
    taken = set(params) | {signature.split('(')[0]}
    symbols = {n.id for expr in expressions for n in ast.walk(expr) if isinstance(n, ast.Name)}
    aliases, lines = {}, []
    for symbol in ['result', *sorted(symbols - {'x', 'k'})]:
        alias = symbol
        while alias in taken:
            alias = '_' + alias
        taken.add(alias)
        aliases[symbol] = alias
        if alias != symbol and hasattr(builtins, symbol):
            lines.append(f'from builtins import {symbol} as {alias}')
    aliases['x'] = params[0]
    if len(params) == 2:
        aliases['k'] = params[1]
    for i, expr in enumerate(expressions):
        for node in ast.walk(expr):
            if isinstance(node, ast.Name):
                node.id = aliases[node.id]
        prefix = 'return ' if i == len(chain) - 1 else aliases['result'] + ' = '
        lines.append(prefix + ast.unparse(expr))
        aliases['x'] = aliases['result']
    return f'def {signature}:\n    ' + '\n    '.join(lines)


# Fit multiple prototypes per operation so that synonyms need not share words.
# Only local clause features are stored, never a complete prompt or chain.
_FRAME = set("""
    a an the this that its it them of to for from in as by is be are if
    return returns returning give get find compute calculate check whether
    input supplied output result resulting remaining take takes value values
    number numbers integer integers text string list items entries elements
    each every all only characters character new please
""".split())


def _terms(clause):
    words = re.findall(r'[a-z]+|[0-9]+', clause.lower())
    return tuple(w for w in words if w not in _FRAME)


def _features(terms):
    return set(terms) | {' '.join(pair) for pair in zip(terms, terms[1:])}


def fit(examples):
    """Inverse document frequencies and a supervised prototype index."""
    patterns = sorted({(label, _terms(clause)) for label, clause in examples})
    counts = Counter()
    index = {}
    for i, (label, terms) in enumerate(patterns):
        if not terms or label not in _expressions():
            raise ValueError((label, terms))
        for token in sorted(_features(terms)):
            counts[token] += 1
            index.setdefault(token, []).append(i)
    weights = {token: 1 + math.log(len(patterns) / n) for token, n in counts.items()}
    sizes = [sum(weights[t] for t in sorted(_features(terms))) for _, terms in patterns]
    return {'labels': [label for label, _ in patterns], 'index': index, 'idf': weights, 'sizes': sizes}


def _rank(weights, clause):
    clause = re.sub(r'\b(add|subtract) 1\b', r'\1 one', clause, flags=re.I)
    terms = _terms(clause)
    if not terms or any(t not in weights['idf'] for t in terms):
        return []
    shared = Counter()
    size = 0.
    for token in sorted(_features(terms)):
        weight = weights['idf'].get(token, 1.)
        size += weight
        for i in weights['index'].get(token, ()):
            shared[i] += weight
    scores = {}
    for i, value in shared.items():
        label = weights['labels'][i]
        score = value / math.sqrt(size * weights['sizes'][i])
        if label in _expressions() and score >= .72:
            scores[label] = max(score, scores.get(label, 0.))
    return sorted(scores.items(), key=lambda pair: -pair[1])[:6]


_NAME = r'[A-Za-z_]\w{0,63}'
_ARG = rf'{_NAME}(?:[ \t]*:[ \t]*(?:int|str|list(?:\[int\])?))?'
_HEADER = re.compile(
    rf'(?P<signature>(?P<name>{_NAME})\((?P<args>{_ARG}(?:,[ \t]*{_ARG})?)\)'
    r'(?:[ \t]*->[ \t]*(?P<out>str|int|bool|list(?:\[int\])?))?)'
)
_TYPE = {'an integer': 'int', 'a string': 'str', 'a list of integers': 'list'}
_SPLIT = re.compile(r'\s*(?:[,.;]\s*)?\b(?:and then|then|after that|next)\b[, ]*', re.I)


def _literal(node):
    """Accept a deliberately tiny subset of literal examples, without evaluation."""
    if isinstance(node, ast.Constant):
        x = node.value
        if type(x) is bool or type(x) is int and abs(x) <= 10**12 or type(x) is str and len(x) <= 128:
            return x
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
        x = _literal(node.operand)
        if type(x) is int:
            return -x
    if isinstance(node, ast.List) and len(node.elts) <= 32 and not any(isinstance(n, ast.List) for n in node.elts):
        values = [_literal(n) for n in node.elts]
        if all(type(x) is int for x in values):
            return values
    raise ValueError('unsupported literal')


def _examples(lines, name, arity):
    """Read simple assertions and doctests only. Never run the submitted calls."""
    samples = []
    while lines:
        line = lines.pop(0)
        if line.startswith('>>> ') and lines:
            line = line[4:] + ' == ' + lines.pop(0)
        expr = ast.parse(line.removeprefix('assert '), mode='eval').body
        if not isinstance(expr, ast.Compare) or len(expr.ops) != 1 or not isinstance(expr.ops[0], ast.Eq):
            raise ValueError
        call = expr.left
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == name
                and len(call.args) == arity and not call.keywords):
            raise ValueError
        samples.append((tuple(_literal(arg) for arg in call.args), _literal(expr.comparators[0])))
    return samples


def predict(weights, text):
    """Abstain unless a full signature and two or three confident typed steps agree."""
    if not weights or not isinstance(text, str) or len(text) > 2048:
        return None
    match = _HEADER.search(text)
    if not match or not valid(match['name']):
        return None
    prefix = text[:match.start()].lower().strip(' \n`')
    if not re.fullmatch(r'(?:please )?(?:def|(?:write|create|implement|complete|define)(?: a| the)?(?: python)?(?: function)?(?: named| called)?)', prefix):
        return None
    args = [arg.strip().split(':', 1) for arg in match['args'].split(',')]
    params = [arg[0].strip() for arg in args]
    if len(set(params)) != len(params) or not all(map(valid, params)):
        return None
    if len(args) == 2 and len(args[1]) == 2 and args[1][1].strip() != 'int':
        return None
    tail = text[match.end():].strip(' \n`:.-').replace('"""', '').replace("'''", '')
    lines = [line.strip() for line in tail.splitlines() if line.strip()]
    if not lines or len(lines) > 9:
        return None
    try:
        samples = _examples(lines[1:], match['name'], len(args))
    except (SyntaxError, ValueError, RecursionError, OverflowError):
        return None
    description = re.sub(r'^(?:in python|that|which)\b[:,. ]*', '', lines[0], flags=re.I)
    given = re.match(r'(?:given|for|on) (an integer|a string|a list of integers)[,:] *', description, re.I)
    hints = {args[0][1].strip().split('[')[0]} if len(args[0]) == 2 else set()
    if given:
        hints.add(_TYPE[given[1].lower()])
        description = description[given.end():]
    for values, _ in samples:
        hints.add(type(values[0]).__name__)
        if len(args) == 2 and type(values[1]) is not int:
            return None
    if len(hints) > 1 or not re.fullmatch(r"[a-zA-Z_0-9, .;\-]+", description):
        return None
    if re.search(r'\bif\b', description, re.I):
        return None
    if len(params) == 2:
        description, uses = re.subn(rf'\b{params[1]}\b', 'operand', description)
        if uses != 1:
            return None
    clauses = _SPLIT.split(description.strip(' .'))
    if len(clauses) == 1:
        clauses = re.split(r'\s+and\s+', clauses[0], flags=re.I)
    if not 2 <= len(clauses) <= 3:
        return None
    if len(params[0]) == 1:
        clauses[0] = re.sub(rf'\b{params[0]}\b', 'it', clauses[0])
    if re.search(r'\bsubtract\b.*\bfrom operand\b', description, re.I):
        return None
    if re.search(r'\blist\b', clauses[0], re.I):
        hints.add('list')
    if re.search(r'\bstring\b', clauses[0], re.I):
        hints.add('str')
    if len(hints) > 1:
        return None
    candidates = []
    for steps in itertools.product(*(_rank(weights, clause) for clause in clauses)):
        chain = tuple(label for label, _ in steps)
        if sum(map(binary, chain)) != len(params) - 1 or any(
                binary(label) != ('operand' in _terms(clause)) for label, clause in zip(chain, clauses)):
            continue
        if hints and rule(chain[0])[0] not in hints:
            continue
        if match['out'] and rule(chain[-1])[1] != match['out'].split('[')[0]:
            continue
        if any(rule(a)[1] != rule(b)[0] for a, b in zip(chain, chain[1:])):
            continue
        if any(type(actual := apply(chain, values)) is not type(expected) or actual != expected
               for values, expected in samples):
            continue
        candidates.append((sum(score for _, score in steps), chain))
    candidates.sort(reverse=True)
    if not candidates or len(candidates) > 1 and candidates[0][0] - candidates[1][0] < .09:
        return None
    return render(candidates[0][1], match['signature'], params)
