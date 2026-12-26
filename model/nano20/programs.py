"""Fit a clause vocabulary and compose typed programs with literal example checks.

Only trusted local operations run. Even a syntactically valid Python body
submitted by a caller is never compiled or invoked.
"""
from __future__ import annotations

import ast
import builtins
import copy
import inspect
import itertools
import re
from collections import defaultdict
from functools import lru_cache

from model.nano19 import composer as prior


class Operations:
    # Input, output, optional second input, trusted implementation.
    words = 'str', 'str', None, lambda x: ' '.join(x.split()[::-1])
    alnum = 'str', 'str', None, lambda x: ''.join(c for c in x if c.isalnum())
    no_digits = 'str', 'str', None, lambda x: ''.join(c for c in x if not c.isdigit())
    no_spaces = 'str', 'str', None, lambda x: x.replace(' ', '')
    casefold = 'str', 'str', None, lambda x: x.casefold()
    swapcase = 'str', 'str', None, lambda x: x.swapcase()
    contains = 'str', 'bool', 'str', lambda x, k: k in x
    prefix = 'str', 'bool', 'str', lambda x, k: x.startswith(k)
    suffix = 'str', 'bool', 'str', lambda x, k: x.endswith(k)
    occurrences = 'str', 'int', 'str', lambda x, k: x.count(k)
    remove = 'str', 'str', 'str', lambda x, k: x.replace(k, '')
    word_count = 'str', 'int', None, lambda x: len(x.split())
    nonnegative = 'list', 'list', None, lambda x: [v for v in x if v >= 0]
    nonpositive = 'list', 'list', None, lambda x: [v for v in x if v <= 0]
    at_least = 'list', 'list', 'int', lambda x, k: [v for v in x if v >= k]
    at_most = 'list', 'list', 'int', lambda x, k: [v for v in x if v <= k]
    exclude = 'list', 'list', 'int', lambda x, k: [v for v in x if v != k]
    offset = 'list', 'list', 'int', lambda x, k: [v + k for v in x]
    left = 'list', 'list', 'int', lambda x, k: x[k % len(x):] + x[:k % len(x)] if x else []
    right = 'list', 'list', 'int', lambda x, k: x[-k % len(x):] + x[:-k % len(x)] if x else []
    common = 'list', 'list', 'list', lambda x, k: [v for v in x if v in k]
    without = 'list', 'list', 'list', lambda x, k: [v for v in x if v not in k]
    concat = 'list', 'list', 'list', lambda x, k: x + k
    cubes = 'list', 'list', None, lambda x: [v ** 3 for v in x]
    cube = 'int', 'int', None, lambda x: x ** 3
    odd = 'int', 'bool', None, lambda x: x % 2 != 0
    negative = 'int', 'bool', None, lambda x: x < 0
    from_second = 'int', 'int', 'int', lambda x, k: k - x
    larger = 'int', 'int', 'int', lambda x, k: max(x, k)
    smaller = 'int', 'int', 'int', lambda x, k: min(x, k)


@lru_cache(maxsize=1)
def rules():
    table = {key: (*prior.rule(key)[:2], 'int' if prior.binary(key) else None,
                   prior.rule(key)[2], expr) for key, expr in prior._expressions().items()}
    for stmt in ast.parse(inspect.getsource(Operations)).body[0].body:
        key = stmt.targets[0].id
        table[key] = (*getattr(Operations, key), stmt.value.elts[-1].body)
    return table


def types(chain):
    """Enforce every transition, including repeated uses of the second input."""
    first = current = rules()[chain[0]][0]
    second = None
    for label in chain:
        source, target, extra = rules()[label][:3]
        if source != current or extra and second and extra != second:
            return None
        current, second = target, extra or second
    return first, second, current


def apply(chain, args):
    value = args[0]
    for label in chain:
        _, _, second, operation, _ = rules()[label]
        value = operation(value, args[1]) if second else operation(value)
    return value


def render(chain, signature, params):
    """Rename comprehension locals and shadowed builtins before substitution."""
    expressions = [copy.deepcopy(rules()[label][-1]) for label in chain]
    taken = {*params, signature.split('(')[0].strip()}
    names = {n.id for expr in expressions for n in ast.walk(expr) if isinstance(n, ast.Name)}
    aliases = dict(zip(('x', 'k'), params))
    lines = []
    for symbol in sorted((names - {'x', 'k'}) | {'result'}):
        alias = symbol
        while alias in taken:
            alias = '_' + alias
        taken.add(alias)
        aliases[symbol] = alias
        if alias != symbol and hasattr(builtins, symbol):
            lines.append(f'from builtins import {symbol} as {alias}')
    for i, expr in enumerate(expressions):
        for node in ast.walk(expr):
            if isinstance(node, ast.Name):
                node.id = aliases[node.id]
        prefix = 'return ' if i == len(chain) - 1 else aliases['result'] + ' = '
        lines.append(prefix + ast.unparse(expr))
        aliases['x'] = aliases['result']
    return f'def {signature}:\n    ' + '\n    '.join(lines)


# Keep directional words, comparison boundaries, signs, negations, and
# quantifiers. Unknown content words must never silently disappear.
_VERBS = ('return give take make strip trim remove drop discard delete retain keep filter '
          'reverse add double triple multiply subtract square cube count sum sort arrange '
          'deduplicate lowercase uppercase convert capitalize compute normalize collapse '
          'check test get apply find join extract rotate increase decrease').split()
_FORMS = {word + 's': word for word in _VERBS}
_FORMS.update({word.rstrip('e') + 'ing': word for word in _VERBS})
_FORMS.update({'multiplies': 'multiply', 'summing': 'sum', 'dropping': 'drop',
               'stripping': 'strip', 'trimming': 'trim', 'firstly': 'first',
               'items': 'values', 'elements': 'values', 'entries': 'values',
               'numbers': 'values', 'integers': 'values', 'item': 'value', 'element': 'value',
               'number': 'value', 'integer': 'value', 'entry': 'value', 'every': 'each',
               '1': 'one', '2': 'two', '3': 'three', '0': 'zero'})
_FRAME = set('a an the this its their them that new resulting remaining input supplied please '
             'return compute get find give calculate output final transformed original'.split())


def key(phrase):
    words = [_FORMS.get(word, word) for word in phrase.lower().split()]
    return ' '.join(w for w in words if w not in _FRAME)


def fit(clauses, chains):
    vocab = defaultdict(set)
    for label, phrase in clauses:
        if not key(phrase) or label not in rules():
            raise ValueError((label, phrase))
        vocab[key(phrase)].add(label)
    # A bounded prior over observed programs is used ONLY for example-only
    # requests. Language-guided composition can produce entirely new chains.
    return {'lexicon': {k: sorted(v) for k, v in sorted(vocab.items())},
            'programs': [list(c) for c in sorted(set(chains))]}


_NAME = r'[A-Za-z_][A-Za-z_0-9]{0,63}'
_TYPE = r'(?:int|str|list(?:\[int\])?)'
_ARG = rf'{_NAME}(?:[ \t]*:[ \t]*{_TYPE})?'
_HEADER = re.compile(rf'\b(?P<name>{_NAME})[ \t]*\([ \t]*(?P<args>{_ARG}(?:,[ \t]*{_ARG})?)'
                     rf'[ \t]*\)(?:[ \t]*->[ \t]*(?P<out>{_TYPE}|bool)(?![\w\[]))?')
_PREFIX = re.compile(r'(?:(?:can|could|would) you )?(?:please )?'
                     r'(?:(?:write|create|implement|complete|define|finish|provide|build|fill in|return|generate)'
                     r'(?: (?:only|a|the|this|following|in|python|function|code|for|with|named|called|'
                     r'signature|implementation|body|of|using|given|below|full|complete|me))*[.:]? ?)?'
                     r'(?:def)?', re.I)
_GIVEN = {'a string': 'str', 'an integer': 'int', 'a list of integers': 'list',
          'a list': 'list', 'a list of numbers': 'list', 'an integer list': 'list',
          'a boolean': 'bool', 'a number': 'int'}
_KIND = '|'.join(sorted(_GIVEN, key=len, reverse=True))
_EXAMPLE = re.compile(rf'(?:>>>|\bassert\s+|\b{_NAME}\([^()\n]*\)\s*(?:==|=>|->(?!\s*(?:{_TYPE}|bool)\b)))')
_NEXT = re.compile(r'\s*(?:[,.;]\s*)?\b(?:and then|then|after that|next|finally|lastly|'
                   r'followed by|and finally|and next)\b[, ]*|\s*[,.;]\s*')


def _read(text):
    """Parse the signature separately from calls, retaining every visible test."""
    text = re.sub(r'(?m)^\s*```(?:python|py)?\s*$', '', text.strip())
    text = text.replace('"""', '').replace("'''", '').replace('`', '')
    text = re.sub(r'(?m)^\s*#\s*', '', text)
    text = re.sub(r'(?im)^\s*(?:pass|\.\.\.|(?:python )?code only\.?|return only (?:the )?(?:python )?code\.?)\s*$', '', text)
    marker = _EXAMPLE.search(text)
    raw = text[marker.start():] if marker else ''
    plain = text[:marker.start()] if marker else text
    plain = re.sub(r'(?i)\b(?:for example|examples?|tests?|doctests?)\s*:?\s*$', '', plain)
    match = _HEADER.search(plain)
    if not match:
        # For prose plus literal calls, infer the name and arity from the
        # first call. Every other example still has to agree with them.
        intro = re.match(r'(?i)^(?:(?:please|can you|could you) )?(?:write|create|implement|define|build) '
                         r'(?:an? |the )?(?:python )?function(?: (?:named|called) (' + _NAME + r'))?'
                         r'(?: (?:to|that|which) |[.:] ?|$)', plain.strip())
        if not intro or not raw:
            return
        initial = raw.splitlines()[0].removeprefix('>>> ').removeprefix('assert ')
        call = ast.parse(re.split(r'==|=>|->', initial)[0].strip(), mode='eval').body
        if (not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name)
                or not 1 <= len(call.args) <= 2 or intro[1] and intro[1] != call.func.id):
            return
        args = 'x' if len(call.args) == 1 else 'x, k'
        plain = f'Implement {call.func.id}({args}). ' + plain.strip()[intro.end():]
        match = _HEADER.search(plain)
        if not match:
            return
    prefix = ' '.join(plain[:match.start()].split())
    if not _PREFIX.fullmatch(prefix) or not prefix:
        return
    parts = [arg.strip().split(':') for arg in match['args'].split(',')]
    params = [p[0].strip() for p in parts]
    if len(set(params)) != len(params) or not all(map(prior.valid, [match['name'], *params])):
        return
    hints = [p[1].strip().split('[')[0] if len(p) == 2 else None for p in parts]
    if len(hints) == 1:
        hints.append(None)
    hints.append((match['out'] or '').split('[')[0] or None)
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if len(lines) > 12 or any(len(line) > 384 or '#' in line for line in lines):
        return
    lines = [re.sub(r'\)\s*(?:=>|->)\s*', ') == ', line, count=1) if not line.startswith('>>>') else line
             for line in lines]
    tests = prior._examples(lines, match['name'], len(params))
    if len(tests) > 6:
        return
    for values, expected in tests:
        for i, value in [*enumerate(values), (2, expected)]:
            kind = type(value).__name__
            if hints[i] and kind != hints[i]:
                return
            hints[i] = kind
    desc = ' '.join(plain[match.end():].strip(' \n\t:.,?').split())
    desc = re.sub(r'^(?:in python\b[.,:]? ?)?(?:(?:that|which|it should|should|to) )?', '', desc, flags=re.I)
    given = re.match(rf'(?:given|for|on|takes?) ({_KIND})\b(?:[,.:] ?| and )', desc, re.I)
    end = re.search(rf'(?:[.,;] | and )return (?:the |a |an )?(?:new |resulting |final |modified |filtered )?'
                    r'(result|string|list|integer|boolean|number|list of integers|value)$', desc, re.I)
    for index, hint in ((0, given), (2, end)):
        if hint:
            word = hint[1].lower()
            kind = _GIVEN.get(word) or _GIVEN.get('a ' + word) or _GIVEN.get('an ' + word)
            if kind and hints[index] and kind != hints[index]:
                return
            hints[index] = kind or hints[index]
    desc = desc[given.end() if given else 0:end.start() if end else None]
    if not re.fullmatch(r'[A-Za-z0-9_ ,.;-]*', desc) or len(desc.split()) > 96:
        return
    if len(params) == 2:
        desc = re.sub(rf'\b{params[1]}\b', 'operand', desc)
    if params[0] not in _VERBS and params[0] not in ('value', 'values', 'number', 'numbers', 'list', 'string', 'text', 'items', 'entries'):
        desc = re.sub(rf'\b{params[0]}\b', 'it', desc)
    return match[0], params, hints, desc.lower().strip(), tests


def _clauses(desc):
    desc = re.sub(r'^(?:first|start by|begin by)[, ]+', '', desc)
    desc = re.sub(r'\b(?:and )?(?:afterwards|afterward|subsequently)\b', 'then', desc)
    desc = re.sub(r'\b(?:the )?(?:resulting|remaining|new) (?:string|text)\b', 'string', desc)
    desc = re.sub(r'\b(?:leading and trailing|at (?:the )?(?:beginning|start) and (?:the )?end|'
                  r'from (?:the )?(?:beginning|start) and (?:the )?end)\b', 'both ends', desc)
    desc = re.sub(r'\b(?:white space|white-space)\b', 'whitespace', desc)
    desc = re.sub(r'\b(?:lower|upper) case\b', lambda m: m[0].replace(' ', ''), desc)
    desc = re.sub(r'\bof (?:the )?(?:string|text|list)\b$', '', desc)
    desc = re.sub(r'\bof (?:the )?(?:string|text|list)\b(?=[,.;]| and | then )', '', desc)
    desc = re.sub(r'\b(?:non[- ]negative|non[- ]positive|non[- ]zero)\b', lambda m: m[0][:3] + m[0][4:], desc)
    desc = desc.replace('greater than or equal to', 'at least').replace('less than or equal to', 'at most')
    parts = _NEXT.split(desc)
    if len(parts) == 1 and ' after ' in desc:
        parts = parts[0].split(' after ')[::-1]
    if len(parts) == 1 and ' before ' in desc:
        parts = parts[0].split(' before ')
    return [part.strip() for part in parts]


def _options(vocab, part, depth=0):
    """Handle conjunctions only after trying the complete phrase."""
    if depth >= 4:
        return []
    if key(part) in vocab:
        return [(label,) for label in vocab[key(part)]]
    # Parse prefix reductions inside-out, e.g. sum of squares of odd values.
    reduction = re.fullmatch(r'(?:(?:return|compute|calculate|find)s? )?(?:the )?'
                             r'(sum|count|number|length|squares|cubes)(?: of)? (.+)', part)
    if reduction:
        head, tail = reduction.groups()
        reducer = {'number': 'return the length', 'count': 'return the length', 'sum': 'sum them',
                   'length': 'return the length', 'squares': 'square every element',
                   'cubes': 'cube each item'}[head]
        inner = re.sub(r'^(?:the |all )+', '', tail)
        if re.fullmatch(r'(?:even|odd|positive|negative|nonnegative|nonpositive|nonzero) (?:values|numbers|integers|items|elements)', inner):
            inner = 'keep only ' + inner
        if inner in ('digits', 'letters'):
            inner = 'keep only ' + inner
        if inner != part:
            choices = [(*ops, label) for ops in _options(vocab, inner, depth + 1)
                       for label in vocab.get(key(reducer), ()) if len(ops) < 4]
            if choices:
                return choices
    parts = part.split(' and ')
    if not 2 <= len(parts) <= 4:
        return []
    return list(itertools.islice(itertools.product(*(vocab.get(key(p), ()) for p in parts)), 16))


def predict(weights, text):
    if not weights or not isinstance(text, str) or len(text) > 2048 or '(' not in text:
        return None
    try:
        parsed = _read(text)
    except (ValueError, SyntaxError, OverflowError, RecursionError, UnicodeError):
        return None
    if not parsed:
        return None
    signature, params, hints, desc, tests = parsed
    if desc:
        parts = _clauses(desc)
        if not 1 <= len(parts) <= 4:
            return None
        options = [_options(weights['lexicon'], p) for p in parts]
        if any(not choices for choices in options):
            return None
        chains = (sum(segments, ()) for segments in itertools.islice(itertools.product(*options), 64))
    elif len({repr(values) for values, _ in tests}) >= 3:
        chains = weights['programs'][:2048]
    else:
        return None
    result = None
    for chain in chains:
        if len(chain) > 4:
            continue
        shape = types(chain)
        if not shape or bool(shape[1]) != (len(params) == 2) or any(
                hint and hint != kind for kind, hint in zip(shape, hints)):
            continue
        if any(type(actual := apply(chain, values)) is not type(expected) or actual != expected
               for values, expected in tests):
            continue
        code = render(chain, signature, params)
        if result is not None and code != result:
            return None
        result = code
    return result
