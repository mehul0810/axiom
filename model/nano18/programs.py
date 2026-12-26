"""A supervised, closed-grammar decoder for short Python function requests.

Only parameter and function identifiers are copied. No submitted expression,
annotation, default, import, example or generated source is ever evaluated.
The vocabulary of return expressions is fixed in this module, outside weights.
"""
from __future__ import annotations

import ast
import builtins
import collections
import copy
import inspect
import keyword
import math
import re
import statistics
from functools import lru_cache


class Forms:
    """Trusted productions. Training calls these directly on authored probes.

    Each production is a single expression. Rendering uses the very same AST
    with capture-avoiding substitution and local imports for dependencies.
    """

    add = lambda a, b: a + b
    subtract = lambda a, b: a - b
    multiply = lambda a, b: a * b
    divide = lambda a, b: a / b
    quotient = lambda a, b: a // b
    remainder = lambda a, b: a % b
    power = lambda a, b: a ** b
    distance = lambda a, b: abs(a - b)
    larger = lambda a, b: max(a, b)
    smaller = lambda a, b: min(a, b)
    average_pair = lambda a, b: (a + b) / 2
    gcd = lambda a, b: math.gcd(a, b)
    lcm = lambda a, b: math.lcm(a, b)
    divisible = lambda a, b: b != 0 and a % b == 0
    hypotenuse = lambda a, b: math.hypot(a, b)
    rectangle_perimeter = lambda a, b: 2 * (a + b)
    triangle_area = lambda base, height: base * height / 2
    swap = lambda a, b: (b, a)
    double = lambda n: n * 2
    triple = lambda n: n * 3
    half = lambda n: n / 2
    increment = lambda n: n + 1
    decrement = lambda n: n - 1
    negate = lambda n: -n
    absolute = lambda n: abs(n)
    square = lambda n: n ** 2
    cube = lambda n: n ** 3
    even = lambda n: n % 2 == 0
    odd = lambda n: n % 2 != 0
    positive = lambda n: n > 0
    negative = lambda n: n < 0
    sign = lambda n: (n > 0) - (n < 0)
    leap_year = lambda year: year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
    factorial = lambda n: math.factorial(n)
    triangular = lambda n: n * (n + 1) // 2
    sum_squares = lambda n: n * (n + 1) * (2 * n + 1) // 6
    prime = lambda n: n >= 2 and all(n % i for i in range(2, math.isqrt(n) + 1))
    perfect_square = lambda n: n >= 0 and math.isqrt(n) ** 2 == n
    root = lambda n: math.sqrt(n)
    divisors = lambda n: [i for i in range(1, n + 1) if n % i == 0]
    digit_sum = lambda n: sum(int(c) for c in str(abs(n)))
    digit_count = lambda n: len(str(abs(n)))
    reverse_number = lambda n: int(str(abs(n))[::-1]) * (-1 if n < 0 else 1)
    number_palindrome = lambda n: str(n) == str(n)[::-1]
    binary = lambda n: format(n, 'b')
    octal = lambda n: format(n, 'o')
    hexadecimal = lambda n: format(n, 'x')
    set_bits = lambda n: n.bit_count()
    power_of_two = lambda n: n > 0 and (n & (n - 1)) == 0
    circle_area = lambda r: math.pi * r ** 2
    circumference = lambda r: 2 * math.pi * r
    fahrenheit = lambda c: c * 9 / 5 + 32
    celsius = lambda f: (f - 32) * 5 / 9
    radians = lambda degrees: math.radians(degrees)
    degrees = lambda radians: math.degrees(radians)
    from_binary = lambda text: int(text, 2)
    from_hex = lambda text: int(text, 16)
    parse_int = lambda text: int(text)
    stringify = lambda n: str(n)
    reverse = lambda s: s[::-1]
    length = lambda s: len(s)
    palindrome = lambda s: s == s[::-1]
    upper = lambda s: s.upper()
    lower = lambda s: s.lower()
    title = lambda s: s.title()
    capitalize = lambda s: s.capitalize()
    swap_case = lambda s: s.swapcase()
    trim = lambda s: s.strip()
    collapse_spaces = lambda s: ' '.join(s.split())
    no_whitespace = lambda s: ''.join(s.split())
    no_spaces = lambda s: s.replace(' ', '')
    split_words = lambda s: s.split()
    word_count = lambda s: len(s.split())
    reverse_words = lambda s: ' '.join(s.split()[::-1])
    longest_word = lambda s: max(s.split(), key=len, default='')
    shortest_word = lambda s: min(s.split(), key=len, default='')
    initials = lambda s: ''.join(w[0] for w in s.split())
    vowels = lambda s: sum(c.lower() in 'aeiou' for c in s)
    consonants = lambda s: sum(c.isalpha() and c.lower() not in 'aeiou' for c in s)
    no_vowels = lambda s: ''.join(c for c in s if c.lower() not in 'aeiou')
    digit_chars = lambda s: ''.join(c for c in s if c.isdigit())
    no_digits = lambda s: ''.join(c for c in s if not c.isdigit())
    count_digits = lambda s: sum(c.isdigit() for c in s)
    count_letters = lambda s: sum(c.isalpha() for c in s)
    count_upper = lambda s: sum(c.isupper() for c in s)
    count_lower = lambda s: sum(c.islower() for c in s)
    letters_only = lambda s: s.isalpha()
    digits_only = lambda s: s.isdigit()
    distinct_chars = lambda s: ''.join(dict.fromkeys(s))
    sorted_chars = lambda s: ''.join(sorted(s))
    anagram = lambda a, b: sorted(a) == sorted(b)
    starts = lambda s, prefix: s.startswith(prefix)
    ends = lambda s, suffix: s.endswith(suffix)
    contains = lambda s, item: item in s
    occurrences = lambda s, item: s.count(item)
    first_match = lambda s, item: s.find(item)
    remove = lambda s, item: s.replace(item, '')
    replace = lambda s, old, new: s.replace(old, new)
    sum_list = lambda xs: sum(xs)
    product = lambda xs: math.prod(xs)
    mean = lambda xs: statistics.mean(xs)
    median = lambda xs: statistics.median(xs)
    maximum = lambda xs: max(xs)
    minimum = lambda xs: min(xs)
    min_max = lambda xs: (min(xs), max(xs))
    spread = lambda xs: max(xs) - min(xs)
    second_largest = lambda xs: sorted(set(xs))[-2]
    second_smallest = lambda xs: sorted(set(xs))[1]
    ascending = lambda xs: sorted(xs)
    descending = lambda xs: sorted(xs, reverse=True)
    is_sorted = lambda xs: all(a <= b for a, b in zip(xs, xs[1:]))
    first = lambda xs: xs[0]
    last = lambda xs: xs[-1]
    unique = lambda xs: list(dict.fromkeys(xs))
    unique_count = lambda xs: len(set(xs))
    all_distinct = lambda xs: len(set(xs)) == len(xs)
    has_duplicates = lambda xs: len(set(xs)) != len(xs)
    frequency = lambda xs: dict(collections.Counter(xs))
    evens = lambda xs: [x for x in xs if x % 2 == 0]
    odds = lambda xs: [x for x in xs if x % 2]
    positives = lambda xs: [x for x in xs if x > 0]
    negatives = lambda xs: [x for x in xs if x < 0]
    no_zeros = lambda xs: [x for x in xs if x != 0]
    squares = lambda xs: [x ** 2 for x in xs]
    cubes = lambda xs: [x ** 3 for x in xs]
    doubled = lambda xs: [2 * x for x in xs]
    square_sum = lambda xs: sum(x ** 2 for x in xs)
    even_sum = lambda xs: sum(x for x in xs if x % 2 == 0)
    odd_sum = lambda xs: sum(x for x in xs if x % 2)
    positive_sum = lambda xs: sum(x for x in xs if x > 0)
    even_count = lambda xs: sum(x % 2 == 0 for x in xs)
    odd_count = lambda xs: sum(x % 2 != 0 for x in xs)
    positive_count = lambda xs: sum(x > 0 for x in xs)
    negative_count = lambda xs: sum(x < 0 for x in xs)
    flatten = lambda rows: [x for row in rows for x in row]
    transpose = lambda rows: [list(col) for col in zip(*rows)]
    union = lambda a, b: set(a) | set(b)
    intersection = lambda a, b: set(a) & set(b)
    difference = lambda a, b: set(a) - set(b)
    symmetric_difference = lambda a, b: set(a) ^ set(b)
    disjoint = lambda a, b: set(a).isdisjoint(b)
    subset = lambda a, b: set(a) <= set(b)
    common = lambda a, b: sorted(set(a) & set(b))
    merged = lambda a, b: sorted(a + b)
    dot = lambda a, b: sum(x * y for x, y in zip(a, b))
    pairs = lambda a, b: list(zip(a, b))
    mapping = lambda keys, values: dict(zip(keys, values))
    invert = lambda d: {v: k for k, v in d.items()}
    keys = lambda d: list(d.keys())
    values = lambda d: list(d.values())
    sum_values = lambda d: sum(d.values())
    chunks = lambda xs, n: [xs[i:i + n] for i in range(0, len(xs), n)]
    take = lambda xs, n: xs[:n]
    drop = lambda xs, n: xs[n:]
    rotate_left = lambda xs, n: xs[n % len(xs):] + xs[:n % len(xs)] if xs else xs
    rotate_right = lambda xs, n: xs[-(n % len(xs)):] + xs[:-(n % len(xs))] if xs else xs
    clamp = lambda x, low, high: min(high, max(x, low))
    largest_three = lambda a, b, c: max(a, b, c)
    smallest_three = lambda a, b, c: min(a, b, c)


@lru_cache(maxsize=1)
def forms():
    tree = ast.parse(inspect.getsource(Forms)).body[0]
    return {node.targets[0].id: node.value for node in tree.body
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Lambda)}


def valid(name):
    return bool(re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]{0,63}', name)
                and not keyword.iskeyword(name) and not name.startswith('__'))


def render(label, name, params):
    """Substitute only legal, unambiguous identifiers into a trusted AST."""
    rule = forms()[label]
    original = [arg.arg for arg in rule.args.args]
    params = list(params or original)
    if len(params) != len(original) or len(set(params)) != len(params):
        return None
    if not all(valid(item) for item in [name, *params]):
        return None
    body = copy.deepcopy(rule.body)
    substitutions = dict(zip(original, params))
    taken = {name, *params}
    names = {node.id for node in ast.walk(body) if isinstance(node, ast.Name)}
    imports = []
    for symbol in sorted(names.difference(original)):
        alias = symbol
        while alias in taken:
            alias = '_' + alias
        taken.add(alias)
        substitutions[symbol] = alias
        if symbol in {'math', 'statistics', 'collections'}:
            imports.append('import ' + symbol + (' as ' + alias if alias != symbol else ''))
        elif alias != symbol and hasattr(builtins, symbol):
            imports.append(f'from builtins import {symbol} as {alias}')
    for node in ast.walk(body):
        if isinstance(node, ast.Name):
            node.id = substitutions[node.id]
    lines = [*imports, 'return ' + ast.unparse(body)]
    return f"def {name}({', '.join(params)}):\n    " + '\n    '.join(lines)


_IDENTIFIER = r'[A-Za-z_][A-Za-z0-9_]*'
_CALL = re.compile(rf'\b({_IDENTIFIER})\s*\(([^()\n]{{0,300}})\)')
_NAMED = re.compile(rf'\b(?:called|named|function name\s*[:=])\s*[`\'"]?({_IDENTIFIER})', re.I)
_TASK = re.compile(r'\b(?:python|function|implement|code|def|assert|method|doctest)\b|>>>', re.I)
_OTHER = re.compile(r'\b(?:javascript|typescript|rust|java|golang|ruby|swift|php)\b|c\+\+', re.I)


def _arguments(body):
    """Read only argument positions and kinds. No literal values are needed."""
    if body.count('[') + body.count('{') > 12:
        return None
    for explicit in (True, False):
        try:
            if explicit:
                node = ast.parse(f'def fn({body}): pass').body[0].args
                if node.vararg or node.kwarg or node.kwonlyargs or node.defaults or node.posonlyargs:
                    return None
                return [arg.arg for arg in node.args], []
            call = ast.parse(f'fn({body})').body[0].value
            if call.keywords:
                return None
            kinds = []
            for arg in call.args:
                if isinstance(arg, ast.Constant):
                    kinds.append(type(arg.value).__name__)
                elif isinstance(arg, (ast.List, ast.Dict, ast.Tuple, ast.Set)):
                    kinds.append(type(arg).__name__.lower())
                elif isinstance(arg, ast.UnaryOp) and isinstance(arg.operand, ast.Constant):
                    kinds.append(type(arg.operand.value).__name__)
                else:
                    return None
            return [], kinds
        except (SyntaxError, ValueError, RecursionError, OverflowError):
            continue
    return None


def request(text):
    """Parse a single function signature or a simple illustrative call."""
    if not isinstance(text, str) or len(text) > 6000 or _OTHER.search(text):
        return None
    declared = re.search(rf'\bdef\s+({_IDENTIFIER})\s*\(', text)
    if not _TASK.search(text) and not re.search(r'\)\s*(?:==|->|=>)', text):
        return None
    named = _NAMED.search(text)
    imperative = re.search(rf'(?i)\bimplement\s+({_IDENTIFIER})\s*\(', text)
    explicit = declared or imperative or named
    name = explicit[1] if explicit else None
    if (declared or imperative) and not _CALL.match(text, explicit.start(1)):
        return None
    params, kinds = [], []
    for match in _CALL.finditer(text):
        candidate = match[1]
        if name and name != candidate:
            continue
        if not valid(candidate) or candidate.lower() in {'function', 'python', 'example', 'examples'}:
            continue
        parsed = _arguments(match[2])
        if not parsed:
            if name == candidate:
                return None
            continue
        names, literals = parsed
        if not 1 <= len(names or literals) <= 3 or (declared and not names and not params):
            return None
        if params and len(params) != len(names or literals):
            return None
        name = candidate
        params, kinds = params or names, kinds or literals
        if kinds:
            break
    if (declared and not params) or (imperative and not (params or kinds)):
        return None
    return name, params, kinds


# Strip request framing before fitting. Keep relational terms like "to" and
# "from", since direction can determine the result of a conversion.
_FRAME = frozenset("""
    a an the for please can could you i my how given input supplied should
    need it this these those that in of with as by so using use will want
    be and at me its us toplevel through implement function python code
    def create write apply transform solve complete called named assert
    examples example computer using return returns get give find calculate compute
    determine provide make do takes take
""".split())


def _stem(word):
    for suffix in ('ing', 'ed', 's'):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[:-len(suffix)]
    return word


def features(text, parsed):
    """Sparse word, token-pair, character n-gram and literal shape features."""
    _, _, kinds = parsed
    text = re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', text)
    words = [word for word in re.findall(r'[a-z]+|[0-9]+', text.lower()) if word not in _FRAME]
    out = {'type:' + item: 1.3 for item in kinds}
    for left, right in zip(words, words[1:]):
        out[_stem(left) + ' ' + _stem(right)] = .85
    for word in words:
        out['=' + word] = 1.25
        out[':' + _stem(word)] = 1.1
        if len(word) >= 4:
            padded = '^' + word + '$'
            for i in range(len(padded) - 3):
                out['~' + padded[i:i+4]] = .46
    return out


def vector(raw, idf):
    values = {k: v * idf[k] for k, v in raw.items() if k in idf}
    scale = math.sqrt(sum(v * v for v in values.values())) or 1
    return {k: v / scale for k, v in values.items()}


def scores(coefficients, values):
    ranking = {}
    for feature, value in values.items():
        for label, weight in coefficients.get(feature, {}).items():
            ranking[label] = ranking.get(label, 0.) + weight * value
    return ranking


def predict(weights: dict, text: str) -> str | None:
    """Rank productions by learned margin, respecting explicit call arity."""
    parsed = request(text)
    if not parsed or not weights:
        return None
    name, params, kinds = parsed
    arity = len(params or kinds)
    terms = features(text, parsed)
    # Avoid choosing a program using only generic framing or literal types.
    lexical = [key for key in terms if key.startswith('=') and len(key) > 2]
    if not any(key in weights['idf'] or ':' + _stem(key[1:]) in weights['idf'] for key in lexical):
        return None
    values = vector(terms, weights['idf'])
    ranking = scores(weights['coefficients'], values)
    options = sorted(((value, label) for label, value in ranking.items()
                      if label in forms() and (not arity or len(forms()[label].args.args) == arity)),
                     reverse=True)
    if not options or options[0][0] < .32:
        return None
    value, label = options[0]
    if len(options) > 1 and value - options[1][0] < .04:
        return None
    return render(label, name or label, params)
