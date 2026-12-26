"""Original short Python lessons. Development holds out entire operation sequences."""
from __future__ import annotations

import ast
import itertools
import json
import random
import re
from pathlib import Path

from . import composer as c


def _unique(xs):
    return [item for i, item in enumerate(xs) if item not in xs[:i]]


def _title(text):
    out = ''
    for i, char in enumerate(text):
        out += char.lower() if i and text[i - 1].isalpha() else char.title()
    return out


def _sorted(xs):
    values = []
    for x in xs:
        i = 0
        while i < len(values) and values[i] < x:
            i += 1
        values.insert(i, x)
    return values


# Independent reference algorithms. These are used for data checks only.
_REFERENCE = {
    'trim': lambda s: re.sub(r'^\s+|\s+$', '', s),
    'spaces': lambda s: re.sub(r'\s+', ' ', s).strip(),
    'compact': lambda s: re.sub(r'\s', '', s),
    'letters': lambda s: ''.join(filter(str.isalpha, s)),
    'digits': lambda s: ''.join(filter(str.isdigit, s)),
    'initials': lambda s: ''.join(re.findall(r'(?<!\S)\S', s)),
    'lower': lambda s: ''.join(map(str.lower, s)),
    'upper': lambda s: ''.join(map(str.upper, s)),
    'title': _title,
    'distinct': lambda s: ''.join(_unique(s)),
    'alphabetize': lambda s: ''.join(_sorted(s)),
    'backwards': lambda s: ''.join(reversed(s)),
    'palindrome': lambda s: all(a == b for a, b in zip(s, reversed(s))),
    'length': lambda s: sum(1 for _ in s),
    'evens': lambda xs: [v for v in xs if not (v & 1)],
    'odds': lambda xs: [v for v in xs if v & 1],
    'positives': lambda xs: [v for v in xs if v >= 1],
    'negatives': lambda xs: [v for v in xs if v <= -1],
    'nonzero': lambda xs: list(filter(bool, xs)),
    'above': lambda xs, k: [v for v in xs if v >= k + 1],
    'below': lambda xs, k: [v for v in xs if v <= k - 1],
    'unique': _unique,
    'magnitudes': lambda xs: [v if v >= 0 else -v for v in xs],
    'squares': lambda xs: [v * v for v in xs],
    'doubles': lambda xs: [v + v for v in xs],
    'scale': lambda xs, k: [sum([v] * abs(k)) * (-1 if k < 0 else 1) for v in xs],
    'ascending': _sorted,
    'descending': lambda xs: _sorted(xs)[::-1],
    'reverse': lambda xs: list(reversed(xs)),
    'count': lambda xs: sum(1 for _ in xs),
    'total': lambda xs: sum(xs[::2]) + sum(xs[1::2]),
    'plus': lambda x, k: x - (-k),
    'times': lambda x, k: sum([x] * abs(k)) * (-1 if k < 0 else 1),
    'minus': lambda x, k: x + (-k),
    'increment': lambda x: x - (-1),
    'decrement': lambda x: x + (-1),
    'absolute': lambda x: x if x >= 0 else -x,
    'negate': lambda x: 0 - x,
    'square': lambda x: x * x,
    'double': lambda x: x + x,
    'triple': lambda x: x + x + x,
    'half': lambda x: x >> 1,
    'even': lambda x: not (x & 1),
    'positive': lambda x: x >= 1,
}


# Each clause specifies a single operation. "operand" stands for the second
# parameter. Its spelling varies independently of the operation in each row.
_PHRASES = {
    'trim': ('strip leading and trailing whitespace', 'trim both ends', 'trim whitespace'),
    'spaces': ('collapse whitespace to single spaces and trim', 'normalize whitespace and trim', 'trim and collapse whitespace to single spaces'),
    'compact': ('remove all whitespace', 'delete every whitespace character', 'strip all whitespace'),
    'letters': ('keep only letters', 'remove nonletters', 'retain alphabetic characters'),
    'digits': ('keep only digits', 'remove nondigits', 'retain digit characters'),
    'initials': ('join the first characters of the words', 'extract the initials as a string', 'join the initials of the words'),
    'lower': ('lowercase it', 'convert to lowercase', 'make all letters lowercase'),
    'upper': ('uppercase it', 'convert to uppercase', 'make all letters uppercase'),
    'title': ('convert to title case', 'apply title case', 'use title case'),
    'distinct': ('keep the first occurrence of each character', 'deduplicate characters in order', 'remove duplicate characters preserving order'),
    'alphabetize': ('sort the characters in ascending order', 'sort the characters', 'arrange characters by code point'),
    'backwards': ('reverse the string', 'reverse the characters', 'reverse it'),
    'palindrome': ('check whether it is a palindrome', 'test for a palindrome', 'return whether the result is a palindrome'),
    'length': ('return its length', 'count the characters', 'compute the string length'),
    'evens': ('keep only even numbers', 'filter out odd values', 'retain the evens'),
    'odds': ('keep only odd numbers', 'filter out even values', 'retain the odds'),
    'positives': ('keep only positive numbers', 'retain values greater than zero', 'filter out nonpositive entries'),
    'negatives': ('keep only negative numbers', 'retain values less than zero', 'filter out nonnegative entries'),
    'nonzero': ('drop the zeros', 'keep nonzero values', 'remove all zero entries'),
    'above': ('keep values greater than operand', 'retain numbers above operand', 'keep only entries strictly above operand'),
    'below': ('keep values less than operand', 'retain numbers below operand', 'keep only entries strictly below operand'),
    'unique': ('keep the first occurrence of each value', 'deduplicate in order', 'remove duplicates preserving order'),
    'magnitudes': ('take the absolute value of each item', 'replace each number with its absolute value', 'take absolute values'),
    'squares': ('square each value', 'square every element', 'compute the squares'),
    'doubles': ('double each item', 'multiply each element by two', 'double all values'),
    'scale': ('multiply each value by operand', 'scale every item by operand', 'multiply all entries by operand'),
    'ascending': ('sort in ascending order', 'sort from smallest to largest', 'sort ascending'),
    'descending': ('sort in descending order', 'sort from largest to smallest', 'sort descending'),
    'reverse': ('reverse the list', 'reverse the order', 'reverse it'),
    'count': ('count the entries', 'return the list length', 'count the remaining items'),
    'total': ('sum the numbers', 'return their sum', 'add up the values'),
    'plus': ('add operand', 'increase it by operand', 'add operand to it'),
    'times': ('multiply by operand', 'scale it by operand', 'multiply it by operand'),
    'minus': ('subtract operand', 'decrease it by operand', 'subtract operand from it'),
    'increment': ('add one', 'increment it', 'increase it by 1'),
    'decrement': ('subtract one', 'decrement it', 'decrease it by 1'),
    'absolute': ('take its absolute value', 'get the absolute value', 'take the magnitude'),
    'negate': ('negate it', 'reverse its sign', 'multiply by negative one'),
    'square': ('square it', 'compute its square', 'raise it to the second power'),
    'double': ('double it', 'multiply by two', 'multiply it by 2'),
    'triple': ('triple it', 'multiply by three', 'multiply it by 3'),
    'half': ('floor divide by two', 'halve it rounding down', 'divide by 2 rounding down'),
    'even': ('check whether it is even', 'test for evenness', 'return whether the result is even'),
    'positive': ('check whether it is positive', 'test whether it exceeds zero', 'return whether the result is positive'),
}


def _chains():
    # Select meaningful pairs and triples, avoiding redundant steps such as
    # sorting before summing, or stripping digits before taking initials.
    groups = [
        ('trim spaces', 'lower upper title backwards length'),
        ('letters compact', 'lower upper distinct backwards alphabetize length palindrome'),
        ('digits', 'distinct backwards alphabetize length palindrome'),
        ('initials', 'lower upper backwards distinct alphabetize'),
        ('lower upper', 'distinct alphabetize backwards palindrome'),
        ('distinct', 'backwards alphabetize length'),
        ('letters compact', 'lower upper', 'distinct alphabetize backwards palindrome'),
        ('trim spaces', 'lower', 'palindrome'),
        ('initials', 'upper', 'distinct alphabetize'),
        ('evens odds positives negatives nonzero above below', 'unique squares doubles ascending descending reverse total count'),
        ('evens odds positives negatives nonzero', 'scale'),
        ('magnitudes squares', 'unique ascending descending total'),
        ('unique', 'ascending descending reverse squares doubles scale total count'),
        ('above below positives negatives evens odds', 'squares', 'total ascending'),
        ('evens odds above below', 'unique', 'count total descending'),
        ('unique', 'magnitudes', 'total ascending'),
        ('plus minus', 'double triple absolute square half even positive negate'),
        ('times', 'increment decrement absolute square half positive'),
        ('increment decrement', 'double triple absolute square half positive times'),
        ('absolute square double triple half', 'plus minus increment decrement'),
        ('negate', 'increment decrement plus half'),
        ('double triple', 'plus minus', 'square absolute positive'),
        ('plus minus', 'absolute', 'increment double'),
        ('increment decrement', 'square', 'plus minus double'),
    ]
    return [chain for group in groups for chain in itertools.product(*(s.split() for s in group))]


_INPUTS = {
    'str': ('  BoB  77a!  ', ' Tea  Time  ', 'a B 3bA', 'ßCé 3²', 'a-b a C', '11 2 21', 'x', '', '  \t\n', 'Hi\tTea\r\nGo'),
    'int': (5, -3, 7, -8, 12, -21, 0, 1, -1),
    'list': ([3, -2, 0, 3, -5, 4], [2, 2, -1, -3, 0], [-4, 3, 1, -4], [0, 2, -2, 7, 7],
             [2, 1, 0, -1, -2], [-3, -3, -1], [0], [], [1]),
}
_PARAMS = {'str': 's text raw phrase source line data'.split(),
           'int': 'n value x amount score start units'.split(),
           'list': 'xs numbers items values data nums entries'.split()}
_EXTRA = {'above': ('limit', 'cutoff', 'k'), 'below': ('bound', 'threshold', 'k'),
          'scale': ('factor', 'multiplier', 'k'), 'times': ('factor', 'rate', 'k'),
          'plus': ('amount_to_add', 'delta', 'offset'), 'minus': ('delta', 'cost', 'offset')}
_STEMS = {'str': ('text', 'label', 'phrase', 'line'), 'list': ('items', 'values', 'series', 'numbers'),
          'int': ('score', 'amount', 'value', 'level')}
_VERBS = ('process', 'transform', 'convert', 'compute', 'adjust', 'update', 'change', 'handle', 'derive', 'rework')


def _verify(chain):
    source = c.rule(chain[0])[0]
    if any(c.rule(a)[1] != c.rule(b)[0] for a, b in zip(chain, chain[1:])):
        raise ValueError(chain)
    binary = [label for label in chain if c.binary(label)]
    if len(binary) > 1:
        raise ValueError(chain)
    cases = []
    for i, x in enumerate(_INPUTS[source]):
        args = (x, (2, -3, 0, 4, -1, 1, 0, -2, 3, 2)[i]) if binary else (x,)
        expected = x
        for label in chain:
            expected = _REFERENCE[label](expected, *args[1:]) if c.binary(label) else _REFERENCE[label](expected)
        actual = c.apply(chain, args)
        if type(expected) is not type(actual) or actual != expected:
            raise ValueError((chain, args, expected, actual))
        cases.append((args, expected))
    return cases


def _lesson(rng, chain, cases, i):
    domain = c.rule(chain[0])[0]
    params = [rng.choice(_PARAMS[domain])]
    params.extend(rng.choice(_EXTRA[label]) for label in chain if c.binary(label))
    verb = rng.choice(_VERBS)
    name = f'{verb}_{rng.choice(_STEMS[domain])}'
    if i % 3 == 0:
        name = f'{chain[0]}_then_{chain[-1]}' if len(chain) == 2 else f'{verb}_{chain[-1]}'
    signature = f"{name}({', '.join(params)})"
    if i % 5 == 3:
        annotations = {'list': 'list[int]', 'int': 'int', 'str': 'str', 'bool': 'bool'}
        output = annotations[c.rule(chain[-1])[1]]
        arguments = [f'{params[0]}: {annotations[domain]}', *(f'{p}: int' for p in params[1:])]
        signature = f"{name}({', '.join(arguments)}) -> {output}"
    phrases = [rng.choice(_PHRASES[label]) for label in chain]
    words = [p.replace('operand', params[-1]) for p in phrases]
    kind = {'int': 'an integer', 'str': 'a string', 'list': 'a list of integers'}[domain]
    description = rng.choice((', then ', ' and then ', '. Next, ')).join(words)
    framing = rng.choice(('Given', 'For', 'On'))
    description = f'{framing} {kind}, {description}.'
    args, expected = cases[rng.randrange(5)]
    call = f"{name}({', '.join(map(repr, args))})"
    if i % 4 == 0:
        prompt = f'def {signature}:\n    """{description}\n    >>> {call}\n    {expected!r}\n    """'
    elif i % 4 == 1:
        prompt = f'Implement {signature} in Python. {description}\nassert {call} == {expected!r}'
    elif i % 4 == 2:
        request = rng.choice(('Write a Python function', 'Create a Python function called',
                              'Please implement', 'Define the Python function'))
        prompt = f'{request} {signature}. {description}'
    else:
        prompt = f'def {signature}:\n    """{description}"""'
    code = c.render(chain, signature, params)
    function = ast.parse(code).body[0]
    if (function.name != name or [arg.arg for arg in function.args.args] != params
            or len(function.body) != len(chain) or not isinstance(function.body[-1], ast.Return)):
        raise ValueError((signature, code))
    return (prompt, code), tuple(zip(chain, phrases))


def train(held, folder):
    rng = random.Random(19217)
    chains = _chains()
    if len(set(chains)) != len(chains):
        raise ValueError('repeated composition')
    rng.shuffle(chains)
    dev_chains = []
    for domain in _INPUTS:
        for length, count in ((2, 3), (3, 2)):
            dev_chains.extend([chain for chain in chains
                               if len(chain) == length and c.rule(chain[0])[0] == domain][:count])
    train_chains = [chain for chain in chains if chain not in dev_chains]
    seen, examples = set(), set()
    probes = {chain: _verify(chain) for chain in chains}
    excluded = 0

    def build(pool, target, fit):
        nonlocal excluded
        rows = []
        for attempt in range(target * 4):
            chain = pool[attempt % len(pool)]
            pair, labels = _lesson(rng, chain, probes[chain], attempt // len(pool))
            key = ' '.join(pair[0].casefold().split())
            if key in seen or held.matches(pair[0]):
                excluded += 1
                continue
            seen.add(key)
            if fit:
                examples.update(labels)
            rows.append(pair)
            if len(rows) == target:
                return rows
        raise ValueError('insufficient distinct unprotected prompts')

    train_pairs = build(train_chains, 3200, True)
    dev_pairs = build(dev_chains, 180, False)
    weights = c.fit(examples)
    if set(weights['labels']) != set(_PHRASES):
        raise ValueError('operation missing from training')
    path = Path(folder) / 'composer.json'
    path.write_text(json.dumps(weights, sort_keys=True, separators=(',', ':')) + '\n', encoding='utf-8')
    stats = {'train': len(train_pairs), 'dev': len(dev_pairs), 'excluded': excluded,
             'train_chains': len(train_chains), 'dev_chains': len(dev_chains),
             'probes': sum(map(len, probes.values())), 'operations': len(set(weights['labels'])),
             'dev_correct': sum(c.predict(weights, prompt) == code for prompt, code in dev_pairs)}
    return stats, train_pairs, dev_pairs
