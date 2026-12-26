"""Original compositional lessons with independently calculated execution targets."""
from __future__ import annotations

from collections import Counter
import itertools
from random import Random

from model.nano11.sources import normal
from model.nano19 import code_data as previous
from . import programs as p


def _occurrences(s, k):
    if not k:
        return len(s) + 1
    i = count = 0
    while i <= len(s) - len(k):
        if s[i:i + len(k)] == k:
            count += 1
            i += len(k)
        else:
            i += 1
    return count


def _rotate(xs, k):
    return [xs[(i + k) % len(xs)] for i in range(len(xs))]


# Different algorithms from the emitted expressions. Prior operations keep
# their independent 1.9 references, including insertion sort and stable unique.
_REFERENCE = {
    **previous._REFERENCE,
    'words': lambda s: ' '.join(reversed(s.split())),
    'alnum': lambda s: ''.join(filter(str.isalnum, s)),
    'no_digits': lambda s: ''.join(c for c in s if c.isdigit() is False),
    'no_spaces': lambda s: ''.join(s.split(' ')),
    'casefold': lambda s: ''.join(map(str.casefold, s)),
    'swapcase': lambda s: ''.join(map(str.swapcase, s)),
    'contains': lambda s, k: s.find(k) != -1,
    'prefix': lambda s, k: s[:len(k)] == k,
    'suffix': lambda s, k: not k or s[-len(k):] == k,
    'occurrences': _occurrences,
    'remove': lambda s, k: ''.join(s.split(k)) if k else s,
    'word_count': lambda s: sum(not c.isspace() and (i == 0 or s[i - 1].isspace()) for i, c in enumerate(s)),
    'nonnegative': lambda xs: [v for v in xs if v > -1],
    'nonpositive': lambda xs: [v for v in xs if v < 1],
    'at_least': lambda xs, k: [v for v in xs if v > k - 1],
    'at_most': lambda xs, k: [v for v in xs if v < k + 1],
    'exclude': lambda xs, k: [v for v in xs if v < k or v > k],
    'offset': lambda xs, k: [v - (-k) for v in xs],
    'left': _rotate,
    'right': lambda xs, k: _rotate(xs, -k),
    'common': lambda xs, k: [v for v in xs if k.count(v)],
    'without': lambda xs, k: [v for v in xs if k.count(v) == 0],
    'concat': lambda xs, k: [*xs, *k],
    'cubes': lambda xs: [v * v * v for v in xs],
    'cube': lambda x: x * x * x,
    'odd': lambda x: bool(x & 1),
    'negative': lambda x: x <= -1,
    'from_second': lambda x, k: -(x - k),
    'larger': lambda x, k: x if x > k else k,
    'smaller': lambda x, k: x if x < k else k,
}

_EXTRA = {
    'trim': 'trim|strip it|trim it|strip whitespace|trim the string|trim both ends of the string|'
            'remove leading and trailing whitespace|strip whitespace from both ends|'
            'trim whitespace at the beginning and end|remove whitespace from both ends',
    'spaces': 'collapse whitespace|normalize whitespace|collapse all whitespace to single spaces and trim',
    'compact': 'remove whitespace|discard all whitespace|remove all whitespace characters',
    'letters': 'keep only alphabetic characters|keep letters|remove all non-letters|filter out nonletters',
    'digits': 'keep digits|retain only digits|keep only digit characters|remove non-digits',
    'no_digits': 'remove all digits|discard digits|strip out the digits|drop all digits',
    'no_spaces': 'remove spaces|remove all spaces|delete spaces',
    'alnum': 'keep only alphanumeric characters|remove non-alphanumeric characters|keep letters and digits',
    'casefold': 'apply case folding|casefold it|use casefold',
    'swapcase': 'swap case|invert the case|swap the case of each letter',
    'words': 'reverse the order of the words|reverse the words|reverse word order',
    'word_count': 'count the words|return the number of words|compute the word count',
    'lower': 'lowercase|lowercase the string|convert it to lowercase|make it lowercase|convert the text to lowercase',
    'upper': 'uppercase|uppercase the string|convert it to uppercase|make it uppercase|convert the text to uppercase',
    'backwards': 'reverse|reverse the text|reverse the character order|reverse the order of characters',
    'distinct': 'remove duplicate characters|deduplicate characters|keep distinct characters in order',
    'length': 'return the length|count characters|return how many characters remain',
    'contains': 'check whether it contains operand|test if operand occurs in it',
    'prefix': 'check whether it starts with operand|test if it begins with operand',
    'suffix': 'check whether it ends with operand|test if operand is a suffix',
    'occurrences': 'count occurrences of operand|count how often operand appears',
    'remove': 'remove all occurrences of operand|delete every occurrence of operand',
    'left': 'rotate left by operand|rotate the list operand places to the left|shift cyclically left by operand',
    'right': 'rotate right by operand|rotate the list operand places to the right|shift cyclically right by operand',
    'common': 'keep only values also in operand|retain items found in operand',
    'without': 'discard items in operand|remove all values found in operand',
    'concat': 'append all elements of operand|concatenate it with operand',
    'ascending': 'sort|sort it|sort the list|sort the values in ascending order|sort from low to high',
    'descending': 'sort the list in descending order|sort in reverse order|sort from high to low',
    'unique': 'remove duplicates|deduplicate|remove duplicate values|remove duplicates while preserving order|'
              'keep the first occurrence of each element|keep only the first occurrence of each value',
    'reverse': 'reverse|reverse the values|reverse their order|reverse the order of the elements',
    'total': 'sum|sum them|compute the total|return the sum|add them up|sum the result',
    'count': 'count them|return the length|count the values|return how many remain',
    'above': 'keep only values greater than operand|keep values above operand|keep only values above operand|discard values at most operand',
    'below': 'keep only values less than operand|keep values below operand|discard values at least operand',
    'at_least': 'keep values at least operand|discard values below operand|keep only values at least operand',
    'at_most': 'keep values at most operand|drop values above operand|keep only values at most operand',
    'exclude': 'drop all entries equal to operand|remove every occurrence of operand',
    'offset': 'add operand to every element|increase each item by operand',
    'evens': 'keep the even numbers|keep only evens|discard odd numbers|remove odd values|keep only even values',
    'odds': 'keep the odd numbers|keep only odds|discard even numbers|remove even values|keep only odd values',
    'positives': 'keep positive values|remove nonpositive values|retain only positive integers',
    'negatives': 'keep negative values|remove nonnegative values|retain only negative integers',
    'nonnegative': 'remove negative numbers|keep only nonnegative numbers|discard negatives|drop negative values',
    'nonpositive': 'remove positive numbers|keep only nonpositive numbers|discard positives|drop positive values',
    'nonzero': 'remove zeros|discard zero values|drop all zeros|remove all zeros',
    'cubes': 'cube each item|cube each value|compute their cubes',
    'squares': 'square each|square them|square each number|square the values|square each remaining value',
    'doubles': 'double each|double them|double each value|double the values',
    'magnitudes': 'take absolute values|take the absolute value of each|replace each value by its absolute value',
    'square': 'square|square the result|return its square|square the value',
    'cube': 'cube it|raise it to the third power|compute its cube',
    'absolute': 'take the absolute value of it|return its absolute value|take the absolute value of the result',
    'double': 'double|double the value|double the result|multiply the result by two',
    'triple': 'triple|triple the value|triple the result|multiply the result by three',
    'odd': 'check whether it is odd|test for oddness|return whether the result is odd',
    'negative': 'check whether it is negative|test whether it is below zero',
    'from_second': 'subtract it from operand|subtract the result from operand',
    'larger': 'take the larger of it and operand|return the maximum of it and operand',
    'smaller': 'take the smaller of it and operand|return the minimum of it and operand',
}
_PHRASES = {label: tuple(previous._PHRASES.get(label, ())) + tuple(filter(None, _EXTRA.get(label, '').split('|')))
            for label in _REFERENCE}
_INPUTS = {
    'str': ('  K9\tfoo Bar   ', 'a a bb 33a', 'ßéA! 2', ' x  X ', '', ' \t\n', '111', 'A-1_b', 'tTt', ' ü  20 '),
    'list': ([2, -3, 0, 2, 1], [-1, 1, -1, 0], [0, 1, 2, 3], [1, 1, 1], [], [0], [-5], [3, 2, 3, 1], [-4, -2], [7, 0, -8]),
    'int': (3, -5, 0, 1, -1, 2, -2, 7, -4, 6),
}
_SECOND = {'int': (2, -1, 0, 1, -3, 0, -5, 2, 9, -12),
           'str': ('K', 'a', '2', 'x', '', ' ', '11', '-', 't', 'ü'),
           'list': ([0, 2], [1], [], [1, 2], [0], [], [-5], [1, 3, 3], [-2], [7, -1])}


def _verify(chain):
    source, extra, _ = p.types(chain)
    cases = []
    for i, x in enumerate(_INPUTS[source]):
        args = (x, _SECOND[extra][i]) if extra else (x,)
        expected = x
        for label in chain:
            expected = _REFERENCE[label](expected, *args[1:]) if p.rules()[label][2] else _REFERENCE[label](expected)
        actual = p.apply(chain, args)
        if type(expected) != type(actual) or expected != actual:
            raise ValueError((chain, args, expected, actual))
        cases.append((args, expected))
    return cases


def _chains():
    groups = [
        ('trim spaces words', 'lower upper title backwards length swapcase casefold'),
        ('letters digits alnum compact no_digits no_spaces', 'distinct alphabetize backwards length palindrome'),
        ('trim letters alnum compact no_digits', 'lower upper', 'distinct backwards palindrome length'),
        ('lower upper', 'alphabetize distinct backwards remove occurrences prefix suffix contains'),
        ('remove', 'lower upper trim word_count length backwards'),
        ('initials', 'upper lower distinct backwards'),
        ('lower upper casefold', 'distinct', 'alphabetize backwards length'),
        ('distinct', 'lower upper length'),
        ('trim spaces', 'word_count prefix suffix contains'),
        ('evens odds positives negatives nonpositive nonnegative nonzero above below at_least at_most exclude common without',
         'reverse unique ascending descending total count squares doubles cubes magnitudes'),
        ('evens odds positives negatives nonzero above below at_least at_most', 'squares doubles unique', 'total ascending descending'),
        ('unique magnitudes squares doubles cubes left right concat offset scale',
         'ascending descending total reverse unique'),
        ('unique', 'scale offset magnitudes squares', 'ascending descending total'),
        ('ascending descending reverse', 'left right'),
        ('evens odds positives negatives nonzero', 'left right offset scale'),
        ('positives negatives evens odds', 'unique', 'squares', 'total ascending'),
        ('plus minus from_second times larger smaller', 'square cube double negate absolute half odd positive negative'),
        ('increment decrement double triple negate half absolute square cube', 'plus minus times increment decrement'),
        ('increment decrement double triple negate half absolute', 'square cube', 'plus minus increment decrement'),
        ('plus minus from_second', 'absolute square', 'double increment decrement'),
        ('total count length word_count', 'double triple square increment decrement even odd'),
    ]
    pool = {(label,) for label in _REFERENCE}
    for group in groups:
        pool.update(c for c in itertools.product(*(s.split() for s in group)) if len(set(c)) == len(c))
    return sorted(pool)


_NAMES = ('process adjust compute clean change revise transform collect build derive reshape select').split()
_PARAMS = {'int': 'x n value score number raw start', 'str': 's text line raw data phrase source',
           'list': 'xs nums values entries items data numbers'}
_ANNOT = {'int': 'int', 'list': 'list[int]', 'str': 'str', 'bool': 'bool'}
_KIND = {'int': 'an integer', 'list': 'a list of integers', 'str': 'a string'}


def _lesson(chain, cases, phrases, rng, i):
    kind, second, out = p.types(chain)
    name = rng.choice(_NAMES) + '_' + rng.choice(('data', 'sample', 'batch', 'val', 'input', 'field', 'row', 'record'))
    params = [rng.choice(_PARAMS[kind].split())]
    if second:
        params.append(rng.choice({'int': ['k', 'limit', 'delta', 'm'], 'str': ['part', 'key', 'token'],
                                  'list': ['other', 'more', 'ys']}[second]))
    sig = f"{name}({', '.join(params)})"
    if i % 3 == 0:
        args = [f'{n}: {_ANNOT[t]}' for n, t in zip(params, (kind, second))]
        sig = f"{name}({', '.join(args)}) -> {_ANNOT[out]}"
    joiner = rng.choice((', then ', ' and then ', '. Next, ', ', followed by ', '; '))
    words = joiner.join(phrases).replace('operand', params[-1])
    desc = rng.choice(('Given ', 'For ', 'On ')) + _KIND[kind] + ', ' + words + '.'
    args, expected = rng.choice(cases)
    call = f"{name}({', '.join(map(repr, args))})"
    q = rng.choice((
        f'Complete the following Python function.\ndef {sig}:\n    """{desc}\n    >>> {call}\n    {expected!r}\n    """',
        f'Write a Python function called {sig}. {desc}\nExample: {call} -> {expected!r}',
        f'Implement {sig} in Python. {desc}\nassert {call} == {expected!r}',
        f'Define {sig}. {desc}',
        f'Can you write a Python function with signature def {sig}: {desc}',
        f'def {sig}:\n    # {desc}\n    pass',
        f'Please finish this function:\ndef {sig}:\n    """{desc}"""',
    ))
    return q, p.render(chain, sig, params)


def build(held, *, probe=None):
    from model.nano.tokenizer import Tokenizer

    tok = Tokenizer()
    rng = Random(20017)
    chains = _chains()
    rng.shuffle(chains)
    # Different types can share identical syntax, such as len(s) and len(xs).
    # Hold out only chains with a unique parameter-normalized function body.
    bodies = {c: p.render(c, 'f(x, k)', ['x', 'k']) for c in chains}
    counts = Counter(bodies.values())
    dev = [c for c in chains if len(c) >= 2 and counts[bodies[c]] == 1][:64]
    training = [c for c in chains if c not in dev]
    verified = {chain: _verify(chain) for chain in chains}
    seen, lessons, used = set(), set(), set()
    rejected = 0

    def rows(pool, count, train):
        nonlocal rejected
        rng = Random(20018 if train else 20019)
        result = []
        for i in range(count * 3):
            chain = pool[i % len(pool)]
            phrases = []
            for label in chain:
                options = _PHRASES[label]
                phrases.append(options[(i // len(pool)) % len(options)] if len(chain) == 1 else rng.choice(options))
            q, a = _lesson(chain, verified[chain], phrases, rng, i)
            if normal(q) in seen or held.matches(q) or len(tok.encode(q)) + len(tok.encode(a)) + 4 > 256:
                rejected += 1
                continue
            seen.add(normal(q))
            if train:
                used.add(chain)
                lessons.update((label, ' '.join(p._clauses(phrase))) for label, phrase in zip(chain, phrases))
            if probe is not None:
                probe(a, verified[chain])
            result.append((q, a))
            if len(result) == count:
                return result
        raise ValueError('Insufficient verified training rows')

    train = rows(training, 6144, True)
    validation = rows(dev, 256, False)
    weights = p.fit(lessons, used)
    if {label for label, _ in lessons} != set(p.rules()):
        raise ValueError('Missing operation')
    stats = dict(train=len(train), dev=len(validation), excluded=rejected, train_chains=len(used),
                 train_bodies=len({bodies[c] for c in used}), dev_chains=len(dev), operations=len(p.rules()), probes=sum(map(len, verified.values())),
                 dev_correct=sum(p.predict(weights, q) == a for q, a in validation))
    return train, validation, weights, stats
