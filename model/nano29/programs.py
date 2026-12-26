"""Original Python training exercises. All displayed programs are real functions.

Only the handwritten functions below run. Displayed source is never compiled or
evaluated. The slower, independent specifications serve as small-input oracles.
"""
import inspect
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
from itertools import accumulate, chain, groupby, pairwise, zip_longest
from math import prod
from random import Random
from typing import Callable


def first_occurrences(values):
    seen = set()
    result = []
    for value in values:
        if value not in seen:
            result.append(value)
            seen.add(value)
    return result


def prefix_sums(values):
    result = []
    total = 0
    for value in values:
        total += value
        result.append(total)
    return result


def changes(values):
    return [b - a for a, b in zip(values, values[1:])]


def first_drop(values):
    for i in range(1, len(values)):
        if values[i] < values[i - 1]:
            return i
    return -1


def increasing_run(values):
    best = current = 0
    for i, value in enumerate(values):
        if i and value > values[i - 1]:
            current += 1
        else:
            current = 1
        best = max(best, current)
    return best


def runs(values):
    result = []
    for value in values:
        if result and result[-1][0] == value:
            result[-1] = (value, result[-1][1] + 1)
        else:
            result.append((value, 1))
    return result


def odd_squares(values):
    return [value * value for value in values if value % 2]


def best_gain(values):
    gain = 0
    low = None
    for value in values:
        if low is None or value < low:
            low = value
        gain = max(gain, value - low)
    return gain


def other_products(values):
    result = [1] * len(values)
    left = 1
    for i, value in enumerate(values):
        result[i] = left
        left *= value
    right = 1
    for i in range(len(values) - 1, -1, -1):
        result[i] *= right
        right *= values[i]
    return result


def runner_up(values):
    distinct = sorted(set(values))
    return distinct[-2] if len(distinct) >= 2 else None


def majority(values):
    counts = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
        if counts[value] * 2 > len(values):
            return value
    return None


def peaks(values):
    return [i for i in range(1, len(values) - 1)
            if values[i - 1] < values[i] > values[i + 1]]


def zeros_last(values):
    result = [v for v in values if v != 0]
    return result + [0] * (len(values) - len(result))


def pivot(values):
    left = 0
    right = sum(values)
    for i, value in enumerate(values):
        right -= value
        if left == right:
            return i
        left += value
    return -1


def positions(values):
    result = {}
    for i, value in enumerate(values):
        result.setdefault(value, []).append(i)
    return result


def smallest_magnitude(values):
    return min(values, key=lambda v: (abs(v), v), default=None)


def order_by_frequency(values):
    counts = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return sorted(counts, key=lambda v: (-counts[v], v))


def alternating_sum(values):
    return sum(values[::2]) - sum(values[1::2])


def right_leaders(values):
    result = []
    for value in reversed(values):
        if not result or value > result[-1]:
            result.append(value)
    return result[::-1]


def rotate_left(values, steps):
    if not values:
        return []
    split = steps % len(values)
    return values[split:] + values[:split]


def batches(values, size):
    return [values[i:i + size] for i in range(0, len(values), size)]


def best_window(values, size):
    if len(values) < size:
        return None
    current = best = sum(values[:size])
    for i in range(size, len(values)):
        current += values[i] - values[i - size]
        best = max(best, current)
    return best


def pair_exists(values, target):
    seen = set()
    for value in values:
        if target - value in seen:
            return True
        seen.add(value)
    return False


def count_ranges(values, target):
    counts = {0: 1}
    total = result = 0
    for value in values:
        total += value
        result += counts.get(total - target, 0)
        counts[total] = counts.get(total, 0) + 1
    return result


def lower_bound(values, target):
    low, high = 0, len(values)
    while low < high:
        mid = (low + high) // 2
        if values[mid] < target:
            low = mid + 1
        else:
            high = mid
    return low


def last_index(values, target):
    low, high = 0, len(values)
    while low < high:
        mid = (low + high) // 2
        if values[mid] <= target:
            low = mid + 1
        else:
            high = mid
    return low - 1 if low and values[low - 1] == target else -1


def merge_sorted(left, right):
    result = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            result.append(left[i])
            i += 1
        else:
            result.append(right[j])
            j += 1
    return result + left[i:] + right[j:]


def interleave(left, right):
    result = []
    for i in range(max(len(left), len(right))):
        if i < len(left):
            result.append(left[i])
        if i < len(right):
            result.append(right[i])
    return result


def common_values(left, right):
    return sorted(set(left) & set(right))


def exclude_values(left, right):
    blocked = set(right)
    return [v for v in left if v not in blocked]


def dot(left, right):
    return sum(a * b for a, b in zip(left, right))


def matching_prefix(left, right):
    for i, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return left[:i]
    return left[:min(len(left), len(right))]


def pair_map(left, right):
    return dict(zip(left, right))


def reverse_words(text):
    return ' '.join(text.split()[::-1])


def initials(text):
    return ''.join(word[0] for word in text.split())


def longest_word(text):
    return max(text.split(), key=len, default='')


def word_lengths(text):
    result = {}
    for word in text.split():
        result.setdefault(len(word), []).append(word)
    return result


def first_unique(text):
    counts = {}
    for char in text:
        counts[char] = counts.get(char, 0) + 1
    for char in text:
        if counts[char] == 1:
            return char
    return None


def digit_sum(text):
    return sum(int(c) for c in text if '0' <= c <= '9')


def balanced(text):
    depth = 0
    for char in text:
        if char == '(':
            depth += 1
        elif char == ')':
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def remove_vowels(text):
    return ''.join(c for c in text if c.lower() not in 'aeiou')


def squeeze(text):
    result = []
    for char in text:
        if not result or result[-1] != char:
            result.append(char)
    return ''.join(result)


def mirror_text(text):
    clean = ''.join(c.lower() for c in text if c.isalnum())
    return clean == clean[::-1]


def word_counts(text):
    counts = {}
    for word in text.lower().split():
        counts[word] = counts.get(word, 0) + 1
    return counts


def reverse_groups(mapping):
    result = {}
    for key, value in mapping.items():
        result.setdefault(value, []).append(key)
    return result


def top_key(mapping):
    if not mapping:
        return None
    return min(mapping, key=lambda k: (-mapping[k], k))


def nonnegative(mapping):
    return {key: value for key, value in mapping.items() if value >= 0}


def sorted_keys(mapping):
    return sorted(mapping, key=lambda k: (mapping[k], k))


# Each repair uses an actual faulty function and a checked counterexample.
# Only its name is changed for display. Bodies do not refer to their names.
def broken_changes(values):
    return [a - b for a, b in zip(values, values[1:])]


def broken_first_drop(values):
    for i in range(1, len(values)):
        if values[i] <= values[i - 1]:
            return i
    return -1


def broken_increasing_run(values):
    best = current = 0
    for i, value in enumerate(values):
        if i and value >= values[i - 1]:
            current += 1
        else:
            current = 1
        best = max(best, current)
    return best


def broken_runner_up(values):
    ranked = sorted(values)
    return ranked[-2] if len(ranked) >= 2 else None


def broken_majority(values):
    counts = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
        if counts[value] * 2 >= len(values):
            return value
    return None


def broken_peaks(values):
    return [i for i in range(1, len(values) - 1)
            if values[i - 1] <= values[i] >= values[i + 1]]


def broken_rotate_left(values, steps):
    if not values:
        return []
    split = steps % len(values)
    return values[-split:] + values[:-split]


def broken_batches(values, size):
    return [values[i:i + size] for i in range(0, len(values) - size + 1, size)]


def broken_pair_exists(values, target):
    seen = set()
    for value in values:
        seen.add(value)
        if target - value in seen:
            return True
    return False


def broken_lower_bound(values, target):
    low, high = 0, len(values)
    while low < high:
        mid = (low + high) // 2
        if values[mid] <= target:
            low = mid + 1
        else:
            high = mid
    return low


def broken_interleave(left, right):
    result = []
    for a, b in zip(left, right):
        result.extend([a, b])
    return result


def broken_balanced(text):
    return text.count('(') == text.count(')')


def broken_remove_vowels(text):
    return ''.join(c for c in text if c not in 'aeiou')


def broken_nonnegative(mapping):
    return {key: value for key, value in mapping.items() if value > 0}


# Short inputs keep even exhaustive references cheap. Include ties, plateaus,
# endpoints, signed offsets, missing matches and incomplete final windows.
def _cases():
    lists = [
        [], [0], [-5], [7], [1, 1], [1, 0], [-1, 1], [2, 3], [3, 2],
        [0, 0, 0], [2, 2, 1], [1, 2, 2], [2, 1, 2], [1, 3, 1],
        [-4, -1, -3], [-1, 0, 1], [0, 1, 0, 2], [5, 2, 2, 5],
        [4, 3, 2, 1], [1, 2, 3, 4], [0, -1, -1, -1, 2],
        [3, -2, 4, 0, 3], [2, 0, 2, 0, 2], [-3, -3, -1, 2, 4],
        [4, -4, 3, -3, 1, -1], [2, 2, 1, 2, 2, 3], [5, 3, 5, 3, 1, 5],
        [3, 0, 0, -1, 2, 2, 4], [-3, 7, -2, 7, 0, 3, 1],
        [1, 4, -3, 0, -3, 4, 1], [2, 4, 3, -3, 1, 5, -1, 0],
    ]
    texts = [
        '', ' ', 'a', 'AA', '1', '0 9', 'aaBaa', 'Aa bB', '  GO  go ',
        'x  y z', 'noon', 'A b a!', 'red red blue', 'tea\tand\ncake',
        '()(())', ')(', '(()', '())', '(x (y) z)', '(()))(', 'A9(b2)A',
        'Rise and shine', 'one ONE One', 'bookkeeper', 'why?', 'Rain 101',
        'abc! cba', '99 bottles', '123-45', 'a_b b_a', '  8\tlow  7? ',
    ]
    targets = [
        1, 0, -10, 14, 2, 0, 0, 5, 4, 0, 2, 3, 4, 2, -5, 1, 3, 5,
        0, 10, -2, 7, 2, -3, 0, 2, 5, -1, 7, 2, 3,
    ]
    offsets = [-2, 0, 3, 1, -3, 5, -1, 0, 2, 7, -2, 1, 8, -8, 2, 3,
               0, -5, 2, 1, -4, -6, 7, -1, 3, 8, -2, 5, 1, 14, -9]
    widths = [2, 1, 2, 3, 1, 3, 2, 1, 2, 3, 2, 4, 1, 2, 2, 3,
              1, 2, 3, 4, 6, 3, 2, 4, 3, 2, 4, 5, 2, 3, 4]
    pairs = [([], []), ([], [1]), ([0], []), ([1], [1]), ([1, 1], [1]),
             ([2], [2, 2]), ([1, 2], [1, 2, 3]), ([3, 2, 1], [3, 2, 5]),
             ([1, 1, 3], [1, 1, 3]), ([4, 0, 2, 4], [4, 0, 1, 6])]
    pairs.extend((xs, lists[(i * 7 + 3) % len(lists)]) for i, xs in enumerate(lists) if i >= 8)
    mappings = [dict(zip('dbafgech', xs)) for xs in lists]
    return {
        'list': [(xs,) for xs in lists],
        'target': list(zip(lists, targets, strict=True)),
        'sorted_target': [(sorted(xs), n) for xs, n in zip(lists, targets, strict=True)],
        'steps': list(zip(lists, offsets, strict=True)),
        'size': list(zip(lists, widths, strict=True)),
        'pair': pairs,
        'sorted_pair': [(sorted(xs), sorted(ys)) for xs, ys in pairs],
        'text': [(s,) for s in texts],
        'mapping': [(m,) for m in mappings],
    }


def _slices(xs):
    return (xs[i:j] for i in range(len(xs)) for j in range(i + 1, len(xs) + 1))


def _groups(items, key, value):
    grouped = defaultdict(list)
    for item in items:
        grouped[key(item)].append(value(item))
    return dict(grouped)


def _largest_below_max(xs):
    return max((v for v in xs if v < max(xs)), default=None)


def _longest_word(s):
    best = ''
    for word in s.split():
        if len(word) > len(best):
            best = word
    return best


def _balanced(s):
    brackets = ''.join(c for c in s if c in '()')
    while '()' in brackets:
        brackets = brackets.replace('()', '')
    return not brackets


def _last_index(xs, value):
    return bisect_right(xs, value) - 1 if value in xs else -1


def _pair_map(xs, ys):
    result = {}
    for i in range(min(len(xs), len(ys))):
        result[xs[i]] = ys[i]
    return result


def _top_key(m):
    return min((k for k in m if m[k] == max(m.values())), default=None)


def _frequency_order(xs):
    ordered = sorted(set(xs))
    ordered.sort(key=xs.count, reverse=True)
    return ordered


def _mirror_text(s):
    chars = list(filter(str.isalnum, s.lower()))
    return all(a == b for a, b in zip(chars, reversed(chars)))


@dataclass(frozen=True)
class _Task:
    function: Callable
    inputs: str
    instruction: str
    reference: Callable
    broken: Callable | None = None


_TASKS = (
    _Task(first_occurrences, 'list', 'Return each distinct value once in first-seen order.',
          lambda xs: list(dict.fromkeys(xs))),
    _Task(prefix_sums, 'list', 'Return the cumulative sums, one per element.',
          lambda xs: list(accumulate(xs))),
    _Task(changes, 'list', 'For each adjacent pair return the second minus the first, in order.',
          lambda xs: [xs[i] - xs[i - 1] for i in range(1, len(xs))], broken_changes),
    _Task(first_drop, 'list', 'Return the first index where a value is smaller than its predecessor, or -1.',
          lambda xs: next((i for i, (a, b) in enumerate(pairwise(xs), 1) if a > b), -1),
          broken_first_drop),
    _Task(increasing_run, 'list', 'Return the length of the longest strictly increasing contiguous run, or 0 for empty input.',
          lambda xs: max((len(s) for s in _slices(xs) if s == sorted(set(s))), default=0),
          broken_increasing_run),
    _Task(runs, 'list', 'Encode each maximal run of equal adjacent values as (value, count) in a list.',
          lambda xs: [(v, len(list(g))) for v, g in groupby(xs)]),
    _Task(odd_squares, 'list', 'Return the squares of odd values, preserving order and repeats.',
          lambda xs: [v ** 2 for v in xs if abs(v) % 2 == 1]),
    _Task(best_gain, 'list', 'Return the largest later value minus an earlier value. Return 0 if no positive gain exists.',
          lambda xs: max([0] + [s[-1] - s[0] for s in _slices(xs)])),
    _Task(other_products, 'list', 'At each index return the product of all other elements. Use 1 for the empty product.',
          lambda xs: [prod(xs[:i] + xs[i + 1:]) for i in range(len(xs))]),
    _Task(runner_up, 'list', 'Return the second-largest distinct value, or None if there are fewer than two.',
          _largest_below_max, broken_runner_up),
    _Task(majority, 'list', 'Return the value occurring strictly more than half the time, or None.',
          lambda xs: next((v for v in xs if xs.count(v) > len(xs) // 2), None), broken_majority),
    _Task(peaks, 'list', 'Return indices of interior values strictly greater than both immediate neighbors, in order.',
          lambda xs: [i + 1 for i, (a, b, c) in enumerate(zip(xs, xs[1:], xs[2:])) if b > max(a, c)],
          broken_peaks),
    _Task(zeros_last, 'list', 'Move all zeros to the end, preserving the order of the other values.',
          lambda xs: sorted(xs, key=lambda v: v == 0)),
    _Task(pivot, 'list', 'Return the first index with equal sums strictly to its left and right, or -1.',
          lambda xs: next((i for i in range(len(xs)) if sum(xs[:i]) == sum(xs[i + 1:])), -1)),
    _Task(positions, 'list', 'Map each value to the increasing list of its indices. Use first-seen key order.',
          lambda xs: {v: [i for i, item in enumerate(xs) if item == v] for v in dict.fromkeys(xs)}),
    _Task(smallest_magnitude, 'list', 'Return the value nearest zero. Prefer the smaller value on ties. Return None for empty input.',
          lambda xs: min(sorted(xs), key=abs, default=None)),
    _Task(order_by_frequency, 'list', 'List distinct values by decreasing frequency, breaking ties by increasing value.',
          _frequency_order),
    _Task(alternating_sum, 'list', 'Return the alternating sum starting with plus. The empty sum is 0.',
          lambda xs: sum(v * (-1) ** i for i, v in enumerate(xs))),
    _Task(right_leaders, 'list', 'Keep values strictly greater than every value to their right, in original order. Include the last value.',
          lambda xs: [v for i, v in enumerate(xs) if all(v > w for w in xs[i + 1:])]),
    _Task(rotate_left, 'steps', 'Rotate left by steps positions with wraparound. Negative steps rotate right. Empty input returns [].',
          lambda xs, n: [xs[(i + n) % len(xs)] for i in range(len(xs))], broken_rotate_left),
    _Task(batches, 'size', 'Split values into successive lists of size elements. Keep a final short batch.',
          lambda xs, n: [list(v for _, v in group) for _, group in groupby(enumerate(xs), key=lambda p: p[0] // n)],
          broken_batches),
    _Task(best_window, 'size', 'Return the largest sum among contiguous slices of length size, or None if none fit.',
          lambda xs, n: max((sum(s) for s in _slices(xs) if len(s) == n), default=None)),
    _Task(pair_exists, 'target', 'Return True if two distinct indices have values summing to target, otherwise False.',
          lambda xs, n: any(a + b == n for i, a in enumerate(xs) for b in xs[i + 1:]), broken_pair_exists),
    _Task(count_ranges, 'target', 'Count nonempty contiguous slices with sum equal to target.',
          lambda xs, n: sum(sum(s) == n for s in _slices(xs))),
    _Task(lower_bound, 'sorted_target', 'Return the first index with value at least target, or len(values) if none.',
          bisect_left, broken_lower_bound),
    _Task(last_index, 'sorted_target', 'Return the last index containing target, or -1 if absent.', _last_index),
    _Task(merge_sorted, 'sorted_pair', 'Merge both lists into one ascending list, keeping duplicates.',
          lambda a, b: sorted(a + b)),
    _Task(interleave, 'pair', 'Alternate elements starting with left. Append any remainder from the longer list.',
          lambda a, b: [v for v in chain.from_iterable(zip_longest(a, b)) if v is not None],
          broken_interleave),
    _Task(common_values, 'pair', 'Return the distinct values present in both lists, in increasing order.',
          lambda a, b: sorted(v for v in dict.fromkeys(a) if v in b)),
    _Task(exclude_values, 'pair', 'Return the elements of left absent from right, in original order with duplicates.',
          lambda a, b: list(filter(lambda v: b.count(v) == 0, a))),
    _Task(dot, 'pair', 'Return the sum of pairwise products, stopping at the shorter length.',
          lambda a, b: sum(a[i] * b[i] for i in range(min(len(a), len(b))))),
    _Task(matching_prefix, 'pair', 'Return the longest common prefix as a list.',
          lambda a, b: max((a[:i] for i in range(len(a) + 1) if a[:i] == b[:i]), key=len)),
    _Task(pair_map, 'pair', 'Map left keys to right values by index up to the shorter length. Last value wins. Preserve first key order.',
          _pair_map),
    _Task(reverse_words, 'text', 'Reverse the word order and join with one space.',
          lambda s: ' '.join(reversed(s.split()))),
    _Task(initials, 'text', 'Join the first character of each word without separators. Preserve case.',
          lambda s: ''.join(c for i, c in enumerate(s) if not c.isspace() and (not i or s[i - 1].isspace()))),
    _Task(longest_word, 'text', 'Return the first longest word, or the empty string if there are no words.', _longest_word),
    _Task(word_lengths, 'text', 'Map each word length to its list of words, preserving input order, repeats and first key order.',
          lambda s: _groups(s.split(), len, lambda w: w)),
    _Task(first_unique, 'text', 'Return the first character appearing exactly once, including whitespace, or None. Preserve case.',
          lambda s: next((c for c in s if s.count(c) == 1), None)),
    _Task(digit_sum, 'text', 'Sum individual decimal digits, ignoring all other characters.',
          lambda s: sum(i * s.count(str(i)) for i in range(10))),
    _Task(balanced, 'text', 'Return whether parentheses are balanced and correctly nested. Ignore other characters.',
          _balanced, broken_balanced),
    _Task(remove_vowels, 'text', 'Remove a, e, i, o, u in either case and preserve everything else.',
          lambda s: s.translate(str.maketrans('', '', 'aeiouAEIOU')), broken_remove_vowels),
    _Task(squeeze, 'text', 'Replace each run of identical adjacent characters with one copy. Preserve case.',
          lambda s: ''.join(c for c, _ in groupby(s))),
    _Task(mirror_text, 'text', 'Return whether the letters and digits form a palindrome ignoring case. Empty counts as a palindrome.',
          _mirror_text),
    _Task(word_counts, 'text', 'Map lowercase words to counts in order of first appearance.',
          lambda s: dict(Counter(map(str.lower, s.split())))),
    _Task(reverse_groups, 'mapping', 'Map each distinct value to a list of keys with that value. Preserve first appearance and key order.',
          lambda m: {v: [k for k in m if m[k] == v] for v in dict.fromkeys(m.values())}),
    _Task(top_key, 'mapping', 'Return the key with greatest value. Prefer the lexicographically smallest key on ties. Return None if empty.',
          _top_key),
    _Task(nonnegative, 'mapping', 'Return a dictionary containing only entries with nonnegative values, in original order.',
          lambda m: dict(filter(lambda item: item[1] > -1, m.items())), broken_nonnegative),
    _Task(sorted_keys, 'mapping', 'List keys in ascending order of value, then alphabetically on ties.',
          lambda m: sorted(sorted(m), key=m.get)),
)


_DOMAINS = {
    'list': 'values is a list of integers.',
    'target': 'values is a list of integers and target is an integer.',
    'sorted_target': 'values is a nondecreasing list of integers. Use binary search for integer target.',
    'steps': 'values is a list of integers and steps is an integer.',
    'size': 'values is a list of integers and size is a positive integer.',
    'pair': 'left and right are lists of integers.',
    'sorted_pair': 'left and right are nondecreasing lists of integers. Use a linear merge.',
    'text': 'text is an ASCII string. Words are whitespace-separated.',
    'mapping': 'mapping is a dictionary with string keys and integer values.',
}


def _checked_call(task, args):
    """Compare displayed representations as well as values, including dict order."""
    original = deepcopy(args)
    expected = task.reference(*deepcopy(args))
    actual = task.function(*args)
    if args != original or repr(args) != repr(original):
        raise AssertionError(f'{task.function.__name__} modified {original!r}')
    if actual != expected or repr(actual) != repr(expected):
        raise AssertionError(f'{task.function.__name__}{args!r} gave {actual!r}, expected {expected!r}')
    return repr(actual)


def _examples_for(task, inputs):
    name = task.function.__name__
    signature = name + str(inspect.signature(task.function))
    source = inspect.getsource(task.function).strip()
    spec = f'{_DOMAINS[task.inputs]} {task.instruction} Leave inputs unchanged.'
    yield dict(family=name, kind='implement',
               prompt=f'Write Python function {signature}. {spec} Return only the function definition.',
               answer=source)

    failures = []
    for args in inputs:
        result = _checked_call(task, args)
        call = name + '(' + ', '.join(map(repr, args)) + ')'
        yield dict(family=name, kind='trace',
                   prompt=f'{source}\n\nGive only the output of print(repr({call})).',
                   answer=result)
        if task.broken:
            faulty = repr(task.broken(*deepcopy(args)))
            if faulty != result:
                failures.append((call, result, faulty))

    if task.broken:
        if not failures:
            raise AssertionError(f'No counterexample for {task.broken.__name__}')
        if inspect.signature(task.broken) != inspect.signature(task.function):
            raise AssertionError(f'Mismatched repair signature for {name}')
        broken = inspect.getsource(task.broken).strip().replace(task.broken.__name__, name, 1)
        call, expected, faulty = min(failures, key=lambda case: len(case[0]))
        prompt = (f'Fix this Python function. {spec}\n{broken}\n\n'
                  f'{call} should return {expected} but returns {faulty}. '
                  'Return only the corrected function definition.')
        yield dict(family=name, kind='repair', prompt=prompt, answer=source)


def examples():
    """Build fresh, deterministic rows, checking the underlying programs on every call."""
    cases = _cases()
    rows = [row for task in _TASKS for row in _examples_for(task, cases[task.inputs])]
    if len({row['prompt'] for row in rows}) != len(rows):
        raise AssertionError('Duplicate training prompt')
    Random(29).shuffle(rows)
    return rows


def verify():
    """Execute and check all examples and return JSON-compatible counts."""
    rows = examples()
    kinds = Counter(row['kind'] for row in rows)
    return {
        'families': len({row['family'] for row in rows}),
        'examples': len(rows),
        'by_kind': dict(sorted(kinds.items())),
        'reference_checks': kinds['trace'],
        'verified_repairs': kinds['repair'],
    }
