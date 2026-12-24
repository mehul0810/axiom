"""Fixed, independently authored follow-up evaluation. No model outputs used."""

from dataclasses import replace

from evals.workflow_cases import chat, js, py, reason


def _conversation(name, first, second, followup, expected):
    case = chat(name, first, followup, expected)
    return replace(case, history=case.history + ((second, "Understood."),))


CASES = [
    reason(
        "fresh29_decimal",
        "What is (12.6 - 4.2) / 0.7 + 1.5? Write the answer with one decimal place.",
        "13.5",
    ),
    reason(
        "fresh29_ribbon",
        "Ribbon costs the same per metre. Four metres cost 14 dollars. "
        "How many dollars do six metres cost? Give the number in digits.",
        "21",
    ),
    reason(
        "fresh29_arrival",
        "A bus leaves at 23:42 and travels for 53 minutes. "
        "What time does it arrive? Use a 24-hour clock in HH:MM format.",
        "00:35",
    ),
    reason(
        "fresh29_packing",
        "A box holds at most 7 jars. What is the minimum number of boxes "
        "needed to pack 30 jars? Use digits.",
        "5",
    ),
    reason(
        "fresh29_order",
        "Three parcels P, Q and R arrive one at a time. R arrives before P. "
        "Q arrives after P. Which arrives second? Give the single uppercase letter.",
        "P",
    ),
    reason(
        "fresh29_entry",
        "Entry requires a ticket and either a blue or a green badge. "
        "Ava has a ticket and a red badge. Kai has a ticket and a blue badge. "
        "Ben has a green badge and no ticket. Who meets the rule? "
        "Give the name exactly as shown.",
        "Kai",
    ),
    _conversation(
        "fresh29_route",
        "Remember my route in order: field, lake, mine, tower.",
        "Replace the lake stop with mill. Keep the other stops in place.",
        "Drop the last stop and return only the remaining route in lowercase, "
        "joined with / and no spaces.",
        "field/mill/mine",
    ),
    _conversation(
        "fresh29_pickup",
        "My pickup city is Lima and my ticket code is 0042. When I ask for my "
        "label, give only the uppercase city, a slash and the exact code, without spaces.",
        "Change my pickup city to Kobe.",
        "Print my current label.",
        "KOBE/0042",
    ),
    _conversation(
        "fresh29_status",
        "Remember my status codes: mint means open, amber means pending, slate means closed.",
        "When decoding, write the status words in uppercase and join them with "
        "a plus sign without spaces. Keep the order I give you.",
        "Decode slate, mint. Return only the result.",
        "CLOSED+OPEN",
    ),
    py(
        "fresh29_runs",
        "Define compact_runs(values) for a list of integers. Return a new list "
        "with each consecutive run of equal numbers reduced to one number. "
        "Preserve the order and leave the input unchanged.",
        """assert compact_runs([]) == []
assert compact_runs([5]) == [5]
assert compact_runs([0, 0, 0, 0]) == [0]
src = [3, 3, 0, 0, -4, 3, 3]
assert compact_runs(src) == [3, 0, -4, 3]
assert src == [3, 3, 0, 0, -4, 3, 3]
src = [8, 1, 8]
out = compact_runs(src)
assert out == [8, 1, 8] and out is not src""",
        """def compact_runs(values):
    result = []
    for value in values:
        if not result or result[-1] != value:
            result.append(value)
    return result""",
    ),
    py(
        "fresh29_below",
        "Define best_below(values, limit). Given a list of integers and an "
        "integer limit, return the largest value strictly less than the limit, "
        "or None if there is no such value.",
        """assert best_below([], 2) is None
assert best_below([6, 3, 9], 3) is None
assert best_below([8, 1, 5, 6, 4], 6) == 5
assert best_below([-7, -3, -3, 0], 0) == -3
assert best_below([0, -2, 4], 1) == 0""",
        """def best_below(values, limit):
    return max((v for v in values if v < limit), default=None)""",
    ),
    py(
        "fresh29_initials",
        "Define initials(text) for a string of English letters and whitespace. "
        "Return the uppercase first letter of each whitespace-separated word "
        "joined into one string. Return an empty string for no words.",
        """assert initials('') == ''
assert initials('   ') == ''
assert initials('mango') == 'M'
assert initials('  blue   Berry mix ') == 'BBM'
assert initials('a\\tnew\\nidea') == 'ANI'""",
        """def initials(text):
    return ''.join(word[0].upper() for word in text.split())""",
    ),
    js(
        "fresh29_rotate",
        "function rotateLeft(items, k). Return a new array of integers rotated "
        "left by k places, wrapping moved elements to the end. k is a nonnegative "
        "integer and may exceed the length. Leave items unchanged. "
        "An empty array rotates to an empty array.",
        """check(rotateLeft([], 3), []);
check(rotateLeft([9], 4), [9]);
const src = [5, 7, 3, 5];
check(rotateLeft(src, 5), [7, 3, 5, 5]);
check(src, [5, 7, 3, 5]);
check(rotateLeft([1, 2, 3, 4, 5], 2), [3, 4, 5, 1, 2]);
const out = rotateLeft(src, 0);
check(out, [5, 7, 3, 5]);
check(out === src, false);""",
        """function rotateLeft(items, k) {
  if (!items.length) return [];
  const offset = k % items.length;
  return items.slice(offset).concat(items.slice(0, offset));
}""",
    ),
    js(
        "fresh29_seats",
        "function openSeats(capacity, groups). Given a nonnegative integer "
        "seating capacity and an array of nonnegative integer group sizes, "
        "return the number of seats left after seating as many people as possible. "
        "Groups may split. Return zero when demand exceeds capacity.",
        """check(openSeats(8, []), 8);
check(openSeats(12, [2, 0, 3, 2]), 5);
check(openSeats(7, [4, 3]), 0);
check(openSeats(4, [2, 5]), 0);
check(openSeats(0, [1]), 0);""",
        """function openSeats(capacity, groups) {
  const demand = groups.reduce((sum, size) => sum + size, 0);
  return Math.max(0, capacity - demand);
}""",
    ),
    js(
        "fresh29_suffix",
        "function countSuffix(names, suffix). Count how many strings in the "
        "array names end with the literal string suffix. Matching is case-sensitive. "
        "Count duplicates separately. An empty suffix matches every string.",
        """check(countSuffix([], 'a'), 0);
check(countSuffix(['kit', 'kIT', 'it', 'item', 'kit'], 'it'), 3);
check(countSuffix(['a.b', 'abb', '.b', 'b'], '.b'), 2);
check(countSuffix(['', 'a', 'xyz'], ''), 3);
check(countSuffix(['ant', 'bee'], 'longer'), 0);""",
        """function countSuffix(names, suffix) {
  return names.filter(name => name.endsWith(suffix)).length;
}""",
    ),
]
