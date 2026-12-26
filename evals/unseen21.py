"""Independent paired assessment for Nano 2.1. Reserve exclusively for evaluation."""

from copy import deepcopy

from evals.unseen19 import grade as grade


_INSTRUCTIONS = (
    ("A repair ticket lists the device as 'radio', the fault as 'buzz' and the fix as 'shield'. "
     "Send only the {} followed by a colon, a space and the device. Omit quotation marks.",
     ("fix", "shield: radio"), ("fault", "buzz: radio")),
    ("In this list, positions start at 1: maple, lime, pine, beech, fir. "
     "Copy the entries at {} positions in order. Use one entry per line with no bullets or extra text.",
     ("even", "lime\nbeech"), ("odd", "maple\npine\nfir")),
    ("The café sells buns for 3 coins and rolls for 5 coins. A customer buys two buns and a roll "
     "and hands over 20 coins. Fill in 'coins=N' with the {}. Reply only with the filled template.",
     ("total cost", "coins=11"), ("change due", "coins=9")),
    ("Label each occurrence of 'cat' in 'cat and catfish saw a cat' by capitalizing it, "
     "{} Keep all other characters. Return just the revised text without quotes.",
     ("including inside longer words.", "CAT and CATfish saw a CAT"),
     ("but only as a whole word.", "CAT and catfish saw a CAT")),
    ("An event record has these fields: city Oslo, day 6, month 11. "
     "Respond with just a compact JSON object containing the key \"city\" first and the key "
     "\"{}\" second. Use a number for the numeric field and no spaces.",
     ("month", '{"city":"Oslo","month":11}'), ("day", '{"city":"Oslo","day":6}')),
    ("Write only the letters from 'D7n3B8m' immediately {} a digit, in the order they appear. "
     "Preserve case and leave no gaps.",
     ("after", "nBm"), ("before", "DnB")),
    ("The crate manifest reads 'wax:3; silk:7; chalk:2; wire:4'. "
     "Report the material names in order of {} quantity. Give only a JSON array of strings without spaces.",
     ("increasing", '["chalk","wax","wire","silk"]'),
     ("decreasing", '["silk","wire","wax","chalk"]')),
    ("Each courier serves one zone. Lia serves East and Moe serves West. Bo and Lia swap zones, "
     "then Bo and Moe swap zones. Bo started in North. Which zone does {} serve at the end? "
     "Reply only with the zone as written.",
     ("Moe", "East"), ("Lia", "North")),
    ("The book spine says 'Tides and Stars'. Put a single hyphen {} each space in that title. "
     "Respond with the edited title alone, without quotes.",
     ("in place of", "Tides-and-Stars"), ("immediately before", "Tides- and- Stars")),
    ("A permit runs from Tuesday through Saturday inclusive. The office is closed on Wednesday and "
     "Saturday and open every other day. List only the days covered by the permit when the office "
     "is {}, in calendar order. Separate full weekday names with a comma and one space.",
     ("closed", "Wednesday, Saturday"), ("open", "Tuesday, Thursday, Friday")),
)


# One signature, one set of inputs and two conflicting requirements per pair.
_PROGRAMS = (
    ("clock_part", "minutes", [0, 1, 59, 60, 61, 129, 1440, 1505],
     "Implement {signature} in Python. The argument is a nonnegative integer duration in minutes. "
     "Return the integer number of {}. Supply only the function definition.",
     ("whole hours in that duration", [0, 0, 0, 1, 1, 2, 24, 25]),
     ("minutes left after removing all whole hours", [0, 1, 59, 0, 1, 9, 0, 5])),
    ("unseal", "stamp", ["", "X", "xx", "XXpXX", "X X", "pX", "Xy", "XX"],
     "Please write only one Python function, {signature}. If the string has an uppercase X at its {} "
     "end, remove exactly one X there. Otherwise leave the string unchanged. Return the string.",
     ("right", ["", "", "xx", "XXpX", "X ", "p", "Xy", "X"]),
     ("left", ["", "", "xx", "XpXX", " X", "pX", "y", "X"])),
    ("row_gap", "marks", [[1], [9, 3], [2, -3, 7], [4, 4, 4], [8, 11, 8], [-5, 0, -2]],
     "Write the complete Python definition of {signature}. From a nonempty list of integers return "
     "the {} as a signed integer. No extra text.",
     ("first entry minus the last entry", [0, 6, -5, 0, 0, -3]),
     ("last entry minus the first entry", [0, -6, 5, 0, 0, 3])),
    ("stitch", "phrase", ["", "a", "XY", "cat", "four", "  x ", "ab\tcd", "Echo!"],
     "I need a Python function named {signature}. Insert a single slash {} of a string. "
     "Leave an empty string unchanged. Return the result. Give just the definition.",
     ("after the first character", ["", "a/", "X/Y", "c/at", "f/our", " / x ", "a/b\tcd", "E/cho!"]),
     ("before the last character", ["", "/a", "X/Y", "ca/t", "fou/r", "  x/ ", "ab\tc/d", "Echo/!"])),
    ("lane_ids", "entries", [[], [1], [0], [2, 0, 3, 0], [-4, -2, 0], [0, 0, 0], [4, 8, 1]],
     "Given a list of integers, return a list of all zero-based indices whose value is {}, "
     "in ascending index order. Submit just the Python function {signature}.",
     ("zero", [[], [], [0], [1, 3], [2], [0, 1, 2], []]),
     ("nonzero", [[], [0], [], [0, 2], [0, 1], [], [0, 1, 2]])),
    ("fare", "miles", [0, 1, 2, 3, 4, 5, 12],
     "Create a Python function {signature} for a trip of a nonnegative integer number of miles. "
     "Charge 4 coins for each of the first {} miles traveled, then 1 coin for each additional mile. "
     "Return the total as an integer. Output the function alone.",
     ("two", [0, 4, 8, 9, 10, 11, 18]), ("four", [0, 4, 8, 12, 16, 17, 24])),
    ("fold_spaces", "message", ["", "  ", " xy ", "x\ty", "a b  c", "\na  b\t", "A-B", " a\n b "],
     "Python only. Define {signature} to return the string with {} replaced by one hyphen. "
     "Do not trim the ends. Output only the complete function.",
     ("each literal space", ["", "--", "-xy-", "x\ty", "a-b--c", "\na--b\t", "A-B", "-a\n-b-"]),
     ("each contiguous run of whitespace", ["", "-", "-xy-", "x-y", "a-b-c", "-a-b-", "A-B", "-a-b-"])),
    ("double_hits", "tickets", [[], [2], [1, 1], [3, 2, 3], [4, 4, 4, 2, 2], [0, -1, 0, -1, 8], [6, 7, 9]],
     "Can you implement {signature} in Python? From a list of integer tickets keep only numbers that occur "
     "{} in the whole list. Return the retained entries in input order, preserving all copies. Code only.",
     ("exactly once", [[], [2], [], [2], [], [8], [6, 7, 9]]),
     ("exactly twice", [[], [], [1, 1], [3, 3], [2, 2], [0, -1, 0, -1], []])),
    ("pulse", "samples", [[], [0], [6], [2, 5, 3], [3, -3, 0], [8, 8, 8, 8], [-4, 1, 2, -2]],
     "For an integer list, return a new list of running totals in the same order. "
     "At each position report the total {} adding that entry. Begin at zero. "
     "Reply with only the Python definition for {signature}.",
     ("before", [[], [0], [0], [0, 2, 7], [0, 3, 0], [0, 8, 16, 24], [0, -4, -3, -1]]),
     ("after", [[], [0], [6], [2, 7, 10], [3, 0, 0], [8, 16, 24, 32], [-4, -3, -1, -3]])),
    ("signal_word", "note", ["", "   ", "one", "a bb c", "bee go cat", "  Up\tby now ", "owl\nfox bat", "a!  b!"],
     "Write {signature} in Python. Split the string into words on whitespace, retaining punctuation. "
     "Return the longest word or an empty string if there are none. On a tie use the {} "
     "of the longest words. Give only the function definition.",
     ("last", ["", "", "one", "bb", "cat", "now", "bat", "b!"]),
     ("first", ["", "", "one", "bb", "bee", "now", "owl", "a!"])),
)


def cases():
    """Return adjacent contrast pairs without sharing any mutable probes."""
    rows = []
    for prompt, *variants in _INSTRUCTIONS:
        for phrase, expected in variants:
            rows.append(dict(suite="instruction", prompt=prompt.format(phrase), expected=expected))
    for name, param, inputs, spec, *variants in _PROGRAMS:
        signature = f"{name}({param})"
        for phrase, outputs in variants:
            rows.append(dict(suite="implementation", prompt=spec.format(phrase, signature=signature), name=name, param=param,
                             inputs=deepcopy(inputs), expected=deepcopy(outputs)))
    for index, row in enumerate(rows, 1):
        row["id"] = f"unseen21-{index:02d}"
    return rows
