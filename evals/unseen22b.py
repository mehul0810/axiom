"""Second Nano 2.2 holdout. Supply only prompt and id to inference."""
from copy import deepcopy

from evals.unseen22 import grade as grade


# One change per pair. Keep the original instruction and isolated code graders.
_INSTRUCTIONS = (
    ("roster", "json", "June's team has Nia, Zed and Kit. Remy's team has Kit, Nia and Jay. "
     "From June's team select people who {} on Remy's team. Keep June's order. "
     "Return only a JSON array of their names as written.",
     ("also appear", ["Nia", "Kit"]), ("do not appear", ["Zed"])),
    ("timing", "integer", "A rehearsal lasts 75 minutes. It starts at 13:20. "
     "The photographer arrives at 14:10. How many minutes of the rehearsal {} "
     "at that moment? Answer with just the number.",
     ("remain", 25), ("have elapsed", 50)),
    ("finalist", "word", "Only contestants with a score of 8 or more qualify. "
     "Ivo scored 7 in 14 seconds, Ren scored 9 in 20 seconds and Luz scored 8 in 16 seconds. "
     "Among qualifiers, who had the {}? Give just the name.",
     ("shortest time", "Luz"), ("highest score", "Ren")),
    ("circuit", "json", "Switch A is on. Switch B is off. After toggling switch {} once, "
     "what is the new state of both switches? Give only a JSON object with keys A and B "
     "and boolean values where true means on.",
     ("B", {"A": True, "B": True}), ("A", {"A": False, "B": False})),
    ("code", "literal", "The tracking code is 'RF-07-28'. Replace only the {} two-digit "
     "group with XX. Keep everything else. Return just the edited code without quotes.",
     ("second", "RF-07-XX"), ("first", "RF-XX-28")),
    ("pitch", "integer", "A gardener plants one tree every 4 meters along a straight path "
     "24 meters long. She plants at the start and {}. How many trees does she plant? "
     "Give only the integer.",
     ("also at the end", 7), ("skips the spot at the end", 6)),
    ("parcel", "word", "A parcel went from Orin to Pia, then from Pia to Sol. "
     "Sol returned it to the person who sent it directly to him. Who {}? "
     "Write only the person's name.",
     ("sent the parcel first", "Orin"), ("has the parcel now", "Pia")),
    ("record", "json", "The notes say 'cedar 3, hazel 4, cedar 6, hazel 1'. "
     "For each tree give the {} number recorded for that tree. Reply only with a "
     "JSON object using the lowercase tree names as keys and integers as values.",
     ("smallest", {"cedar": 3, "hazel": 1}), ("largest", {"cedar": 6, "hazel": 4})),
    ("badge", "literal", "Format the name Uma Vale as a badge. Write the full {} name "
     "followed by a slash and the uppercase initial of the other name. Preserve case "
     "in the full name. No spaces or other text.",
     ("last", "Vale/U"), ("first", "Uma/V")),
    ("seating", "json", "Seats in a row are numbered 1 to 9. Seats 2, 3 and 6 are reserved. "
     "List only the unreserved seats that {} immediately beside a reserved seat. "
     "Use a JSON array of integers in ascending order, with no explanation.",
     ("are not", [8, 9]), ("are", [1, 4, 5, 7])),
)

# Expected outputs are literal tables, never computed from the implementation under test.
_PROGRAMS = (
    ("band", "readings", [[], [1], [4], [1, 4], [0, 2, 5], [1, 2, 3, 4],
                          [-7, 1, 1, 2], [4, 2, 4], [8, 7, 3, 3], [4, 1, 0, 5, 3]],
     "Count the integers in the input list that lie between 1 and 4, {} both endpoints. "
     "Return the count.",
     ("including", [0, 1, 1, 2, 1, 4, 3, 3, 2, 3]),
     ("excluding", [0, 0, 0, 0, 1, 2, 1, 1, 2, 1])),
    ("edges", "words", ["", "   ", "A", "to", "Ab cD", " ice  cream ", "a! b? z",
                        "Tree\tleaf", "sky\nRED", "one 2 two"],
     "Split the string on whitespace, treating punctuation as part of a word. "
     "Join the {} character of every word in order with no separator. "
     "Return the resulting string, preserving case. No words gives an empty string.",
     ("last", ["", "", "A", "o", "bD", "em", "!?z", "ef", "yD", "e2o"]),
     ("first", ["", "", "A", "t", "Ac", "ic", "abz", "Tl", "sR", "o2t"])),
    ("steps", "heights", [[], [2], [3, 3], [0, 4], [-1, 5, 1], [4, 8, -1, 0],
                          [2, 2, 3, 3], [9, 7, 4], [-4, -3, -8], [3, 1, 3, 1]],
     "For a list of integer heights, find the absolute difference for each adjacent pair. "
     "Return the {} such difference, or 0 when there is no pair.",
     ("largest", [0, 0, 0, 4, 6, 9, 1, 3, 5, 2]),
     ("smallest", [0, 0, 0, 4, 4, 1, 0, 2, 1, 2])),
    ("dispatch", "loads", [[], [2], [-3], [5, 1], [2, 2, 3], [1, 7, 4, -2],
                           [-5, -2, -6], [3, 0, -5, 3], [9, 2, 9, 2, 9], [4, 5, -1, 1]],
     "Return the sum of the two {} entries in the integer list. Count repeats separately. "
     "If there are fewer than two entries, sum all entries, using 0 for an empty list.",
     ("smallest", [0, 2, -3, 6, 4, -1, -11, -5, 4, 0]),
     ("largest", [0, 2, -3, 6, 5, 11, -7, 6, 18, 9])),
    ("highlight", "phrase", ["", "a", "Bc", "zAa", "AAabc", "xyZt", " 7A", "a b C",
                             "mix-ED", "a!1kB"],
     "In the ASCII string, uppercase characters at {} zero-based indices and lowercase "
     "characters at all other indices. Count every character, including spaces. Return the new string.",
     ("even", ["", "A", "Bc", "ZaA", "AaAbC", "XyZt", " 7A", "A B C", "MiX-Ed", "A!1kB"]),
     ("odd", ["", "a", "bC", "zAa", "aAaBc", "xYzT", " 7a", "a b c", "mIx-eD", "a!1Kb"])),
    ("bundle", "costs", [[], [1], [4, 1], [1, 4, 9], [2, 3, 4, 5], [0, -1, 2, -3, 4],
                         [-2, -2, 0], [4, 4, 4, 4], [7, 0, -4, 2], [2, 1, 0, 4, 1, 2]],
     "Group the integer list into consecutive non-overlapping pairs starting at index zero. "
     "For each pair keep the {} value, keeping one copy for a tie. Return the list in pair order. "
     "Discard any unpaired tail.",
     ("larger", [[], [], [4], [4], [3, 5], [0, 2], [-2], [4, 4], [7, 2], [2, 4, 2]]),
     ("smaller", [[], [], [1], [1], [2, 4], [-1, -3], [-2], [4, 4], [0, -4], [1, 0, 1]])),
    ("windows", "message", ["", "a", "ab", "aA", "aab", "aaa", "abbba", "a a", "ABA", "aaBBaa"],
     "In the string, count adjacent character pairs whose two characters are {}. "
     "Count overlapping pairs, compare case sensitively and return the count.",
     ("different", [0, 0, 1, 1, 1, 0, 2, 2, 2, 2]),
     ("identical", [0, 0, 0, 0, 1, 2, 2, 0, 0, 3])),
    ("ruler", "points", [[], [4], [5, 0], [4, 5, 4], [7, 1, 2], [3, 3, 3],
                         [-4, -2, -8], [4, 0, -2, 3], [1, -1, 0], [2, 6, 6, 5]],
     "Return a list of the absolute distances of all integers in points from the {} value "
     "in that list. Preserve input order and return an empty list for an empty input.",
     ("minimum", [[], [0], [5, 0], [0, 1, 0], [6, 0, 1], [0, 0, 0],
                  [4, 6, 0], [6, 2, 0, 5], [2, 0, 1], [0, 4, 4, 3]]),
     ("maximum", [[], [0], [0, 5], [1, 0, 1], [0, 6, 5], [0, 0, 0],
                  [2, 0, 6], [0, 4, 6, 1], [0, 2, 1], [4, 0, 0, 1]])),
    ("tokens", "record", ["", "|", "A", "a|b", "a||b|", " A |B|C ", "|||", "|a|",
                          "a| |b", "A||C||D"],
     "Split the string at each vertical bar. Do not trim any spaces. Return the number of "
     "{} fields. An empty string contains one empty field.",
     ("empty", [1, 2, 0, 0, 2, 0, 4, 2, 0, 2]),
     ("nonempty", [0, 0, 1, 2, 2, 3, 0, 1, 3, 3])),
    ("interleave", "data", [[], [0], [1, 2], [1, -2, 3], [3, 3], [8, 0, -1, 7],
                            [-2, -2, 1], [2, 1, 0, 4, 5], [7, -7], [0, 0, 0]],
     "Insert one zero {} each entry of this list of integers, even if the entry itself is "
     "zero. Preserve the input order and return the resulting list.",
     ("after", [[], [0, 0], [1, 0, 2, 0], [1, 0, -2, 0, 3, 0], [3, 0, 3, 0],
                [8, 0, 0, 0, -1, 0, 7, 0], [-2, 0, -2, 0, 1, 0], [2, 0, 1, 0, 0, 0, 4, 0, 5, 0],
                [7, 0, -7, 0], [0, 0, 0, 0, 0, 0]]),
     ("before", [[], [0, 0], [0, 1, 0, 2], [0, 1, 0, -2, 0, 3], [0, 3, 0, 3],
                 [0, 8, 0, 0, 0, -1, 0, 7], [0, -2, 0, -2, 0, 1], [0, 2, 0, 1, 0, 0, 0, 4, 0, 5],
                 [0, 7, 0, -7], [0, 0, 0, 0, 0, 0]])),
)


def cases():
    """Produce adjacent pairs with distinct mutable inputs and output tables."""
    rows = []
    for pair, form, template, *variants in _INSTRUCTIONS:
        for change, expected in variants:
            rows.append(dict(suite="instruction", pair=pair, form=form,
                             prompt=template.format(change), expected=deepcopy(expected)))
    for name, param, inputs, template, *variants in _PROGRAMS:
        for change, expected in variants:
            prompt = (f"Give only the Python function def {name}({param}): with that exact signature. "
                      + template.format(change))
            rows.append(dict(suite="implementation", pair=name, name=name, param=param,
                             prompt=prompt, inputs=deepcopy(inputs), expected=deepcopy(expected)))
    for i, case in enumerate(rows, 1):
        case["id"] = f'u22b-{case["suite"]}-{i:02d}'
    return rows
