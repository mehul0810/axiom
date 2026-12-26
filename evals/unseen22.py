"""Paired holdout. Only prompt and id should be supplied to inference."""

import json

from evals import unseen19


def cases():
    """Return a fresh set, with each counterfactual immediately after its partner."""
    rows = []

    def add(suite, pair, prompt, expected, **fields):
        rows.append(dict(
            id=f"u22-{suite}-{len(rows) + 1:02d}", suite=suite, pair=pair,
            prompt=prompt, expected=expected, **fields,
        ))

    def ask(pair, template, variants, form="word"):
        for edit, answer in variants:
            add("instruction", pair, template.replace("~", edit), answer, form=form)

    ask("signups", "Kai has 9 signups, Bo has 7, and Uma has 12. List the names "
        "with ~ 9 signups in the order given. Return only a JSON array of strings.",
        [("at least", ["Kai", "Uma"]), ("more than", ["Uma"])], "json")

    ask("shift", "I worked from 08:45 to 11:15 and took one 20-minute break. "
        "How many minutes was that ~ the break? Reply only with the whole number.",
        [("including", 150), ("excluding", 130)], "integer")

    ask("shelf", "The shelf holds these books from left to right: Coral, River, "
        "Stone, Leaf, Ice. Which book is immediately ~ Stone? Give just its title.",
        [("to the left of", "River"), ("to the right of", "Leaf")])

    ask("flags", "The printer is offline and the scanner is online. Use the device "
        "names printer and scanner as lowercase keys. Set each value to true if "
        "that device is ~ and false otherwise. Return only a JSON object.",
        [("online", {"printer": False, "scanner": True}),
         ("offline", {"printer": True, "scanner": False})], "json")

    ask("trips", "A van carries up to 6 boxes per trip. We have 26 boxes. "
        "~ Reply with a single integer.",
        [("What is the minimum number of trips to take them all?", 5),
         ("How many trips can we make with a completely full van?", 4)], "integer")

    ask("address", "For the address orders@north.test, give only the part ~ "
        "the @ symbol. Exclude the symbol itself.",
        [("before", "orders"), ("after", "north.test")])

    ask("readings", "My readings in time order were 6, 2, 6, 9, 0, 4. Send the "
        "~ three readings in their original order as a JSON array of integers. "
        "No other text.", [("first", [6, 2, 6]), ("last", [9, 0, 4])], "json")

    ask("labels", "Rewrite the label 'Blue Lake 7' in lowercase, replacing each "
        "space with ~. Return just the new label without quotes.",
        [("a hyphen", "blue-lake-7"), ("an underscore", "blue_lake_7")], "literal")

    ask("priority", "The tickets are Elm (opened Tuesday, priority 2), Bay (opened "
        "Monday, priority 3), and Oak (opened Friday, priority 1). All are from "
        "the same week. If I take the ticket with ~ first, which one do I take? "
        "Give only its name.",
        [("the earliest opening day", "Bay"), ("the lowest priority number", "Oak")])

    ask("ledger", "A till starts with 50 coins. I add 12 and then pay out 7. "
        "Return only a JSON object with the lowercase key coins and the integer "
        "balance ~ the payout.",
        [("immediately before", {"coins": 62}), ("immediately after", {"coins": 55})],
        "json")

    def code(name, param, template, inputs, variants):
        for edit, expected in variants:
            task = template.replace("~", edit)
            prompt = (f"Write only a complete Python function def {name}({param}): "
                      f"using exactly this signature. {task}")
            add("implementation", name, prompt, expected, name=name, param=param,
                inputs=inputs)

    code("subtotal", "numbers", "Given a list of integers, return the sum of the "
         "~ values. Return 0 if none qualify.",
         [[], [0], [-3], [4], [1, 2, 1], [-6, 5, -1], [2, 2, -4], [-3, -3, 2, 5]],
         [("odd", [0, 0, -3, 0, 2, 4, 0, -1]),
          ("even", [0, 0, 0, 4, 2, -6, 0, 2])])

    code("locate_zero", "values", "Return the zero-based index of the ~ zero "
         "in the integer list values, or -1 if there is no zero.",
         [[], [0], [3], [0, 0], [3, 0, 5, 0], [-2, 0, -2], [0, -1, 0, 0], [8, 7, 0]],
         [("first", [-1, 0, -1, 0, 1, 1, 0, 2]),
          ("last", [-1, 0, -1, 1, 3, 1, 3, 2])])

    code("changes", "levels", "Given a list of integer levels, count how many "
         "readings are strictly ~ the immediately preceding reading. Return the count.",
         [[], [4], [3, 3], [4, 3, 2], [-3, -1, 0], [1, 3, 2, 2, 3],
          [5, 1, 0, 9, -1], [-2, -2, -4, -4, 2]],
         [("higher than", [0, 0, 0, 0, 2, 2, 1, 1]),
          ("lower than", [0, 0, 0, 2, 0, 1, 3, 1])])

    code("field", "line", "Return everything ~ the first colon in the string "
         "line, excluding that colon. Preserve spaces. If absent, return an empty string.",
         ["", "plain", ":", ":abc", "abc:", "a:b:c", " key : value ", "::a"],
         [("before", ["", "", "", "", "abc", "a", " key ", ""]),
          ("after", ["", "", "", "abc", "", "b:c", " value ", ":a"])])

    code("totals", "items", "Given a list of integers, return a list of the same "
         "length. At each index i put the sum of all items ~, including item i.",
         [[], [-5], [2, 3], [0, 1, 0], [1, -1, 3], [-2, -2, -2], [8, 0, -3, 2]],
         [("from the start through i",
           [[], [-5], [2, 5], [0, 1, 1], [1, 0, 3], [-2, -4, -6], [8, 8, 5, 7]]),
          ("from i to the end",
           [[], [-5], [5, 3], [1, 1, 0], [3, 2, 3], [-6, -4, -2], [7, -1, -1, 2]])])

    code("clean_code", "text", "Given an ASCII string, keep only the ~. Return "
         "them as a string in original order, preserving case and repetitions.",
         ["", "aB0", "123", " .!", "a a", "0-7-bC9", "ab2_z2.", "4\t3A\n"],
         [("letters", ["", "aB", "", "", "aa", "bC", "abz", "A"]),
          ("digits", ["", "0", "123", "", "", "079", "22", "43"])])

    code("limit", "scores", "Return a list with each integer score strictly ~ "
         "5 replaced by 5. Preserve all other scores and the original order.",
         [[], [5], [6], [-4], [7, 2, 0], [5, 8, 5], [-2, 6, 7, 3]],
         [("below", [[], [5], [6], [5], [7, 5, 5], [5, 8, 5], [5, 6, 7, 5]]),
          ("above", [[], [5], [5], [-4], [5, 2, 0], [5, 5, 5], [-2, 5, 5, 3]])])

    code("streak", "bits", "Given a string of zeros and ones, return the length "
         "of its longest uninterrupted run of ~. Return 0 if there is no such run.",
         ["", "0", "1", "000", "1110", "10001101", "0101", "10110000", "01111"],
         [("zeros", [0, 1, 0, 3, 1, 3, 1, 4, 1]),
          ("ones", [0, 0, 1, 0, 3, 2, 1, 2, 4])])

    code("unique_ids", "ids", "Given a list of integers, keep only the ~ occurrence "
         "of each value. Return the surviving entries as a list in their original order.",
         [[], [0], [2, 2], [1, 2, 1], [4, 3, 2], [3, 1, 2, 1, 3],
          [-1, 0, -1, 5], [2, 5, 2, 3, 5, 2]],
         [("first", [[], [0], [2], [1, 2], [4, 3, 2], [3, 1, 2], [-1, 0, 5], [2, 5, 3]]),
          ("last", [[], [0], [2], [2, 1], [4, 3, 2], [2, 1, 3], [0, -1, 5], [3, 5, 2]])])

    code("middle", "data", "Return the middle integer after sorting the nonempty "
         "integer list data in ascending order. For even lengths return the ~ of the "
         "two middle values.",
         [[6], [9, 2], [-5, -9], [2, 9, 1], [5, 5, 5, 6], [8, 6, -1, 0],
          [8, 5, 2, -2, 0, 6], [3, -4, 5, 2, 0]],
         [("smaller", [6, 2, -9, 2, 5, 0, 2, 2]),
          ("larger", [6, 9, -5, 2, 5, 6, 5, 2])])
    return rows


def _object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate key")
    return result


def _equal(actual, expected):
    # Python equality alone accepts True as 1 and 2.0 as 2.
    if type(actual) is not type(expected):
        return False
    if type(expected) is dict:
        return actual.keys() == expected.keys() and all(
            _equal(actual[key], value) for key, value in expected.items())
    if type(expected) is list:
        return len(actual) == len(expected) and all(
            _equal(a, b) for a, b in zip(actual, expected))
    return actual == expected


def grade(case, answer):
    if case["suite"] == "implementation":
        return unseen19.grade(case, answer)
    if type(answer) is not str or len(answer) > 8192:
        return False
    answer = answer.strip()
    expected = case["expected"]
    if case["form"] == "word":
        return answer.casefold() == expected.casefold()
    if case["form"] == "literal":
        return answer == expected
    if case["form"] == "integer":
        return answer == str(expected)
    try:
        return _equal(json.loads(answer, object_pairs_hook=_object), expected)
    except (ValueError, RecursionError):
        return False
