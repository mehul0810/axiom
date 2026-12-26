"""Paired Nano 2.3 holdout. Expose only id and prompt to inference."""
from copy import deepcopy

from evals.unseen22 import grade as grade


_INSTRUCTIONS = (
    ("routes", "word", "Three buses leave at 09:00. Red takes 34 minutes, Blue takes 22 "
     "and Gold takes 28. Blue is cancelled today. Which bus still running will arrive "
     "{}? Reply only with the color.",
     ("last", "Red"), ("first", "Gold")),
    ("trays", "json", "The red tray holds 8 bolts and the blue tray holds 5. Move 3 bolts "
     "from the {} tray to the other one. Return only a JSON object with lowercase keys "
     "red and blue and the new integer counts.",
     ("red", {"red": 5, "blue": 8}), ("blue", {"red": 11, "blue": 2})),
    ("tickets", "integer", "I buy 4 museum tickets at 12 dollars each. A discount of "
     "3 dollars applies {}. How many dollars do I pay in total? Give just the integer.",
     ("to the whole order once", 45), ("to each ticket", 36)),
    ("filename", "literal", "The file is called Lake.View.JPG. Convert only the part "
     "{} the final dot to lowercase. Preserve all other characters, including the dots. "
     "Give just the resulting filename without quotes.",
     ("after", "Lake.View.jpg"), ("before", "lake.view.JPG")),
    ("menu", "json", "The menu lists soup (hot, mild), rice (hot, spicy), salad (cold, "
     "mild) and salsa (cold, spicy). I want dishes that are hot {} spicy. "
     "Return only a JSON array of lowercase dish names in menu order.",
     ("but not", ["soup"]), ("and also", ["rice"])),
    ("sharing", "integer", "Four friends share 38 stickers as evenly as possible, each "
     "receiving the same whole number of stickers. How many stickers {}? "
     "Answer with just the integer.",
     ("are left over", 2), ("does each friend get", 9)),
    ("folders", "json", "Folder A is shared with Jo and Lee. Folder B is shared with Lee "
     "only. Can {} access each folder through these shares? Reply only with a JSON object "
     "using keys A and B, with true for access and false otherwise.",
     ("Lee", {"A": True, "B": True}), ("Jo", {"A": True, "B": False})),
    ("queue", "word", "The queue from front to back is Miko, Sal, Ari, Dee. Sal steps "
     "out and rejoins at the back. Who is now {} in line? Return just the name.",
     ("third", "Dee"), ("second", "Ari")),
    ("date", "literal", "Write 7 March 2025 in {} format. Use two digits for both day "
     "and month and four digits for the year. Return just the formatted date.",
     ("DD/MM/YYYY", "07/03/2025"), ("MM/DD/YYYY", "03/07/2025")),
    ("podium", "json", "In a race Fox finished in 42 seconds, Lynx in 35, Otter in 39 "
     "and Owl in 46. Give the two {} runners in order of finish, earlier finisher first. "
     "Return only a JSON array of names as written.",
     ("slowest", ["Fox", "Owl"]), ("fastest", ["Lynx", "Otter"])),
)


# The expected tables are independent of the reference functions in the tests.
_PROGRAMS = (
    ("rotate", "slots", [[], [4], [2, 7], [1, 2, 3], [4, 4, 0], [-2, 6, 1, 5],
                         [3, 0, 3], [0, 0, 0], [7, -1, 0, 9, 3], [1, 2, 1, 2]],
     "Rotate the integer list one place to the {}, wrapping the displaced entry around "
     "to the other end. Return the rotated list, or an empty list for empty input.",
     ("left", [[], [4], [7, 2], [2, 3, 1], [4, 0, 4], [6, 1, 5, -2],
               [0, 3, 3], [0, 0, 0], [-1, 0, 9, 3, 7], [2, 1, 2, 1]]),
     ("right", [[], [4], [7, 2], [3, 1, 2], [0, 4, 4], [5, -2, 6, 1],
                [3, 3, 0], [0, 0, 0], [3, 7, -1, 0, 9], [2, 1, 2, 1]])),
    ("padding", "text", ["", ".", "...", "abc", "a..", "..B", ".x..", " . .", "..a.b.", "a..b"],
     "Return the number of consecutive periods at the {} of this string. Count only "
     "periods touching that edge in an unbroken run. If there are none, return 0.",
     ("end", [0, 1, 3, 0, 2, 0, 2, 1, 1, 0]),
     ("start", [0, 1, 3, 0, 0, 2, 1, 0, 2, 0])),
    ("best_day", "sales", [[7], [3, 3], [2, 9], [4, 1, 4], [-3, -1, -2], [0, 0, 0],
                           [5, 8, 8, 1], [-1, -1, -3], [8, 3, 2, 6], [1, 4, 4, 2, 4]],
     "Given a nonempty list of integer daily sales, return the zero-based index of the "
     "maximum. If tied, choose the {} day with that maximum.",
     ("earliest", [0, 0, 1, 0, 1, 0, 1, 0, 0, 1]),
     ("latest", [0, 1, 1, 2, 1, 2, 2, 1, 0, 4])),
    ("arrange", "line", ["", "   ", "Bee", "one a", "two red x", "X  y zzz", "Hi!\ta bb",
                        "on\nthe mat", "sun or moon", "a xx b ccc"],
     "Split the string on whitespace. Sort the words by length, {} first. Keep the "
     "original order for ties. Return the words joined by single spaces, preserving case "
     "and punctuation. For no words return an empty string.",
     ("longest", ["", "", "Bee", "one a", "two red x", "zzz X y", "Hi! bb a",
                  "the mat on", "moon sun or", "ccc xx a b"]),
     ("shortest", ["", "", "Bee", "a one", "x two red", "X y zzz", "a bb Hi!",
                   "on the mat", "or sun moon", "a b xx ccc"])),
    ("audit", "ids", [[], [7], [3, 3], [1, 2], [0, 0, 0], [3, 1, 2, 1], [-1, 2, -1, 2],
                      [0, 3, 3, 1, 0, 2], [-3, -3, 5, 5, 5, 5], [1, 2, 1, 1, 3, 4]],
     "Return the number of distinct integer IDs that occur {} in the list. Each "
     "qualifying ID contributes just one to the count.",
     ("more than once", [0, 0, 1, 0, 1, 1, 2, 2, 2, 1]),
     ("exactly once", [0, 1, 0, 2, 0, 2, 0, 2, 0, 3])),
    ("deltas", "levels", [[], [8], [2, 2], [4, 1], [0, 7, 3], [-4, -1, -6],
                          [5, 5, -3, 2], [2, 3, 4, 5], [0, -2, 0], [1, 3, 2, 2, 4]],
     "For each overlapping adjacent pair in the list of integers, compute {}. "
     "Return the differences as a list in pair order. With fewer than two entries return [].",
     ("the second minus the first", [[], [], [0], [-3], [7, -4], [3, -5],
                                     [0, -8, 5], [1, 1, 1], [-2, 2], [2, -1, 0, 2]]),
     ("the first minus the second", [[], [], [0], [3], [-7, 4], [-3, 5],
                                     [0, 8, -5], [-1, -1, -1], [2, -2], [-2, 1, 0, -2]])),
    ("mask", "code", ["", "A", "BC", "abc", "1234", "X y z", "!35", "aa.bb", "*c12", "  98-1"],
     "Keep the {} two characters of the string visible, replacing each other character "
     "with one asterisk. Count spaces too. Return the masked string, leaving strings "
     "of length two or less unchanged.",
     ("last", ["", "A", "BC", "*bc", "**34", "*** z", "*35", "***bb", "**12", "****-1"]),
     ("first", ["", "A", "BC", "ab*", "12**", "X ***", "!3*", "aa***", "*c**", "  ****"])),
    ("balance", "amounts", [[], [6], [-2], [0], [-2, 2], [9, 0, -8], [4, -7, 7, 2],
                            [-9, -3, -1], [3, 0, -2, 3], [-1, 1, 0, 0, 5]],
     "Starting with zero, apply each integer in the list as a signed change to a balance. "
     "Return the {} balance reached, including the initial zero among the candidates.",
     ("highest", [0, 6, 0, 0, 0, 9, 6, 0, 4, 5]),
     ("lowest", [0, 0, -2, 0, -2, 0, -3, -13, 0, -1])),
    ("sample", "temperatures", [[], [4], [-4], [0], [3, 6, 9], [4, 4, 2, 3], [-5, -2, 0],
                                 [1, 0, -1, 2, 0], [2, 7, 7, 2], [-1, -2, -3, -4, -5, -6]],
     "Return the sum of temperatures at {} zero-based indices in the list of integers. "
     "If no such indices exist return 0.",
     ("odd", [0, 0, 0, 0, 6, 7, -2, 2, 9, -12]),
     ("even", [0, 4, -4, 0, 12, 6, -5, 0, 9, -9])),
    ("segments", "path", ["", "/", "a", "x/y", "/a/b/", "aa//bb/cc", "///", " /a/b ",
                          "home/user/LOG", "//a:b/xy"],
     "Split the string at each slash and ignore empty parts. Return the {} nonempty "
     "part as written, including any spaces. If no such part exists return an empty string.",
     ("first", ["", "", "a", "x", "a", "aa", "", " ", "home", "a:b"]),
     ("last", ["", "", "a", "y", "b", "cc", "", "b ", "LOG", "xy"])),
)


def cases():
    """Produce independent rows in stable order, with paired prompts adjacent."""
    rows = []
    for pair, form, template, *variants in _INSTRUCTIONS:
        for change, expected in variants:
            rows.append(dict(suite="instruction", pair=pair, form=form,
                             prompt=template.format(change), expected=deepcopy(expected)))
    for name, param, inputs, template, *variants in _PROGRAMS:
        for change, expected in variants:
            prompt = (f"Write only the complete Python function def {name}({param}): "
                      "using this exact signature. " + template.format(change))
            rows.append(dict(suite="implementation", pair=name, name=name, param=param,
                             prompt=prompt, inputs=deepcopy(inputs), expected=deepcopy(expected)))
    for i, case in enumerate(rows, 1):
        case["id"] = f'u23-{case["suite"]}-{i:02d}'
    return rows
