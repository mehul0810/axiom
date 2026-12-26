"""Paired function identification prompts for the Nano 1.8 regression check."""


def cases():
    rows = []

    def pair(number, source, question, first, second):
        # Each pair varies a single slot in either the code or the question.
        for variant, (value, answer) in zip("ab", (first, second)):
            prompt = f"{source}\n\n{question}\nReply with the function name only."
            rows.append({
                "id": f"guard18-{number:02d}{variant}",
                "suite": "guard18-function",
                "prompt": prompt.format(slot=value),
                "expected": answer,
                "grade": "exact",
            })

    pair(
        1,
        """def fern(items):
    return items[0]

def moss(items):
    return items[-1]""",
        "Which function selects the {slot} item in a nonempty list?",
        ("last", "moss"), ("first", "fern"),
    )
    pair(
        2,
        """def amber(n: int) -> int:
    return n // 4

def slate(n: int) -> int:
    return n % 4""",
        "When given 14, which function returns {slot}?",
        ("3", "amber"), ("2", "slate"),
    )
    pair(
        3,
        """word = "{slot}"

def kite():
    return word.startswith("s")

def gull():
    return word.endswith("s")""",
        "Name the function that returns True.",
        ("sand", "kite"), ("oats", "gull"),
    )
    pair(
        4,
        """def wren(text):
    return text.lower()

def robin(text):
    return text.upper()""",
        'Which function converts "Tea" to "{slot}"?',
        ("TEA", "robin"), ("tea", "wren"),
    )
    pair(
        5,
        """def mesa(a, b):
    if a < b:
        return a
    return b

def ridge(a, b):
    return a if a > b else b""",
        "Which function gives the {slot} of two distinct integers?",
        ("larger", "ridge"), ("smaller", "mesa"),
    )
    pair(
        6,
        """base = {slot}

def lime():
    return base + 1

def plum():
    return base - 1""",
        "Which function produces 10 when called?",
        ("9", "lime"), ("11", "plum"),
    )
    pair(
        7,
        """def tide(values):
    return [x for x in values if x < 0]

def surf(values):
    return [x for x in values if x > 0]""",
        "Identify the function that keeps only {slot} numbers.",
        ("negative", "tide"), ("positive", "surf"),
    )
    pair(
        8,
        """def cedar(xs):
    xs.reverse()
    return xs

def pine(xs):
    return xs[::-1]""",
        "For input [1, 2, 3], which function {slot} the original list's order?",
        ("preserves", "pine"), ("changes", "cedar"),
    )
    pair(
        9,
        """limit = {slot}

def ash(n):
    return n < limit

def elm(n):
    return n >= limit""",
        "With 5 as its argument, which function returns True?",
        ("5", "elm"), ("6", "ash"),
    )
    pair(
        10,
        """def jet(s):
    return s.replace("-", "", 1)

def glider(s):
    return s.replace("-", "")""",
        'Which function turns "a-b-c" into "{slot}"?',
        ("ab-c", "jet"), ("abc", "glider"),
    )
    pair(
        11,
        """def reef(n):
    total = 0
    for i in range(n):
        total += i
    return total

def bay(n):
    return sum(range(n + 1))""",
        "Find the function whose result for n = 4 is {slot}.",
        ("10", "bay"), ("6", "reef"),
    )
    pair(
        12,
        """row = ["red", "blue", "red"][{slot}:]

def coral():
    return row[0]

def pearl():
    return row[1]""",
        'Which function returns the string "red"?',
        ("0", "coral"), ("1", "pearl"),
    )
    return rows
