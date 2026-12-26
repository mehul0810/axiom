"""Frozen, manually authored paired assessment for Nano 1.9."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile

from axiom.tools.checks import run_isolated


_SEQUENCE = (
    (("Start at 9. Subtract 5, then triple the result. What do you get?", "12"),
     ("Start at 9. Triple it, then subtract 5. What do you get?", "22")),
    (("Five baskets hold 7 pears each. I remove 2 pears from each basket. How many remain in all?", "25"),
     ("Five baskets hold 7 pears each. I remove 2 pears in total. How many remain in all?", "33")),
    (("An elevator starts on floor 8. It goes up 6 floors and down 3. Which floor is it on?", "11"),
     ("An elevator starts on floor 8. It goes down 6 floors and up 3. Which floor is it on?", "5")),
    (("Add 6 to 20 and halve the result. What is the final value?", "13"),
     ("Halve 20 and add 6 to the result. What is the final value?", "16")),
    (("My score starts at 4. I lose 9 points and gain 3. Scores can be negative. What is my score?", "-2"),
     ("My score starts at 4. I gain 9 points and lose 3. Scores can be negative. What is my score?", "10")),
    (("I cut 9 cm off a 90 cm ribbon, then divide the rest into 3 equal pieces. How many cm per piece?", "27"),
     ("I divide a 90 cm ribbon into 3 equal pieces, then cut 9 cm off each. How many cm per piece?", "21")),
    (("A counter reads 6. Subtract 10, then reverse the sign. What does it read?", "4"),
     ("A counter reads 6. Reverse the sign, then subtract 10. What does it read?", "-16")),
    (("A machine starts at 5. Each round adds 2 and then doubles the result. What is shown after two rounds?", "32"),
     ("A machine starts at 5. Each round doubles the number and then adds 2. What is shown after two rounds?", "26")),
)

# Each snippet is shown twice with a different target. Answers are literal names.
_READING = (
    ("""def dusk(n):
    return (n + 2) * 3

def dawn(n):
    return n * 3 + 2""", "4", (("14", "dawn"), ("18", "dusk"))),
    ("""def fern(s):
    return s.lower()[::2]

def pine(s):
    return s[1::2].lower()""", "'CuBEs'", (("'cbs'", "fern"), ("'ue'", "pine"))),
    ("""def swift(nums):
    return sum(nums[1:])

def crane(nums):
    return sum(nums[:-1])""", "[2, 5, 8, 4]", (("15", "crane"), ("17", "swift"))),
    ("""def pebble(n):
    return n // 3 + 1

def sand(n):
    return (n + 1) // 3""", "9", (("3", "sand"), ("4", "pebble"))),
    ("""def cedar(s):
    return s.lower().count('a')

def maple(s):
    return s.upper().count('a')""", "'Alaska'", (("3", "cedar"), ("0", "maple"))),
    ("""def frost(xs):
    return sorted(xs)[-2]

def mist(xs):
    return sorted(xs[-2:])[-1]""", "[5, 8, 9, 2, 1]", (("8", "frost"), ("2", "mist"))),
    ("""def hazel(n):
    return n * 2 if n < 0 else n + 2

def iris(n):
    return n + 2 if n < 0 else n * 2""", "-3", (("-1", "iris"), ("-6", "hazel"))),
    ("""def dune(words):
    return '-'.join(words[::-1])

def cape(words):
    return '-'.join(words)[::-1]""", "['red', 'sun']", (("'sun-red'", "dune"), ("'nus-der'", "cape"))),
)

# Same signature and probes within each pair. Expected results stay in the parent.
_IMPLEMENTATION = (
    ("turn", "text", ["", "Z", "tool", "Hi!", " a b ", "AabC"],
     (("Drop the first character of the string, then reverse what remains. Return the resulting string.",
       ["", "", "loo", "!i", " b a", "Cba"]),
      ("Reverse the string, then drop the first character of that reversed string. Return the resulting string.",
       ["", "", "oot", "iH", "b a ", "baA"]))),
    ("prefix", "text", ["", "-", "a-bcd", "--thin", "xy", "p--q-r", "A B-D"],
     (("Remove all '-' characters from the string and then return its first three characters (or fewer if shorter). "
       "For example, 'k-it-e' gives 'kit'.",
       ["", "", "abc", "thi", "xy", "pqr", "A B"]),
      ("Take the first three characters of the string (or fewer if shorter), then remove all '-' characters "
       "from that part and return it. For example, 'k-it-e' gives 'ki'.",
       ["", "", "ab", "t", "xy", "p", "A B"]))),
    ("scaled", "nums", [[], [0], [3, -1, 0, 3, -4], [-2, -3], [1, 2], [-2, 2, -2, 0]],
     (("From this list of integers, keep only values greater than zero. Triple each kept value and return "
       "the list in input order.",
       [[], [], [9, 9], [], [3, 6], [6]]),
      ("From this list of integers, keep only values less than zero. Triple each kept value and return "
       "the list in input order.",
       [[], [], [-3, -12], [-6, -9], [], [-6, -6]]))),
    ("pair", "nums", [[], [4], [7, 2, 1], [5, 5, -1, 2], [4, 3], [0, -2, -2]],
     (("Sort the integers in ascending order, then return the first two as a list. Keep fewer if needed. "
       "For example, [9, 4, 6] gives [4, 6].",
       [[], [4], [1, 2], [-1, 2], [3, 4], [-2, -2]]),
      ("Take the first two integers in the list (or fewer if needed), then return those in ascending order "
       "as a list. For example, [9, 4, 6] gives [4, 9].",
       [[], [4], [2, 7], [5, 5], [3, 4], [-2, 0]]))),
    ("change", "n", [-5, -1, 0, 2, 4, 8],
     (("Subtract 4 from the integer n, then return the square of the result.",
       [81, 25, 16, 4, 0, 16]),
      ("Square the integer n, then subtract 4 from the square and return the result.",
       [21, -3, -4, 0, 12, 60]))),
    ("offset", "n", [-10, -3, -2, -1, 0, 6],
     (("Add 3 to the integer n, then return the absolute value. For example, -4 gives 1.",
       [7, 0, 1, 2, 3, 9]),
      ("Take the absolute value of the integer n, then add 3 and return the result. For example, -4 gives 7.",
       [13, 6, 5, 4, 3, 9]))),
    ("echo", "text", ["", "z", "xy", "abc", "ABCDE", " x y!"],
     (("Repeat the whole string twice in a row with no separator. Return the first four characters "
       "of that result, or all of it if shorter.",
       ["", "zz", "xyxy", "abca", "ABCD", " x y"]),
      ("Take the first four characters of the string, or all of it if shorter. Return that part repeated "
       "twice in a row with no separator.",
       ["", "zz", "xyxy", "abcabc", "ABCDABCD", " x y x y"]))),
    ("magnitude", "nums", [[], [0], [3, -5, 4], [-1, -2], [5, -5], [-10, 1], [3, 1]],
     (("Sum the list of integers, then return the absolute value of the sum. An empty list gives 0.",
       [0, 0, 2, 3, 0, 9, 4]),
      ("Take the absolute value of each integer in the list, then return their sum. An empty list gives 0.",
       [0, 0, 12, 3, 10, 11, 4]))),
)


def cases():
    """Return adjacent counterfactual pairs in a stable order."""
    rows = []
    for pair in _SEQUENCE:
        for question, expected in pair:
            rows.append(dict(suite="sequence", prompt=question + " Answer with only the integer.", expected=expected))
    for source, argument, pair in _READING:
        for target, name in pair:
            prompt = (f"{source}\n\nWhich Python function returns {target} when called with {argument}? "
                      "Answer with only the function name.")
            rows.append(dict(suite="reading", prompt=prompt, expected=name))
    for name, param, inputs, pair in _IMPLEMENTATION:
        for instruction, outputs in pair:
            prompt = (f"Write the Python function {name}({param}). {instruction} "
                      "Give the complete code for just that function.")
            rows.append(dict(suite="implementation", prompt=prompt, name=name, param=param,
                             inputs=inputs, expected=outputs))
    for index, row in enumerate(rows, 1):
        row["id"] = f"unseen19-{index:02d}"
    return rows


# Only this fixed program receives the submission. Never import it in the evaluator.
_RUNNER = """
import ast
import json
from pathlib import Path

name, param, inputs = json.loads(Path("inputs.json").read_text())
tree = ast.parse(Path("answer.py").read_text())
if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
    raise ValueError("Expected one function")
fn = tree.body[0]
args = fn.args
if (fn.name != name or fn.decorator_list or args.vararg or args.kwarg or args.kwonlyargs
        or [p.arg for p in args.posonlyargs + args.args] != [param]):
    raise ValueError("Incorrect function signature")
namespace = {}
exec(compile(tree, "answer.py", "exec"), namespace)
results = [namespace[name](value) for value in inputs]
for item in results:
    if type(item) not in (int, str, list) or (type(item) is list and any(type(x) is not int for x in item)):
        raise ValueError("Unexpected return type")
print(json.dumps(results))
"""


def grade(case, answer):
    """Score one response. Missing isolation is an infrastructure error."""
    if not isinstance(answer, str) or len(answer) > 8192:
        return False
    answer = answer.strip()
    if case["suite"] != "implementation":
        return answer == case["expected"]
    lines = answer.splitlines()
    if len(lines) >= 3 and lines[0].lower() in ("```", "```python", "```py") and lines[-1] == "```":
        answer = "\n".join(lines[1:-1])
    with tempfile.TemporaryDirectory(prefix="axiom-unseen19-") as directory:
        root = Path(directory)
        (root / "inputs.json").write_text(json.dumps([case["name"], case["param"], case["inputs"]]))
        (root / "answer.py").write_text(answer, encoding="utf-8")
        try:
            result = run_isolated([sys.executable, "-I", "-B", "-S", "-c", _RUNNER], root, timeout=3)
        except subprocess.TimeoutExpired:
            return False
        except RuntimeError as error:
            if "256 KiB of output" in str(error):
                return False
            raise
    if result.returncode == 71 and result.stdout.startswith("sandbox-exec:"):
        raise RuntimeError(result.stdout.strip())
    return result.returncode == 0 and result.stdout == json.dumps(case["expected"]) + "\n"
