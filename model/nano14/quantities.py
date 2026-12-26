"""Paired arithmetic and output-prediction lessons. Generated code is only text."""

from operator import add, floordiv, mod, mul, sub
from random import Random
import re


_TOKEN = re.compile(r"\w+|[^\w\s]")
_APPLY = {"+": add, "-": sub, "*": mul, "//": floordiv, "%": mod}
_NAMES = "Ada Sam Raj Lee Inez Bea Omar Eli Jay Priya Kit Nina Kai Iris Rosa Luis Max".split()
_ITEMS = "coins tokens marbles beads buttons stickers stamps cards pencils shells".split()
_VARS = "n x y a b k p count total size units base start offset value width delta m".split()
_INSTRUCTIONS = (
    "Just the number.", "Reply with digits only.", "Answer with one integer.",
    "Only give the result.", "No explanation.", "Return the number alone.",
)

# The slots are individual word tokens, so replacing them with decimal integers
# preserves their indices even if the same number also occurs as a distractor.
_SLOTS = ("_a", "_b", "_c")
_STORIES = {
    ("+",): (
        "{who} has _a {item} and gets _b more. How many does {who} have now?",
        "I counted _a {item} in the bag and _b on the desk. How many did I count in all?",
        "After _b new signups, a club that had _a members now has how many?",
        "A bus carrying _a passengers picks up _b more. How many passengers are aboard now?",
        "How many points did {who} earn in all? They scored _a on Monday and _b on Tuesday.",
        "The shop sold _a tickets before noon and _b after. Find the total tickets sold.",
        "{who} has _a {item} and {other} labels. After buying _b more {item}, how many {item} does {who} have?",
    ),
    ("-",): (
        "{who} had _a {item} and gave _b away. How many are left?",
        "There are _a seats and _b of them are taken. How many are free?",
        "I used _b of my _a {item}. How many do I have left?",
        "A book has _a pages. {who} has read _b of them. How many are still unread?",
        "Our target is _a points. We have _b so far. How many more do we need?",
        "The red bin holds _b {item} and the blue one _a. How many more are in the blue bin?",
        "Of _a seats in a theater, _b are booked. The show starts in {other} minutes. How many seats are free?",
    ),
    ("*",): (
        "There are _a bags of _b {item} each. How many {item} in all?",
        "{who} earns _b points a day for _a days. How many points is that?",
        "Each ticket costs _a dollars. What is the price of _b tickets in dollars?",
        "How many seats are in a hall with _a rows of _b seats each?",
        "I put _b {item} into each of _a boxes. How many {item} did I pack?",
    ),
    ("//",): (
        "How many full bags of _b {item} can I make from _a {item}?",
        "{who} has _a dollars. Tickets cost _b dollars each. How many can {who} afford?",
        "A van seats _b passengers. How many vans can _a passengers fill completely?",
        "Split _a {item} equally among _b children. Set aside leftovers. How many per child?",
    ),
    ("%",): (
        "{who} packs _a {item} in groups of _b. How many are left after all full groups?",
        "Make as many complete sets of _b as possible from _a {item}. How many are unused?",
        "Share _a {item} evenly among _b people. How many are left over?",
    ),
    ("+", "+"): (
        "I collected _a {item}, then _b more, then another _c. How many did I collect?",
        "Three teams scored _a, _b and _c points. What was their combined score?",
    ),
    ("+", "-"): (
        "{who} had _a {item}, got _b more and gave away _c. How many remain?",
        "A bus had _a riders. Then _b boarded and _c got off. How many riders are on board?",
    ),
    ("-", "+"): (
        "{who} started with _a {item}, lost _b and found _c. How many does {who} have now?",
        "A train carried _a passengers. Then _b got off and _c got on. How many are aboard?",
    ),
    ("-", "-"): (
        "Of _a {item}, {who} sold _b on Monday and _c on Tuesday. How many remain?",
        "I spent _b dollars on food and _c on travel. I started with _a dollars. How many are left?",
    ),
    ("+", "*"): (
        "Each bag has _a red and _b blue {item}. How many red and blue {item} in _c such bags?",
    ),
    ("-", "*"): (
        "{who} removed _b {item} from each of _c bags that held _a each. How many remain in all?",
    ),
    ("*", "+"): (
        "I have _a full boxes of _b {item} each and _c loose {item}. How many in total?",
        "{who} scored _b points per round for _a rounds plus a bonus of _c. Total points?",
    ),
    ("*", "-"): (
        "{who} bought _a packets of _b {item} each, then used _c {item}. How many remain?",
        "A room has _a rows of _b seats. If _c seats are empty, how many are occupied?",
    ),
    ("+", "//"): (
        "Combine _a {item} with _b more. How many full sets of _c can you make?",
    ),
    ("-", "//"): (
        "I have _a dollars and spend _b. How many tickets at _c dollars each can I still buy?",
    ),
    ("*", "//"): (
        "I have _a packs of _b {item} each. How many full groups of _c {item} can I form?",
    ),
    ("+", "%"): (
        "I mix _a red and _b blue {item}. After making as many sets of _c as possible, how many are left?",
    ),
    ("-", "%"): (
        "I gave away _b of my _a {item}. How many are left over when the rest form groups of _c?",
    ),
    ("*", "%"): (
        "From _a bags of _b {item} each, make all possible full sets of _c. How many are left over?",
    ),
    ("//", "+"): (
        "I have _c full bags. I pack _a loose {item} into more bags of _b. How many full bags do I have now?",
    ),
    ("//", "*"): (
        "Out of _a {item}, each full set of _b earns _c points. What is the maximum score?",
    ),
    ("%", "+"): (
        "{who} gives away every full group of _b from _a {item}, then gets _c more. How many now?",
    ),
    ("%", "*"): (
        "I sell all full sets of _b from _a {item}. Each leftover item earns _c points. How many points do I earn?",
    ),
}
_VERBAL = {
    "+": ("Add _a and _b", "Find the sum of _a and _b", "What is _a plus _b?"),
    "-": ("Subtract _b from _a", "Take _b away from _a", "What is _a minus _b?"),
    "*": ("Multiply _a by _b", "Find the product of _a and _b", "What is _a times _b?"),
    "//": ("Divide _a by _b and round down", "Find the integer quotient of _a divided by _b"),
    "%": ("Find _a modulo _b", "Take the remainder of _a divided by _b",
          "What is the remainder when _a is divided by _b?"),
}
_THEN = {
    "+": "add _c", "-": "subtract _c", "*": "multiply by _c",
    "//": "divide by _c and round down", "%": "take the result modulo _c",
}


def _operands(rng, ops, story, exact):
    if exact:
        divisor = rng.randint(2, 15)
        return tuple((q * divisor, divisor) for q in rng.sample(range(2, 31), 2))

    # Use mostly two-digit addends. Bound multipliers to make three-digit
    # products common. Avoid singular nouns and fractional objects in stories.
    low = 2 if story else 0
    upper = {"+": 99, "-": 99, "*": 30, "//": 199, "%": 199}
    limits = [upper[ops[0]]] + [99 if op in "+-" else 20 for op in ops]
    minimum = [low] + [2 if op in ("//", "%") else low for op in ops]
    if rng.randrange(4) == 0:
        limits = [min(15, n) for n in limits]
    pivot = rng.randrange(len(limits))
    for _ in range(64):
        values = [rng.randint(a, b) for a, b in zip(minimum, limits)]
        other = values.copy()
        other[pivot] = rng.randint(minimum[pivot], limits[pivot])
        left, right = _answer(values, ops), _answer(other, ops)
        if left is not None and right is not None and left != right:
            return values, other
    return None


def _answer(values, ops):
    result = values[0]
    for op, value in zip(ops, values[1:]):
        result = _APPLY[op](result, value)
        if not 0 <= result <= 999:
            return None
    return str(result)


def _expression(rng, terms, ops, language="", exact=False):
    space = rng.choice((" ", " ", ""))
    result = terms[0]
    for i, (op, term) in enumerate(zip(ops, terms[1:])):
        if i and (ops[0] in "+-" and op not in "+-" or rng.getrandbits(1)):
            result = f"({result})"
        if op == "//" and language == "JavaScript":
            result = f"Math.floor({result}{space}/{space}{term})"
        else:
            if op == "//" and (language == "Ruby" or exact):
                op = "/"
            elif op == "*" and not language and rng.getrandbits(1):
                op = "×"
            result += space + op + space + term
    return result


def _math(rng, ops, style, exact):
    if style < 5:
        text = rng.choice(_STORIES[ops]).format(
            who=rng.choice(_NAMES), item=rng.choice(_ITEMS), other=rng.randint(2, 99))
        if rng.randrange(3) == 0:
            label = rng.choice(("Problem", "Exercise", "Question", "Task"))
            text = f"{label} {rng.randint(2, 99)}: {text}"
    elif style < 7:
        forms = _VERBAL[ops[0]]
        if len(ops) == 2:
            text = rng.choice(forms[:2]) + ", then " + _THEN[ops[1]] + "."
        else:
            text = rng.choice(forms)
            if not text.endswith("?"):
                text += "."
    else:
        expr = _expression(rng, _SLOTS, ops, exact=exact)
        form = rng.choice(("Compute {}.", "What is {}?", "Evaluate: {}", "{} = ?", "{}",
                           "Calculate {}", "Solve {}", "Find the value of {}."))
        text = form.format(expr)
        if "//" in expr:
            text = "Use // for floor division. " + text
        if "%" in expr:
            text = "Use % for the remainder. " + text
    if rng.randrange(3) == 0:
        text += " " + rng.choice(_INSTRUCTIONS)
    return text


def _output(rng, ops):
    language = rng.choice(("Python", "Python", "Python", "JavaScript", "JavaScript", "Ruby"))
    js = language == "JavaScript"
    names = rng.sample(_VARS, 5)
    terms = list(_SLOTS[:len(ops) + 1])
    rows = []
    style = rng.randrange(5)
    space = rng.choice((" ", " ", ""))

    def assign(name, rhs):
        rows.append(("const " if js else "") + name + space + "=" + space + rhs)

    if style >= 2:
        count = 1 if style == 2 else len(terms)
        for i in rng.sample(range(len(terms)), count):
            assign(names[i], terms[i])
            terms[i] = names[i]
    if rng.randrange(4) == 0:
        assign(names[-1], str(rng.randint(1, 99)))
        rng.shuffle(rows)

    result = _expression(rng, terms, ops, language)
    if style in (1, 4):
        assign(names[-2], result)
        result = names[-2]
    show = {"Python": "print({})", "JavaScript": "console.log({});", "Ruby": "puts({})"}
    sep = "; " if rng.randrange(3) == 0 else (";\n" if js else "\n")
    code = sep.join(rows + [show[language].format(result)])
    question = rng.choice(("What does this print?", "Predict the output.", "What is printed?",
                           "What number is displayed?", "What is the output?", "Output?",
                           "Give stdout only.", "Which integer does this code print?"))
    if rng.randrange(4) == 0:
        question += " " + rng.choice(_INSTRUCTIONS)
    if rng.getrandbits(1):
        code = f"```{language.lower()}\n{code}\n```"
    else:
        code = language + ":\n" + code
    return question + "\n" + code if rng.getrandbits(1) else code + "\n" + question


def records(seed, kind):
    """Yield up to 170,000 unique pairs, with a single changed input in each."""
    if kind not in ("math", "output"):
        raise ValueError("expected math or output")
    rng = Random(seed)
    seen = set()
    for _ in range(170_000):
        for _ in range(64):
            first = rng.choice(("+", "+", "-", "-", "*", "//", "%"))
            ops = (first,)
            if rng.randrange(3) == 0:
                second = ("+", "*") if first in ("//", "%") else ("+", "-", "*", "//", "%")
                if first == "*":
                    second = ("+", "-", "//", "%")
                ops += (rng.choice(second),)
            style = rng.randrange(10) if kind == "math" else 10
            exact = ops == ("//",) and rng.randrange(3) == 0
            operands = _operands(rng, ops, style < 5, exact)
            if operands is None:
                continue
            text = _math(rng, ops, style, exact) if kind == "math" else _output(rng, ops)
            tokens = _TOKEN.findall(text)
            slots = _SLOTS[:len(ops) + 1]
            positions = tuple(tokens.index(slot) for slot in slots)
            pair = []
            for values in operands:
                prompt = text
                for slot, value in zip(slots, values):
                    prompt = prompt.replace(slot, str(value))
                pair.append((prompt, _answer(values, ops), positions, ops))
            if not any(row[0] in seen for row in pair):
                seen.update(row[0] for row in pair)
                yield tuple(pair)
                break
        else:
            raise RuntimeError("could not draw a distinct pair")
