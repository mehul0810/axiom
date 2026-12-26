"""Paired function-name lookups from static declarations, never code execution."""

from functools import lru_cache
from random import Random
import re


_WORDS = re.compile(r"\w+|[^\w\s]")
_NAMES = "amber cedar lemon prism raven atlas maple elm tulip orbit cloud slate iris north dune".split()
_ARGS = "x y n m a b v t num val item count size width height score total value offset".split()
_LABELS = "ready busy waiting queued idle stopped started open closed slow fast active pending".split()
_OPS = (
    ("+ 1", "adds one to its input"), ("- 1", "subtracts one from its argument"),
    ("* 2", "doubles the input"), ("* 3", "triples its argument"),
    ("+ 5", "adds five"), ("- 7", "subtracts seven"), ("* 10", "multiplies by ten"),
)


def _form(rng, literal):
    # The literal forms take no arguments. Typed languages need different
    # signatures as well as different return expressions.
    args = "" if literal else "{arg}"
    body = rng.choice((" return {expr}; ", "\n    return {expr};\n"))
    return rng.choice((
        ("python", "def {name}(" + args + "):" + rng.choice((" ", "\n    ")) + "return {expr}"),
        ("javascript", "function {name}(" + args + ") {{" + body + "}}"),
        ("javascript", "const {name} = (" + args + ") => {expr};"),
        ("php", "function {name}(" + args + ") {{" + body + "}}"),
        ("ruby", "def {name}(" + args + ")\n  {expr}\nend"),
        ("go", "func {name}" + ("() string" if literal else "({arg} int) int") + " {{ return {expr} }}"),
        ("rust", "fn {name}" + ("() -> &'static str" if literal else "({arg}: i32) -> i32") + " {{ {expr} }}"),
        ("", "Function {name}" + ("" if literal else " takes {arg} and") + " returns {expr}."),
    ))


@lru_cache(maxsize=64)
def _pattern(form):
    # Literal braces in the format string become single braces in the snippet.
    text = form.replace("{{", "{").replace("}}", "}")
    pattern = re.escape(text)
    for key, token in (("name", r"\w+"), ("arg", r"\$?\w+"), ("expr", r"[^\n]+?")):
        pattern = pattern.replace(re.escape("{" + key + "}"), f"(?P<{key}>{token})")
    return re.compile(pattern)


def _identify(form, snippets, field, key):
    """Resolve a unique declaration from its printed signature or body."""
    matches = []
    for snippet in snippets:
        row = _pattern(form).fullmatch(snippet)
        if row is None:
            raise ValueError("Malformed declaration")
        if field is None or row[field] == key:
            matches.append(row["name"])
    if len(matches) != 1:
        raise ValueError("Expected one matching declaration")
    return matches[0]


_QUESTIONS = {
    "single": ("What is the function called?", "Function name?", "Copy the function's identifier.",
               "Which function is defined here?", "Give me just the function name."),
    "argument": ("Which function takes {arg}?", "Name the function with parameter `{arg}`.",
                 "Which function has an argument named {arg}?", "Find the function accepting `{arg}`."),
    "expression": ("Which function returns `{expr}`?", "Name the function with the expression {expr}.",
                   "Which function computes {expr}?", "Where is `{expr}` returned? Function name only."),
    "literal": ("Which function returns {expr}?", "Name the function containing the literal {expr}.",
                "Find the function that returns the string {expr}.", "Which function has `{expr}` in its body?"),
    "operation": ("Which function {op}?", "Name the function that {op}.",
                  "What is the name of the function that {op}?"),
}


def _pair(rng):
    mode = rng.choice(tuple(_QUESTIONS))
    count = 1 if mode == "single" else rng.choice((2, 2, 3, 4, 5))
    literal = mode == "literal" or (count == 1 and rng.randrange(4) == 0)
    language, form = _form(rng, literal)
    names = rng.sample(_NAMES, count + 1)
    style = rng.choice(("{s}", "get_{s}", "calc{title}", "{s}{i}", "f{i}", "op_{i}"))
    names = [style.format(s=s, title=s.title(), i=i)
             for s, i in zip(names, rng.sample(range(1000), count + 1))]
    args = rng.sample(_ARGS, count) if mode == "argument" else [rng.choice(_ARGS)] * count
    if language == "php":
        args = ["$" + arg for arg in args]
    ops = rng.sample(_OPS, count)
    if mode == "argument":
        ops = [ops[0]] * count
    if mode == "expression" and rng.getrandbits(1):
        sign = rng.choice("+-*")
        ops = [(f"{sign} {n}", "") for n in rng.sample(range(2, 100), count)]
    labels = rng.sample(_LABELS, count)
    compact = rng.getrandbits(1)
    rows = []
    for arg, (suffix, op), label in zip(args, ops, labels):
        expr = f"{arg} {suffix}"
        if compact:
            expr = expr.replace(" ", "")
        rows.append(dict(arg=arg, expr=f'"{label}"' if literal else expr, op=op))

    query = rng.choice(_QUESTIONS[mode]) + rng.choice(("", "", " Just the name.", " Copy its name exactly."))
    ask_first = rng.getrandbits(1)
    sep = rng.choice(("\n", "\n\n"))
    fenced = language and rng.randrange(3) == 0
    first = rng.randrange(count)
    # Either rename just one function or keep all definitions fixed and
    # change only the requested property.
    rename = count == 1 or rng.randrange(3) == 0
    second = first if rename else (first + rng.randrange(1, count)) % count
    pair = []
    for index in (first, second):
        if pair and rename:
            names[first] = names[-1]
        snippets = [form.format(name=name, **row) for name, row in zip(names, rows)]
        field = None if count == 1 else "arg" if mode == "argument" else "expr"
        answer = _identify(form, snippets, field, rows[index].get(field))
        if answer != names[index]:
            raise ValueError("Incorrect function binding")
        source = sep.join(snippets)
        if fenced:
            source = f"```{language}\n{source}\n```"
        question = query.format(**rows[index])
        prompt = "\n".join((question, source) if ask_first else (source, question))
        start = prompt.index(answer)
        if prompt.find(answer, start + 1) >= 0 or len(_WORDS.findall(prompt)) > 256:
            return None
        pair.append(("function", prompt, answer))
    return tuple(pair)


def records(seed):
    """Yield reproducible (original, counterfactual) pairs."""
    rng = Random(seed)
    while True:
        for _ in range(32):
            pair = _pair(rng)
            if pair is not None:
                yield pair
                break
        else:
            raise RuntimeError("Could not sample unique function names")
