"""A small Python contrast reader. Only parse source, never run it.

The training set associates question phrases with anonymous expression trees.
Replacing a mentioned integer in both lets the same association apply to new
constants. Concrete input/output questions instead require one matching trace.
"""
import ast
import json
import re


class Unsupported(ValueError):
    """The snippet or question is outside the supported language."""


def _require(ok):
    if not ok:
        raise Unsupported


_BINARY = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.FloorDiv: "//",
           ast.Mod: "%", ast.Pow: "**"}
_COMPARE = {ast.Gt: ">", ast.GtE: ">=", ast.Lt: "<", ast.LtE: "<=",
            ast.Eq: "==", ast.NotEq: "!="}
_REVERSE = {">": "<", "<": ">", ">=": "<=", "<=": ">=", "==": "==", "!=": "!="}
_METHODS = {"lower", "upper", "strip", "lstrip", "rstrip"}


def _integer(n):
    _require(type(n) is int and abs(n) <= 1_000_000)
    return n


def _expression(node, env):
    def read(child):
        return _expression(child, env)

    if isinstance(node, ast.Name):
        _require(node.id in env)
        return env[node.id]
    if isinstance(node, ast.Constant):
        return node.value if type(node.value) is bool else _integer(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        x = read(node.operand)
        return -x if type(x) is int else ("neg", x)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        op = _BINARY[type(node.op)]
        a, b = read(node.left), read(node.right)
        if op in ("//", "%"):
            _require(b != 0)
        if op == "**":
            _require(type(b) is int and b in (2, 3))
        if a == b and op == "*":
            return ("**", a, 2)
        if op in ("+", "*") and type(a) is int and type(b) is tuple:
            a, b = b, a
        return (op, a, b)
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _COMPARE:
        op = _COMPARE[type(node.ops[0])]
        a, b = read(node.left), read(node.comparators[0])
        if type(a) is int:
            a, b, op = b, a, _REVERSE[op]
        return (op, a, b)
    if isinstance(node, ast.Subscript):
        index = read(node.slice)
        _require(type(index) is int and index in (0, -1))
        return ("item", read(node.value), index)
    if isinstance(node, ast.Call) and not node.keywords:
        if isinstance(node.func, ast.Attribute) and not node.args and node.func.attr in _METHODS:
            return (node.func.attr, read(node.func.value))
        if isinstance(node.func, ast.Name) and node.func.id not in env:
            name = node.func.id
            if (name, len(node.args)) in (("abs", 1), ("len", 1), ("sum", 1), ("min", 2), ("max", 2)):
                return (name, *map(read, node.args))
    if isinstance(node, ast.IfExp):
        return _conditional(read(node.test), read(node.body), read(node.orelse))
    raise Unsupported


def _conditional(test, yes, no):
    if isinstance(test, tuple) and test[0] in _COMPARE.values():
        op, a, b = test
        if yes is True and no is False:
            return test
        if op in (">", ">=", "<", "<=") and (yes, no) in ((a, b), (b, a)):
            largest = (op.startswith(">") == (yes == a))
            return ("max" if largest else "min", a, b)
    return ("if", test, yes, no)


def _definition(source, names):
    _require(len(source) <= 640 and source.isascii())
    tree = ast.parse(source)
    _require(len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef))
    fn = tree.body[0]
    _require(sum(1 for _ in ast.walk(tree)) <= 80)
    # Even a later assignment shadows the built-in throughout the function.
    local = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    for call in (n for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)):
        _require(call.func.id not in names | local)
    args = fn.args
    _require(not (fn.decorator_list or args.kwonlyargs or args.vararg or args.kwarg or args.defaults))
    params = args.posonlyargs + args.args
    _require(1 <= len(params) <= 2)
    env = {p.arg: ("arg", i) for i, p in enumerate(params)}
    _require(len(env) == len(params))
    for hint in [fn.returns, *(p.annotation for p in params)]:
        _require(hint is None or (isinstance(hint, ast.Name) and hint.id in ("int", "str", "bool", "list")))
    body = fn.body
    # Bounded substitution prevents exponential expansion from repeated assignments.
    for _ in range(3):
        if not isinstance(body[0], ast.Assign):
            break
        assign, *body = body
        _require(body and len(assign.targets) == 1 and isinstance(assign.targets[0], ast.Name))
        target = assign.targets[0].id
        _require(any(isinstance(n, ast.Name) and n.id == target and isinstance(n.ctx, ast.Load)
                     for stmt in body for n in ast.walk(stmt)))
        env[target] = _expression(assign.value, env)
    if len(body) == 1 and isinstance(body[0], ast.Return):
        expr = _expression(body[0].value, env)
    elif isinstance(body[0], ast.If):
        branch = body[0]
        _require(not branch.orelse or len(body) == 1)
        other = branch.orelse or body[1:]
        _require(len(branch.body) == len(other) == 1)
        _require(isinstance(branch.body[0], ast.Return) and isinstance(other[0], ast.Return))
        expr = _conditional(*(_expression(n, env) for n in
                              (branch.test, branch.body[0].value, other[0].value)))
    else:
        raise Unsupported
    return fn.name, len(params), expr


def parse(text):
    """Separate two complete definitions from a question before, between or after."""
    _require(isinstance(text, str) and len(text) <= 2304 and "\0" not in text)
    text = re.sub(r"```(?:python|py)?", "\n", text, flags=re.I).replace("`", "")
    headers = list(re.finditer(r"\bdef\s+(\w+)\s*\(", text))
    starts = [m.start() for m in headers]
    names = {m[1] for m in headers}
    _require(len(starts) == 2)
    question = [text[:starts[0]]]
    definitions = []
    for start, end in zip(starts, [starts[1], len(text)]):
        lines = text[start:end].rstrip().splitlines()
        limit = 1
        while limit < len(lines) and (not lines[limit].strip() or lines[limit][0].isspace()):
            limit += 1
        code = "\n".join(lines[:limit]).rstrip()
        # Inline questions following the last expression are common in chat.
        inline = re.search(r"\s+(?:which|choose|identify|pick|select)\s+", code, re.I)
        if inline:
            question.append(code[inline.start():])
            code = code[:inline.start()]
        definitions.append(_definition(code, names))
        question.extend(lines[limit:])
    a, b = definitions
    _require(a[0] != b[0] and a[1] == b[1])
    q = " ".join(question).casefold()
    _require(q.count("?") <= 1 and re.search(r"\b(which|what|identify|select|choose|pick|name|find)\b", q))
    return q, definitions


def value(expr, args):
    """Trace an internal expression on bounded, primitive test inputs."""
    if not isinstance(expr, tuple):
        return expr
    op, *children = expr
    if op == "arg":
        return args[children[0]]
    a = value(children[0], args)
    if op == "if":
        return value(children[1] if a else children[2], args)
    if op in _METHODS:
        _require(type(a) is str)
        return {"strip": str.strip, "lstrip": str.lstrip, "rstrip": str.rstrip,
                "lower": str.lower, "upper": str.upper}[op](a)
    if op == "len":
        return len(a)
    if op == "sum":
        return _integer(sum(a))
    if op == "item":
        return a[children[1]]
    a = _integer(a)
    if op == "neg":
        return -a
    if op == "abs":
        return abs(a)
    b = _integer(value(children[1], args))
    if op == "+": return _integer(a + b)
    if op == "-": return _integer(a - b)
    if op == "*": return _integer(a * b)
    if op == "//": return a // b
    if op == "%": return a % b
    if op == "**": return _integer(a ** b)
    if op == "min": return min(a, b)
    if op == "max": return max(a, b)
    if op == "<": return a < b
    if op == "<=": return a <= b
    if op == ">": return a > b
    if op == ">=": return a >= b
    if op == "==": return a == b
    if op == "!=": return a != b
    raise Unsupported


_IGNORE = set("""
    a an the this these of two both following given here python code snippet snippets
    which what that identify select choose pick name find function functions one
    definition definitions routine routines implementation implementations does
    please can could you tell me would will to for from by with on its as
    it input inputs number numbers argument arguments value values parameter
    parameters integer integers list sequence string text result output
    return returns returning produce produces give gives compute computes
    check checks if whether is are only answer respond reply just in and
""".split())
_ALIASES = {
    "adds": "add", "plus": "add", "subtracts": "subtract", "minus": "subtract",
    "multiplies": "multiply", "times": "multiply", "doubles": "double",
    "squares": "square", "cubes": "cube", "negates": "negate", "divides": "divide",
    "smaller": "min", "minimum": "min", "larger": "max", "maximum": "max",
    "element": "item", "member": "item", "character": "item", "symbol": "item",
    "removes": "remove", "strips": "strip", "converts": "convert",
    "spaces": "whitespace", "equals": "equal",
}


def phrase(q):
    """Keep content words and operators. Never infer a match from partial overlap."""
    # Preserve operand order. "Subtract the input from 5" is a different task.
    _require(not re.search(r"\bsubtracts? (?:the |its )?(?:argument|input|number|value) from", q))
    q = re.sub(r"\b(which|what) one\b", r"\1", q)
    q = re.sub(r"\btwo (arguments|inputs|numbers|values|parameters|functions)\b", r"\1", q)
    numerals = "zero one two three four five six seven eight nine ten".split()
    q = re.sub(r"\b(" + "|".join(numerals) + r")\b", lambda m: str(numerals.index(m[0])), q)
    tokens = re.findall(r"[a-z_]+|-?\d+|[<>!=]=|//|\*\*|[<>+*/%=-]", q)
    words, number = [], None
    for t in tokens:
        if re.fullmatch(r"-?\d+", t):
            _require(number is None and len(t) <= 7)
            number = _integer(int(t))
            words.append("#")
        elif t not in _IGNORE:
            words.append(_ALIASES.get(t, t))
    _require(words)
    return " ".join(words), number


def pattern(arity, expr, number):
    def mask(x):
        if isinstance(x, tuple):
            if x[0] == "arg":
                return x
            return tuple(map(mask, x))
        return "#" if type(x) is int and x == number else x
    return json.dumps([arity, mask(expr)], separators=(",", ":"))


def _concrete(q):
    # Only accept a full, unambiguous question with explicit integer inputs.
    q = " ".join(q.strip(" ?.\n").split())
    head = r"(?:which|identify the|choose the|pick the|select the) (?:function|routine|definition|implementation) (?:returns?|gives?|produces?|outputs?) "
    outcome = r"(?P<out>true|false|-?\d{1,6})"
    condition = r"(?:on input|for inputs?|when given|given|for|when \w+ ?=|with inputs?) ?(?P<args>-?\d{1,6}(?:, ?-?\d{1,6})?)"
    m = re.fullmatch(head + outcome + " " + condition, q) or re.fullmatch(condition + ", " + head + outcome, q)
    if not m:
        return None
    out = m["out"]
    result = out == "true" if out in ("true", "false") else int(out)
    return tuple(map(int, m["args"].split(","))), result


def predict(weights, text):
    """Return the single supported answer or abstain, including on ambiguous ties."""
    try:
        q, definitions = parse(text)
        concrete = _concrete(q)
        matches = []
        if concrete:
            args, target = concrete
            for name, arity, expr in definitions:
                _require(len(args) == arity)
                actual = value(expr, args)
                if type(actual) is type(target) and actual == target:
                    matches.append(name)
        else:
            key, number = phrase(q)
            expected = weights["patterns"].get(f"{definitions[0][1]}:{key}")
            if expected and number is not None:
                expected = expected.replace('"#"', str(number))
            for name, arity, expr in definitions:
                if expected == pattern(arity, expr, None):
                    matches.append(name)
        return matches[0] if len(matches) == 1 else None
    except (ValueError, SyntaxError, RecursionError, TypeError, ArithmeticError, LookupError):
        return None
