"""Prompt-only Python composition. Never run a supplied or generated expression."""
import ast
from functools import lru_cache
import itertools
import re

from model.nano20 import programs as ops

# The declaration must name concrete, ordinary arguments. Only the language
# model can attempt bodies outside the bounded grammar below.
_NAME = r"[a-zA-Z_][a-zA-Z_0-9]{0,63}"
_TYPE = r"(?:int|str|float|bool|list(?:\[(?:int|str)\])?)"
_ARG = rf"{_NAME}(?:[ \t]*:[ \t]*{_TYPE})?"
_SIGNATURE = re.compile(
    rf"\b(?P<name>{_NAME})[ \t]*\([ \t]*(?P<args>{_ARG}(?:[ \t]*,[ \t]*{_ARG}){{0,2}})[ \t]*\)"
    rf"(?:[ \t]*->[ \t]*(?P<out>{_TYPE}))?")
_PREAMBLE = re.compile(
    r"(?:(?:can|could|would|will) you )?(?:please )?"
    r"(?:i (?:need|want|would like)|implement|code|write|create|define|provide|build|add|supply|complete|draft|finish|give me)"
    r"(?: (?:an?|the|my|python|function|helper|method|implementation|called|named|for|of|with|signature|header|below|this|following|full|complete|standalone|pure|only)){0,12}"
    r"[.:]? ?(?:def)?", re.I)
_ONLY = re.compile(
    r"(?:[.?!;,] |^)(?:please )?(?:return|show|output|give|provide|include|write|supply) (?:me )?"
    r"(?:only |just )?(?:the |a )?(?:full |complete |corrected )?(?:python )?"
    r"(?:function(?: definition)?|code|definition|implementation)(?: only)?[.!]?$", re.I)
_STOP = re.compile(
    r"\b(?:javascript|typescript|rust|php|sql|ruby|java|explain|explanation|ignore|instead|"
    r"without|unless|except|original|unmodified|mutate|print|never|not|avoid|decorator|lambda|"
    r"stdin|stdout|import|exec|eval|body only|only the body|in place)\b|n['’]t\b", re.I)
_INDUCTIVE = r"(?:from|to match|to pass|using|based on) (?:the |these |following )*(?:examples|tests|assertions)"
_PARSE_ERRORS = (SyntaxError, ValueError, OverflowError, RecursionError, UnicodeError)


def _signature(match):
    if not match or len(match[0]) > 256:
        raise ValueError("Missing or long signature")
    parts = [part.strip().split(":") for part in match["args"].split(",")]
    params = [p[0].strip() for p in parts]
    if len(set(params)) != len(params) or not all(map(ops.prior.valid, [match["name"], *params])):
        raise ValueError("Invalid binding")
    hints = [p[1].strip() if len(p) == 2 else None for p in parts]
    return params, hints + [None] * (2 - len(params)) + [match["out"]]


def _examples(lines, match, count):
    clean = []
    for line in lines:
        if len(line) > 384 or "#" in line:
            raise ValueError("Nonliteral test")
        if not line.startswith((">>>", "assert ")):
            sep = re.search(r"\)\s*(?:->|=>)\s*", line)
            if sep:
                call = line[:sep.start()+1]
                if not isinstance(ast.parse(call, mode="eval").body, ast.Call):
                    raise ValueError("Malformed example")
                line = call + " == " + line[sep.end():]
        clean.append(line)
    if len(clean) > 12:
        raise ValueError("Too many tests")
    samples = ops.prior._examples(clean, match["name"], count)
    if len(samples) > 6:
        raise ValueError("Too many tests")
    return samples


def _request(text):
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = re.sub(r"^```(?:python|py)?\s*\n", "", text[:-3]).strip()
    # Inline formatting may wrap a declaration. Never strip characters from
    # a literal example, or discard trailing code comments or other requests.
    match = _SIGNATURE.search(text)
    params, hints = _signature(match)
    prefix = " ".join(text[:match.start()].split())
    tail = text[match.end():]
    if prefix.endswith("`") and tail.startswith("`"):
        prefix, tail = prefix[:-1].strip(), tail[1:]
    if (not prefix or len(prefix) > 180 or "body" in prefix.lower().split()
            or not (_PREAMBLE.fullmatch(prefix) or ops._PREFIX.fullmatch(prefix))):
        return
    if (not tail or not re.match(r"^(?:\s|[?:,.!](?:\s|$))", tail)
            or tail.strip().startswith(("->", "=>")) or tail.count('"""') not in (0, 2)):
        return
    if prefix == "def" and re.match(r":\s*\n\s*(?:return\b|\w+\s*=)", tail):
        return
    tail = tail.lstrip(" \t\r\n:.,?!").strip()
    if tail.startswith('"""'):
        desc, _, suffix = tail[3:].partition('"""')
        if suffix.strip() not in ("", "pass", "..."):
            return
        tail = desc
    marker = ops._EXAMPLE.search(tail)
    raw = tail[marker.start():] if marker else ""
    body = " ".join(tail[:marker.start() if marker else None].split())
    if raw and not re.fullmatch(_INDUCTIVE, body.strip(" .:"), re.I):
        body = re.sub(r"(?i)(?:^|\s)(?:for example|examples?|tests?|doctests?)\s*:?\s*$", "", body)
    tests = _examples([line.strip() for line in raw.splitlines() if line.strip()], match, len(params))
    body = _ONLY.sub("", body).strip(" .?!:")
    body = re.sub(r"(?i)^(?:in python\b[.,: ]*)?(?:(?:that|which|it should|should|to) )?", "", body)
    if body.lower() in ("pass", "...") or body.startswith(("=>", "->", "=")):
        return
    if (_STOP.search(body) or re.search(r"[\x00#@`{}()]|\b(?:def|assert)\b", body)
            or len(body.split()) > 100):
        return
    if not body and not tests:
        return
    return match, params, hints, body, tests


# Canonical single-step descriptions for the existing typed operations.
# Include only complete clauses. Negation, thresholds and ordering are
# semantic, so never take a partial keyword match.
_ALIASES = {
    "trim": "trim both ends|strip both ends|strip whitespace|trim whitespace|trim whitespace from both ends|trim whitespace both ends|strip whitespace from both ends|trim both ends of the string|trim it",
    "compact": "remove whitespace|remove all whitespace|delete whitespace|discard all whitespace characters",
    "spaces": "collapse whitespace|normalize whitespace|collapse whitespace to single spaces and trim",
    "letters": "keep only letters|keep only alphabetic characters|remove nonletters|discard nonletters|remove all non-letters",
    "digits": "keep only digits|keep only numeric digits|remove non-digits|remove nondigits",
    "no_digits": "remove digits|drop all digits|remove all digits",
    "alnum": "keep only alphanumeric characters|remove non-alphanumeric characters",
    "upper": "uppercase it|uppercase|convert to uppercase|convert the string to uppercase|make it uppercase|make all letters uppercase",
    "lower": "lowercase it|lowercase|convert to lowercase|convert the string to lowercase|make it lowercase|make all letters lowercase",
    "title": "convert to title case|title case|use title case",
    "casefold": "casefold|casefold it|apply case folding",
    "swapcase": "swap case|swap the case|invert case",
    "words": "reverse the words|reverse word order|reverse the order of the words",
    "word_count": "count the words|number of words|word count",
    "initials": "join the initials|extract the initials|join the first character of each word",
    "backwards": "reverse|reverse it|reverse the string|reverse the text|reverse the characters|reverse the order of characters|reverse what remains",
    "distinct": "deduplicate characters|remove duplicate characters|keep only the first occurrence of each character",
    "length": "length|count characters|number of characters",
    "palindrome": "check whether it is a palindrome|test for a palindrome",
    "positive": "check whether it is positive|check if it is positive",
    "negative": "check whether it is negative|check if it is negative",
    "even": "check whether it is even|check if it is even",
    "odd": "check whether it is odd|check if it is odd",
    "reverse": "reverse|reverse it|reverse the values|reverse the list|reverse order|reverse their order|reverse what remains",
    "ascending": "sort|sort it|sort ascending|sort the list|sort the values|sort in ascending order|sort from smallest to largest|sort from low to high",
    "descending": "sort descending|sort in reverse order|sort from largest to smallest|sort in descending order|sort from high to low",
    "unique": "deduplicate|remove duplicates|remove duplicate values|deduplicate in order|remove duplicates preserving order|keep the first occurrence of each value",
    "squares": "square each|square each value|square them|square the values|compute their squares",
    "cubes": "cube each item|cube each|cube them|cube the values|compute their cubes",
    "doubles": "double each|double the values|double each item|double them|multiply each by two",
    "magnitudes": "take absolute values|take the absolute value of each|replace each value by its absolute value",
    "total": "sum|sum it|return the sum|sum them|sum the values|sum the result|add them up|add up the values|compute the total|sum the list",
    "count": "return the length|count them|count the values|number of values|list length|count what remains",
    "absolute": "absolute value|absolute value of it|take the absolute value|take its absolute value|take the magnitude",
    "negate": "negate|negate it|reverse its sign|change the sign|multiply by negative one",
    "increment": "add one|increment|increment it|increase by one|add one to it",
    "decrement": "subtract one|decrement|decrement it|decrease by one|subtract one from it",
    "double": "double|double it|double the value|multiply by two|multiply it by two",
    "triple": "triple|triple it|triple the value|multiply by three|multiply it by three",
    "square": "square|square the value|square it|return its square|raise it to the second power",
    "cube": "cube|cube it|cube the value|raise it to the third power",
    "half": "halve it rounding down|floor divide by two|divide by two rounding down",
    "times": "multiply by operand|multiply it by operand",
    "plus": "add operand|add operand to it|add it to operand|increase by operand",
    "minus": "subtract operand|subtract operand from it|decrease by operand",
    "from_second": "subtract it from operand",
    "offset": "add operand to each item",
    "scale": "multiply each item by operand",
    "prefix": "check whether it starts with operand|check if it begins with operand",
    "suffix": "check whether it ends with operand|check if it ends with operand",
    "contains": "check whether it contains operand|check if it contains operand",
    "occurrences": "count occurrences of operand|count how many times operand appears",
    "remove": "remove all occurrences of operand|remove operand",
    "exclude": "remove every occurrence of operand|remove all occurrences of operand",
    "larger": "larger of it and operand|maximum of it and operand",
    "smaller": "smaller of it and operand|minimum of it and operand",
    "left": "rotate left by operand|rotate the list left by operand",
    "right": "rotate right by operand|rotate the list right by operand",
}


@lru_cache(maxsize=1)
def _vocabulary():
    words = [(label, phrase) for label, forms in _ALIASES.items() for phrase in forms.split("|")]
    for label, prop in (("positives", "positive"), ("negatives", "negative"), ("evens", "even"),
                        ("odds", "odd"), ("nonzero", "nonzero"), ("nonnegative", "nonnegative"),
                        ("nonpositive", "nonpositive")):
        for suffix in ("values", "integers", "numbers"):
            words.append((label, f"keep only {prop} {suffix}"))
            words.append((label, f"keep {prop} {suffix}"))
    for label, prop in (("positives", "nonpositive"), ("negatives", "nonnegative"),
                        ("nonpositive", "positive"), ("nonnegative", "negative"),
                        ("nonzero", "zero"), ("evens", "odd"), ("odds", "even")):
        words.append((label, f"remove {prop} values"))
    for label, prop in (("above", "greater than"), ("below", "less than"),
                        ("at_least", "at least"), ("at_most", "at most")):
        for prefix in ("keep", "keep only"):
            words.append((label, f"{prefix} values {prop} operand"))
    return ops.fit(words, [])["lexicon"]


_FINAL_TYPE = re.compile(
    r"(?:[.;,]\s*| )(?:(?:and )?(?:then|next|finally|lastly|after that|followed by)[, ]+|and )?"
    r"return (?:an? |the )?(?:new |resulting |final )?"
    r"(string|str|list(?: of integers)?|integer|int|number|boolean|bool|result|value)$", re.I)
_RESULT_TYPES = {"string": "str", "str": "str", "list": "list", "list of integers": "list",
                 "integer": "int", "int": "int", "number": "int", "boolean": "bool", "bool": "bool"}


def _description(desc, params, hints):
    # Keep the first parameter distinct from the current intermediate value.
    # Mentioning the original input in a later operation changes its meaning.
    given = re.match(rf"(?i)^(?:given|taking|takes?|on|for) ({ops._KIND})\b(?:[,.:] ?| and )", desc)
    if given:
        typ = ops._GIVEN[given[1].lower()]
        if hints[0] and hints[0] != typ:
            raise ValueError("Conflicting input types")
        hints[0] = typ
        desc = desc[given.end():]
    if re.search(r"\boperand\b", desc, re.I):
        raise ValueError("Ambiguous operand")
    # Check clause order before any names are replaced by neutral pronouns.
    # _options may also split a conjunction within a single clause.
    parts = [piece for part in ops._clauses(desc.lower()) for piece in part.split(" and ")]
    if any(re.search(rf"\b(?:{params[0].lower()}|supplied|input)\b", part) for part in parts[1:]):
        raise ValueError("Reference to original value after an operation")
    final = _FINAL_TYPE.search(desc)
    if final:
        typ = _RESULT_TYPES.get(final[1].lower())
        if typ and hints[2] and hints[2] != typ:
            raise ValueError("Conflicting output types")
        hints[2] = typ or hints[2]
        desc = desc[:final.start()]
    if len(params) == 2:
        desc = re.sub(rf"\b{params[1]}\b", "operand", desc)
    if params[0].lower() not in ("string", "list", "text", "value", "values", "numbers", "items"):
        desc = re.sub(rf"\b{params[0]}\b", "it", desc)
    desc = desc.lower().replace("in decreasing order", "in descending order").replace("in increasing order", "in ascending order")
    desc = re.sub(r"\b(?:retain|preserve)\b", "keep", desc)
    desc = re.sub(r"\b(?:drop|discard|delete|filter out)\b", "remove", desc)
    desc = re.sub(r"\bremove all (?=(?:even|odd|positive|negative|zero) )", "remove ", desc)
    desc = re.sub(r"\b(?:sort|arrange|order) (?:the )?(?:values|list|items|numbers) (?=in |from )", "sort ", desc)
    desc = re.sub(r"\b(?:the result|what remains|the remaining values)\b", "it", desc)
    desc = re.sub(r"\b(?:strictly )?(?:above|greater than) operand\b", "greater than operand", desc)
    desc = re.sub(r"\b(?:strictly )?(?:below|less than) operand\b", "less than operand", desc)
    desc = re.sub(r"\b(?:even|odd|positive|negative) (?:integers|values|numbers) only\b",
                  lambda m: "only " + m[0][:-5], desc)
    desc = re.sub(r"\b(?:double|triple|square|cube|negate|increment|decrement) it\b",
                  lambda m: m[0].split()[0], desc)
    desc = re.sub(r"\b(?:multiply|divide|increase|decrease) it by\b", lambda m: m[0].replace(" it", ""), desc)
    desc = re.sub(r"\b(?:it|values|numbers|integers) (?:that are |which are )?(?:strictly )?"
                  r"(greater than|less than|above|below|at least|at most) (?:0|zero)\b",
                  lambda m: {"greater than": "positive values", "above": "positive values",
                             "less than": "negative values", "below": "negative values",
                             "at least": "nonnegative values", "at most": "nonpositive values"}[m[1]], desc)
    return ops._clauses(desc)


def _example_chains(types):
    """Enumerate by depth, with an explicit ceiling on the trusted grammar."""
    rules = ops.rules()
    if len(rules) > 96:
        raise ValueError("Operation inventory exceeds example search budget")
    for size in (1, 2):
        for chain in itertools.product(rules, repeat=size):
            if rules[chain[0]][0] == types[0] and rules[chain[-1]][1] == types[2]:
                if ops.types(chain) == tuple(types):
                    yield chain


def _compose(match, params, hints, description, tests):
    # There is no trustworthy evidence for a header-only fallback when a
    # purported implementation conflicts with examples or type annotations.
    if len(params) > 2 or any(t in ("float", "list[str]") for t in hints):
        return
    types = ["list" if t == "list[int]" else t for t in hints]
    for args, expected in tests:
        for i, value in [*enumerate(args), (2, expected)]:
            actual = type(value).__name__
            if types[i] and actual != types[i]:
                return
            types[i] = actual
    inductive = not description or re.fullmatch(_INDUCTIVE, description, re.I)
    if inductive:
        if (len({repr(args) for args, _ in tests}) < 3 or len({repr(y) for _, y in tests}) < 2
                or any(all(type(args[i]) is type(y) and args[i] == y for args, y in tests)
                       for i in range(len(params)))):
            return
        chains = _example_chains(types)
    else:
        parts = _description(description, params, types)
        if not 1 <= len(parts) <= 4:
            return
        options = [ops._options(_vocabulary(), part) for part in parts]
        if any(not values for values in options):
            return
        chains = (sum(items, ()) for items in itertools.product(*options))
    proposed = None
    depth = None
    for i, chain in enumerate(chains):
        if inductive and proposed and len(chain) > depth:
            break
        if i >= (1024 if inductive else 128):
            raise ValueError("Ambiguous search")
        shape = ops.types(chain)
        if not shape or len(chain) > 4 or bool(shape[1]) != (len(params) == 2):
            continue
        if any(t and t != actual for t, actual in zip(types, shape)):
            continue
        if any(ops.apply(chain, args) != y for args, y in tests):
            continue
        answer = ops.render(chain, match[0], params)
        if proposed and proposed != answer:
            return
        proposed, depth = answer, len(chain)
    if not proposed and not inductive:
        raise ValueError("No type-compatible interpretation of supported operations")
    return proposed


def propose(text):
    if not isinstance(text, str) or len(text) > 2048 or "(" not in text:
        return None
    try:
        request = _request(text)
        if request is None:
            return None
        match, params, hints, description, tests = request
        answer = _compose(*request)
        header = f"def {match[0]}:"
        if answer:
            return ("program", answer) if valid(answer, header) else None
        if not tests:
            return "header", header
    except _PARSE_ERRORS:
        return None


# This checks shape and likely mistakes before suggesting a completion.
# It is not an execution sandbox. Never evaluate returned source here.
_BUILTINS = set("abs all any bool dict enumerate int len list max min range reversed round set sorted str sum tuple zip".split())
_METHODS = set("casefold count endswith find isalnum isalpha isdigit islower isspace isupper join lower "
               "lstrip replace rstrip split startswith strip swapcase title upper".split())
_ALLOWED = (ast.Name, ast.Load, ast.Store, ast.Constant, ast.List, ast.Tuple, ast.Set, ast.Dict,
            ast.Assign, ast.Return, ast.IfExp, ast.Subscript, ast.Slice, ast.Attribute, ast.Call,
            ast.keyword, ast.ListComp, ast.GeneratorExp, ast.comprehension, ast.BoolOp, ast.And,
            ast.Or, ast.Compare, ast.Eq, ast.NotEq, ast.Gt, ast.Lt, ast.GtE, ast.LtE, ast.In,
            ast.NotIn, ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod,
            ast.Pow, ast.UnaryOp, ast.Not, ast.USub, ast.UAdd)


def _expression(node, names):
    if not isinstance(node, _ALLOWED):
        return False
    if isinstance(node, ast.Name):
        return node.id in names
    if isinstance(node, ast.Constant):
        x = node.value
        return type(x) in (int, bool) and abs(x) < 1000000 or type(x) is str and len(x) <= 128
    if isinstance(node, ast.Call):
        fn = node.func
        if isinstance(fn, ast.Name):
            if fn.id not in _BUILTINS or fn.id in names:
                return False
        elif isinstance(fn, ast.Attribute):
            if fn.attr == "fromkeys":
                if not (isinstance(fn.value, ast.Name) and fn.value.id == "dict" and "dict" not in names):
                    return False
            elif fn.attr not in _METHODS or not _expression(fn.value, names):
                return False
        else:
            return False
        return (all(_expression(x, names) for x in node.args)
                and all(k.arg == "reverse" and _expression(k.value, names) for k in node.keywords))
    if isinstance(node, ast.Attribute):
        return False
    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        if len(node.generators) != 1:
            return False
        gen = node.generators[0]
        if (gen.is_async or not isinstance(gen.target, ast.Name) or not ops.prior.valid(gen.target.id)
                or not _expression(gen.iter, names)):
            return False
        scope = names | {gen.target.id}
        return _expression(node.elt, scope) and all(_expression(c, scope) for c in gen.ifs)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        if not isinstance(node.right, ast.Constant) or node.right.value not in (2, 3):
            return False
    return all(_expression(child, names) for child in ast.iter_child_nodes(node))


def valid(source, header):
    if (not isinstance(source, str) or not isinstance(header, str) or not 0 < len(source) <= 3072
            or not header.startswith("def ") or not header.endswith(":") or len(header) > 261
            or not source.startswith(header + "\n") or "#" in source or "\x00" in source):
        return False
    try:
        params, _ = _signature(_SIGNATURE.fullmatch(header[4:-1]))
        tree = ast.parse(source)
        if len(tree.body) != 1 or sum(1 for _ in ast.walk(tree)) > 256:
            return False
        fn = tree.body[0]
        if not isinstance(fn, ast.FunctionDef) or len(fn.body) > 6 or not isinstance(fn.body[-1], ast.Return):
            return False
        names = set(params)
        if fn.name in _BUILTINS:
            return False
        for stmt in fn.body:
            if isinstance(stmt, ast.Assign):
                if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
                    return False
            elif stmt is not fn.body[-1]:
                return False
            if not _expression(stmt.value, names):
                return False
            if isinstance(stmt, ast.Assign):
                name = stmt.targets[0].id
                if name in _BUILTINS or not ops.prior.valid(name):
                    return False
                names.add(name)
        return True
    except _PARSE_ERRORS:
        return False
