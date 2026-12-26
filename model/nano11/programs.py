"""Original single-function lessons. Only fixed internal code and literals run.

Each batch is checked before its first record is yielded. A seed controls all
choices. The generator reads no source files, model replies or test packets.
"""
from dataclasses import dataclass
import json
import os
import random
import re
import subprocess
import sys
from textwrap import indent
from typing import Callable


LANGUAGES = ("Python", "PHP", "JavaScript")
WORDS = ("lake pine rose sand rock door gate train water rain seed map ocean light "
         "gold plum moon beach fern green apple amber sky pool chair river snow hill "
         "mist honey desk book stone star wind orange red box boat gray fox").split()
KINDS = {
    "numbers": ("a list of integers", "numbers values scores counts items data"),
    "words": ("a list of lowercase ASCII words", "words tags labels names terms items"),
    "text": ("an ASCII string", "text line phrase message title"),
    "number": ("an integer from 0 to 12", "n size count limit"),
}


def compact(x):
    return json.dumps(x, separators=(",", ":"), allow_nan=False)


def inputs(r, kind):
    if kind == "number":
        return [r.randint(2, 12), 0, 1, 7]
    if kind == "text":
        a, b, c = r.sample(WORDS, 3)
        return [r.choice([f"{a} {b.title()} {a}", f" {b} {c.upper()} ", a+b, c.upper()]),
                "", "Ab aB", "x"]
    items = (r.choices(WORDS, k=r.randint(3, 7)) if kind == "words"
             else [r.randint(-10, 15) for _ in range(r.randint(3, 8))])
    items.insert(r.randint(0, len(items)), r.choice(items))
    return [items, [], items[:1], ["ab", "bat", "abc"] if kind == "words" else [-1, 0, 1, -2, 2]]


@dataclass(frozen=True)
class Rule:
    verb: str
    goal: str
    oracle: Callable
    body: str


def rules(r, kind, lang):
    """Code templates and a separately computed result for each task."""
    k = r.randint(2, 6)
    n = r.randint(1, 12)
    ch = r.choice("aeiourst")
    catalog = []

    def add(verb, goal, oracle, py, php, js):
        body = (py, php, js)[LANGUAGES.index(lang)]
        if not body.startswith(("for ", "if ", "out ", "seen ", "counts ", "def ", "prefix ")):
            body = "return " + body + ("" if lang == "Python" else ";")
        catalog.append(Rule(verb, goal, oracle, body))

    if kind in ("numbers", "words"):
        add("count", "count all elements, including duplicates", len,
            "len(x)", "count($x)", "x.length")
        add("reverse", "return all elements in reverse order", lambda a: list(reversed(a)),
            "x[::-1]", "array_reverse($x)", "x.slice().reverse()")
        add("unique", "drop duplicates, keeping first appearances in order", lambda a: list(dict.fromkeys(a)),
            "list(dict.fromkeys(x))", "array_values(array_unique($x))", "Array.from(new Set(x))")
        add("distinct_count", "count distinct elements", lambda a: len(set(a)),
            "len(set(x))", "count(array_unique($x))", "new Set(x).size")
        add("has_repeat", "return true if an element appears twice or more", lambda a: len(a) != len(set(a)),
            "len(set(x)) < len(x)", "count(array_unique($x)) < count($x)", "new Set(x).size < x.length")
        add("prefix", f"keep up to the first {k} elements in their original order", lambda a: a[:k],
            f"x[:{k}]", f"array_slice($x, 0, {k})", f"x.slice(0, {k})")
        add("tail", f"return the last {k} elements, or all if shorter", lambda a: a[-k:],
            f"x[-{k}:]", f"array_slice($x, -{k})", f"x.slice(-{k})")
        add("skip", f"remove the first {n} elements, leaving an empty list if too short", lambda a: a[n:],
            f"x[{n}:]", f"array_slice($x, {n})", f"x.slice({n})")
        add("rotate", "move the first element to the end, leaving an empty list unchanged",
            lambda a: a[1:]+a[:1], "x[1:] + x[:1]", "array_merge(array_slice($x, 1), array_slice($x, 0, 1))",
            "x.slice(1).concat(x.slice(0, 1))")
        add("repeat", "concatenate the list with itself", lambda a: a*2,
            "x + x", "array_merge($x, $x)", "x.concat(x)")
        add("sample", f"keep elements at zero-based indices divisible by {k}", lambda a: a[::k],
            f"x[::{k}]", f"array_values(array_filter($x, fn($i) => $i % {k} === 0, ARRAY_FILTER_USE_KEY))",
            f"x.filter((v, i) => i % {k} === 0)")
    if kind == "numbers":
        add("sum", "return the sum, using zero for an empty list", sum,
            "sum(x)", "array_sum($x)", "x.reduce((a, v) => a + v, 0)")
        add("range_width", "subtract the minimum from the maximum, returning zero for an empty list",
            lambda a: max(a)-min(a) if a else 0, "max(x) - min(x) if x else 0",
            "$x ? max($x) - min($x) : 0", "x.length ? Math.max(...x) - Math.min(...x) : 0")
        add("largest", "return the maximum value, or zero for an empty list", lambda a: max(a, default=0),
            "max(x, default=0)", "$x ? max($x) : 0", "x.length ? Math.max(...x) : 0")
        add("magnitude", "return the absolute value of each element in order", lambda a: list(map(abs, a)),
            "[abs(v) for v in x]", 'array_map("abs", $x)', "x.map(Math.abs)")
        add("square", "return a list of the squares in order", lambda a: [v**2 for v in a],
            "[v * v for v in x]", "array_map(fn($v) => $v * $v, $x)", "x.map(v => v * v)")
        add("scale", f"multiply each element by {k}, preserving order", lambda a: [v*k for v in a],
            f"[v * {k} for v in x]", f"array_map(fn($v) => $v * {k}, $x)", f"x.map(v => v * {k})")
        add("cap", f"replace every value greater than {n} by {n}, preserving order",
            lambda a: [min(n, v) for v in a], f"[min(v, {n}) for v in x]",
            f"array_map(fn($v) => min($v, {n}), $x)", f"x.map(v => Math.min(v, {n}))")
        add("has_low", f"return true if at least one value is less than {n}", lambda a: any(v<n for v in a),
            f"any(v < {n} for v in x)", f"count(array_filter($x, fn($v) => $v < {n})) > 0",
            f"x.some(v => v < {n})")
        add("count_high", f"count values strictly above {n}", lambda a: sum(v>n for v in a),
            f"sum(v > {n} for v in x)", f"count(array_filter($x, fn($v) => $v > {n}))",
            f"x.filter(v => v > {n}).length")
        add("multiples", f"keep only multiples of {k} in order, including zero",
            lambda a: [v for v in a if v%k == 0], f"[v for v in x if v % {k} == 0]",
            f"array_values(array_filter($x, fn($v) => $v % {k} === 0))", f"x.filter(v => v % {k} === 0)")
        add("positive_sum", "sum only positive elements, using zero if none qualify",
            lambda a: sum(max(v, 0) for v in a), "sum(v for v in x if v > 0)",
            "array_sum(array_filter($x, fn($v) => $v > 0))", "x.filter(v => v > 0).reduce((a, v) => a + v, 0)")
        add("energy", "sum the squares of all elements, using zero for an empty list",
            lambda a: sum(v*v for v in a), "sum(v ** 2 for v in x)",
            "array_sum(array_map(fn($v) => $v ** 2, $x))", "x.reduce((a, v) => a + v ** 2, 0)")
    if kind == "words":
        add("lengths", "return a list of word lengths in order", lambda a: list(map(len, a)),
            "[len(w) for w in x]", 'array_map("strlen", $x)', "x.map(w => w.length)")
        add("uppercase", "return every word in uppercase, preserving order", lambda a: list(map(str.upper, a)),
            "[w.upper() for w in x]", 'array_map("strtoupper", $x)', "x.map(w => w.toUpperCase())")
        add("join", "join the words with one hyphen between neighbors", "-".join,
            '"-".join(x)', 'implode("-", $x)', 'x.join("-")')
        add("long", f"keep words of length at least {k}, preserving order",
            lambda a: [w for w in a if len(w)>=k], f"[w for w in x if len(w) >= {k}]",
            f"array_values(array_filter($x, fn($w) => strlen($w) >= {k}))", f"x.filter(w => w.length >= {k})")
        add("containing", f'keep only words containing "{ch}", in order',
            lambda a: [w for w in a if ch in w], f'[w for w in x if "{ch}" in w]',
            f'array_values(array_filter($x, fn($w) => str_contains($w, "{ch}")))',
            f'x.filter(w => w.includes("{ch}"))')
        add("total_length", "count all letters across the words", lambda a: len("".join(a)),
            "sum(len(w) for w in x)", 'strlen(implode("", $x))', 'x.join("").length')
        add("longest_size", "return the longest word length, or zero if empty",
            lambda a: max(map(len, a), default=0), "max(map(len, x), default=0)",
            '$x ? max(array_map("strlen", $x)) : 0', "Math.max(0, ...x.map(w => w.length))")
    if kind == "text":
        add("length", "return its length including spaces", len, "len(x)", "strlen($x)", "x.length")
        add("reverse", "return the characters in reverse order", lambda a: "".join(reversed(a)),
            "x[::-1]", "strrev($x)", 'x.split("").reverse().join("")')
        add("upper", "convert all letters to uppercase", str.upper,
            "x.upper()", "strtoupper($x)", "x.toUpperCase()")
        add("lower", "convert all letters to lowercase", str.lower,
            "x.lower()", "strtolower($x)", "x.toLowerCase()")
        add("strip", "remove leading and trailing space characters", lambda a: a.strip(" "),
            'x.strip(" ")', 'trim($x, " ")', 'x.replace(/^ +| +$/g, "")')
        add("snake", "lowercase all letters and replace each space with an underscore",
            lambda a: a.lower().replace(" ", "_"), 'x.lower().replace(" ", "_")',
            'str_replace(" ", "_", strtolower($x))', 'x.toLowerCase().replaceAll(" ", "_")')
        add("remove", f'delete all lowercase "{ch}" characters', lambda a: a.replace(ch, ""),
            f'x.replace("{ch}", "")', f'str_replace("{ch}", "", $x)', f'x.replaceAll("{ch}", "")')
        add("count", f'count occurrences of lowercase "{ch}"', lambda a: a.count(ch),
            f'x.count("{ch}")', f'substr_count($x, "{ch}")', f'x.split("{ch}").length - 1')
        add("includes", f'return true if the text contains lowercase "{ch}"', lambda a: ch in a,
            f'"{ch}" in x', f'str_contains($x, "{ch}")', f'x.includes("{ch}")')
        add("prefix", f"return at most the first {k} characters", lambda a: a[:k],
            f"x[:{k}]", f"substr($x, 0, {k})", f"x.slice(0, {k})")
        add("repeat", f"repeat the complete string {k} times", lambda a: a*k,
            f"x * {k}", f"str_repeat($x, {k})", f"x.repeat({k})")
    if kind == "number":
        add("multiple", f"test whether the number is divisible by {k}, returning a boolean",
            lambda a: a%k == 0, f"x % {k} == 0", f"$x % {k} === 0", f"x % {k} === 0")
        add("blocks", f"return the number of complete groups of {k} units", lambda a: a//k,
            f"x // {k}", f"intdiv($x, {k})", f"Math.floor(x / {k})")
        add("remainder", f"return the remainder after dividing by {k}", lambda a: a%k,
            f"x % {k}", f"$x % {k}", f"x % {k}")
        add("triangular", "sum the integers from zero through the input inclusive", lambda a: sum(range(a+1)),
            "x * (x + 1) // 2", "intdiv($x * ($x + 1), 2)", "x * (x + 1) / 2")
        add("countdown", "list every integer from the input down to zero, inclusive",
            lambda a: list(range(a, -1, -1)), "list(range(x, -1, -1))",
            "range($x, 0)", "Array.from({length: x + 1}, (_, i) => x - i)")
        add("powers", "return a list of the squares of zero through the input inclusive",
            lambda a: [v*v for v in range(a+1)], "[i*i for i in range(x + 1)]",
            "array_map(fn($i) => $i * $i, range(0, $x))", "Array.from({length: x + 1}, (_, i) => i*i)")
    if lang == "Python" and kind == "numbers":
        add("prefix_sums", "return the running totals in order, one per element",
            lambda a: [sum(a[:i+1]) for i in range(len(a))],
            "out = []\ntotal = 0\nfor v in x:\n    total += v\n    out.append(total)\nreturn out", "", "")
        add("differences", "return each value after the first minus its predecessor in order",
            lambda a: [v-u for u,v in zip(a, a[1:])],
            "[x[i] - x[i-1] for i in range(1, len(x))]", "", "")
        add("sorted_unique", "return all distinct elements in ascending order",
            lambda a: sorted(dict.fromkeys(a)), "sorted(set(x))", "", "")
        add("weighted_sum", "multiply each element by its one-based index and return their sum",
            lambda a: sum(a[i]*(i+1) for i in range(len(a))),
            "sum(i*v for i, v in enumerate(x, 1))", "", "")
        add("first_repeat", "return the index of the first repeated occurrence (zero-based), or -1 if none",
            lambda a: next((i for i,v in enumerate(a) if v in a[:i]), -1),
            "seen = set()\nfor i, v in enumerate(x):\n    if v in seen:\n        return i\n    seen.add(v)\nreturn -1", "", "")
    if lang == "Python" and kind == "words":
        add("frequency", "return a dictionary mapping each word to its frequency",
            lambda a: {w:a.count(w) for w in a},
            "counts = {}\nfor w in x:\n    counts[w] = counts.get(w, 0) + 1\nreturn counts", "", "")
        add("group_lengths", "return the word lengths in ascending order, including repeats",
            lambda a: sorted(len(w) for w in a), "sorted(map(len, x))", "", "")
        add("stable_sort", "sort by increasing word length, retaining input order for ties",
            lambda a: [w for _,_,w in sorted((len(w),i,w) for i,w in enumerate(a))], "sorted(x, key=len)", "", "")
    if lang == "Python" and kind == "text":
        add("swap_case", "swap uppercase and lowercase letters without changing spaces",
            lambda a: "".join(c.lower() if c.isupper() else c.upper() for c in a), "x.swapcase()", "", "")
        add("letters", "count the alphabetic characters",
            lambda a: len([c for c in a if c.isalpha()]), "sum(c.isalpha() for c in x)", "", "")
        add("reverse_words", "split on whitespace and join the words in reverse order with single spaces",
            lambda a: " ".join(a.split()[::-1]), '" ".join(reversed(x.split()))', "", "")
    if lang == "Python" and kind == "number":
        import math
        add("factorial", "return its factorial, taking zero factorial to be one", math.factorial,
            "def rec(i):\n    if i < 2:\n        return 1\n    return i * rec(i - 1)\nreturn rec(x)", "", "")
        add("sequence", "generate the first n Fibonacci numbers starting at 0, 1, where n is the input",
            lambda a: [0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89][:a],
            "out = []\na, b = 0, 1\nfor _ in range(x):\n    out.append(a)\n    a, b = b, a + b\nreturn out", "", "")
        add("binary", "return the binary representation as a string with no prefix or leading zeroes except for zero itself",
            lambda a: format(a, "b"), "bin(x)[2:]", "", "")
        add("divisors", "list all positive divisors in ascending order, giving an empty list for zero",
            lambda a: list(filter(lambda d: a%d == 0, range(1, a+1))),
            "[d for d in range(1, x + 1) if x % d == 0]", "", "")
    if lang == "Python" and kind == "numbers":
        add("chunks", f"split it into consecutive sublists of {k}, retaining any short final chunk",
            lambda a: [a[i:i+k] for i in range(0, len(a), k)], f"[x[i:i+{k}] for i in range(0, len(x), {k})]", "", "")
        add("pairs", "list every neighboring pair as a two-item list in order, including overlaps",
            lambda a: [a[i-1:i+1] for i in range(1, len(a))], "[list(pair) for pair in zip(x, x[1:])]", "", "")
        add("neighbors", "return true if any neighboring values are equal",
            lambda a: any(a[i] == a[i-1] for i in range(1,len(a))), "any(a == b for a, b in zip(x, x[1:]))", "", "")
        add("ascending", "return true if already sorted in nondecreasing order",
            lambda a: a == sorted(a), "all(a <= b for a, b in zip(x, x[1:]))", "", "")
        add("middle", "return the element at index floor(length / 2) after sorting ascending, or zero if empty",
            lambda a: sorted(a)[len(a)//2] if a else 0, "sorted(x)[len(x) // 2] if x else 0", "", "")
        add("positions", f"return all zero-based indices of the value {k} in ascending order",
            lambda a: [i for i in range(len(a)) if a[i]==k], f"[i for i, v in enumerate(x) if v == {k}]", "", "")
        add("windows", f"list sums of consecutive windows of width {k} in order, moving one step at a time",
            lambda a: [sum(a[i:i+k]) for i in range(len(a)-k+1)],
            f"prefix = [0]\nfor v in x:\n    prefix.append(prefix[-1] + v)\nreturn [prefix[i] - prefix[i-{k}] for i in range({k}, len(prefix))]", "", "")
    return catalog


def pipeline(r, lang):
    """Compose a branch, a transformation and a reduction in the target language."""
    k, n = r.randint(2, 7), r.randint(1, 9)
    pred, test, keep = r.choice([
        (f"less than {n}", f"v < {n}", lambda v: v < n),
        (f"greater than {n}", f"v > {n}", lambda v: v > n),
        (f"at least {n}", f"v >= {n}", lambda v: v >= n),
        (f"divisible by {k}", f"v % {k} == 0", lambda v: v % k == 0),
        (f"not divisible by {k}", f"v % {k} != 0", lambda v: v % k != 0),
    ])
    desc, expr, apply = r.choice([
        ("square it", "v * v", lambda v: v*v),
        (f"add {k} to it", f"v + {k}", lambda v: v+k),
        (f"subtract {n} from it", f"v - {n}", lambda v: v-n),
        (f"multiply it by {k}", f"v * {k}", lambda v: v*k),
        ("negate it", "-v", lambda v: -v),
    ])
    collect = r.choice((True, False))
    final = ("list the results in order" if collect else "sum the results, returning zero if none qualify")
    goal = f"select the values {pred}, then for each selected value {desc} and {final}"
    initial = "[]" if collect else "0"
    if lang == "Python":
        action = f"out.append({expr})" if collect else f"out += {expr}"
        body = f"out = {initial}\nfor v in x:\n    if {test}:\n        {action}\nreturn out"
    elif lang == "PHP":
        action = ("$out[] = " if collect else "$out += ") + expr.replace("v", "$v")
        body = (f"$out = {initial};\nforeach ($x as $v) {{\n    if ({test.replace('v', '$v')}) {{\n"
                f"        {action};\n    }}\n}}\nreturn $out;")
    else:
        action = f"out.push({expr})" if collect else f"out += {expr}"
        body = (f"let out = {initial};\nfor (const v of x) {{\n    if ({test}) {{\n"
                f"        {action};\n    }}\n}}\nreturn out;")

    def oracle(a):
        values = list(map(apply, filter(keep, a)))
        return values if collect else sum(values)

    return Rule("filter_map" if collect else "filter_sum", goal, oracle, body)


@dataclass(frozen=True)
class Function:
    lang: str
    rule: Rule
    name: str
    arg: str
    inputs: list

    @property
    def signature(self):
        if self.lang == "Python":
            return f"def {self.name}({self.arg}):"
        return f"function {self.name}({'$' if self.lang == 'PHP' else ''}{self.arg})"

    def source(self):
        body = indent(re.sub(r"\bx\b", self.arg, self.rule.body), "    ")
        if self.lang == "Python":
            return f"{self.signature}\n{body}"
        return f"{self.signature} {{\n{body}\n}}"

    def call(self, v):
        return f"{self.name}({json.dumps(v)})"


def verify(batch, snippets=()):
    """Isolate each generated function's scope and test four inputs in one process per language."""
    commands = {"Python": [sys.executable, "-I", "-S", "-"], "PHP": ["php", "-n"],
                "JavaScript": ["node", "-"]}
    env = {k: os.environ[k] for k in ("PATH", "HOME", "TMPDIR") if k in os.environ}
    for lang, cmd in commands.items():
        checks = [f for f in batch if f.lang == lang]
        exact = [(src, expected) for language, src, expected in snippets if language == lang]
        if not checks and not exact:
            continue
        chunks = [{"PHP": "<?php", "Python": "import json", "JavaScript": '"use strict";'}[lang]]
        for i, f in enumerate(checks):
            outputs = "[" + ", ".join(f.call(v) for v in f.inputs) + "]"
            if lang == "Python":
                chunks.append(f"{f.source()}\nprint(json.dumps({outputs}))")
            elif lang == "PHP":
                chunks.append(f'namespace Lesson{i};\n{f.source()}\necho json_encode({outputs}), "\\n";')
            else:
                chunks.append(f"{{\n{f.source()}\nconsole.log(JSON.stringify({outputs}));\n}}")
        for i, (src, _) in enumerate(exact):
            if lang == "PHP":
                chunks.append(f'namespace Trace{i};\n' + src.removeprefix("<?php\n") + ' echo "\\n";')
            elif lang == "JavaScript":
                chunks.append("{\n" + src + "\n}")
            else:
                chunks.append(src)
        proc = subprocess.run(cmd, text=True, input="\n".join(chunks), capture_output=True,
                              env=env, timeout=60)
        lines = proc.stdout.splitlines()
        if proc.returncode or proc.stderr or len(lines) != len(checks) + len(exact):
            raise ValueError(f"{lang} interpreter check failed: {proc.stderr[:400]} {proc.stdout[-400:]}")
        for line, (src, answer) in zip(lines[len(checks):], exact, strict=True):
            if line != answer:
                raise ValueError(f"{lang} printed output mismatch: {src}: {line!r} vs {answer!r}")
        for f, line in zip(checks, lines[:len(checks)], strict=True):
            expected = compact([f.rule.oracle(v) for v in f.inputs])
            if compact(json.loads(line)) != expected:
                raise ValueError(f"{lang} semantic mismatch for {f.source()} {f.inputs}: {line} vs {expected}")


def implementation(r, f, kind, catalog, checks):
    desc = KINDS[kind][0]
    prefix = r.choice(["Implement", "Write", "Define", "Create"])
    spec = f"{prefix} a {f.lang} function named {f.name} taking {desc} to {f.rule.goal}."
    instruction = r.choice(["Return just the function.", "Output code only.", "Reply only with the complete function."])
    if f.lang == "PHP":
        instruction += " Omit the PHP opening tag."
    start = f.inputs[0]
    value = f.rule.oracle(start)
    literal = repr(value) if f.lang == "Python" else json.dumps(value)
    example = f"{f.call(start)} should return {literal}."
    variant = r.randrange(6)
    if variant == 0:
        # The distractor must actually fail the given example.
        alternatives = [rule for rule in catalog if compact(rule.oracle(start)) != compact(f.rule.oracle(start))]
        if alternatives:
            wrong = Function(f.lang, r.choice(alternatives), f.name, f.arg, f.inputs)
            checks.append(wrong)
            return (f"Fix this {f.lang} function. Given {desc}, it must {f.rule.goal}. "
                    f"{example} {instruction}\n{wrong.source()}"), f.source()
    if variant == 1 and f.lang == "Python":
        goal = f.rule.goal[0].upper() + f.rule.goal[1:]
        return (f"Complete this Python function for {desc}. {instruction}\n{f.signature}\n"
                f'    """{goal}.\n    {example}\n    """'), f.source()
    if variant == 2:
        query = f"How can I {f.rule.goal} in {f.lang} given {desc}? Show {f.name} and one example."
        return query, f"\x60\x60\x60{f.lang.lower()}\n{f.source()}\n\x60\x60\x60\n\n{example}"
    if variant == 3:
        return f"{spec} {instruction}\n{f.signature}", f.source()
    return f"{spec} {example} {instruction}", f.source()


def execution(r, f, snippets):
    start = f.inputs[0]
    result = f.rule.oracle(start)
    call = f.call(start)
    if f.lang == "Python":
        display = f"print({call})"
        expected = str(result)
    elif f.lang == "PHP":
        display = f"echo json_encode({call});"
        expected = compact(result)
    else:
        display = f"console.log(JSON.stringify({call}));"
        expected = compact(result)
    title = r.choice(["What does this {lang} code print?", "Predict the output of the following {lang} snippet.",
                      "Trace this {lang} program. What is printed?", "What is the output in {lang}?"])
    constraint = r.choice(["Output only.", "Give only the printed result.", "No explanation or code fences.",
                           "Return just the output."])
    snippet = f"{f.source()}\n{display}"
    # Also exercise short, top-level programs in which the function name
    # gives no clue about the operation.
    if f.rule.body.startswith("return ") and r.randrange(3) == 0:
        name = "$" + f.arg if f.lang == "PHP" else f.arg
        prefix = "const " if f.lang == "JavaScript" else ""
        end = "" if f.lang == "Python" else ";"
        expression = f.source().split("return ", 1)[1].removesuffix("\n}").removesuffix(";")
        snippet = f"{prefix}{name} = {json.dumps(start)}{end}\n" + display.replace(call, expression)
    if f.lang == "PHP":
        snippet = "<?php\n" + snippet
    snippets.append((f.lang, snippet, expected))
    return f"{title.format(lang=f.lang)} {constraint}\n{snippet}", expected


def retrieval(r, lang, kind, catalog, checks):
    size = r.randint(5, min(24, len(catalog)))
    labels = r.sample(WORDS, size)
    functions = [Function(lang, rule, "compute_"+label, r.choice(KINDS[kind][1].split()), inputs(r, kind))
                 for rule, label in zip(r.sample(catalog, size), labels)]
    checks.extend(functions)
    target = r.choice(functions)
    directive = r.choice(["Identify the function", "Find the routine", "Which function is designed"])
    prompt = (f"{directive} to {target.rule.goal} given {KINDS[kind][0]}. "
              f"Return only the {lang} function name.\n\n")
    return prompt + "\n\n".join(f.source() for f in functions), target.name


def records(seed: int):
    """Deterministic infinite stream. Only emit batches after all execution checks."""
    r = random.Random(seed)
    while True:
        rows, checks, snippets = [], [], []
        for _ in range(1024):
            lang = r.choices(LANGUAGES, weights=[70, 15, 15])[0]
            kind = r.choices(list(KINDS), weights=[46, 21, 23, 10])[0]
            catalog = rules(r, kind, lang)
            category = r.choices(["implementation", "execution", "retrieval"], weights=[52, 45, 3])[0]
            if category == "retrieval":
                prompt, answer = retrieval(r, lang, kind, catalog, checks)
            else:
                rule = pipeline(r, lang) if kind == "numbers" and r.random() < .48 else r.choice(catalog)
                arg = r.choice(KINDS[kind][1].split())
                name = rule.verb + "_" + arg
                f = Function(lang, rule, name, arg, inputs(r, kind))
                checks.append(f)
                if category == "implementation":
                    prompt, answer = implementation(r, f, kind, catalog, checks)
                else:
                    prompt, answer = execution(r, f, snippets)
            if not answer.strip() or answer.strip() != answer:
                continue
            rows.append((category, prompt, answer))
        verify(checks, snippets)
        yield from rows
