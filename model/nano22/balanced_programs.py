"""Paired short functions in the installed decoder's supported subset.

Rendered functions must also pass the caller's isolated execution gate.
The expected results come from the independent 2.1 reference algorithms.
"""
from itertools import product
from random import Random

from model.nano20 import code_data as clauses, programs
from model.nano21 import code_data, coding
from .prepare import structure


# A single change in the middle of a pipeline. Either flank can be absent.
# Keep descriptions here where the shorter 2.1 phrases can be ambiguous.
_LIST = "unique reverse ascending descending nonzero doubles magnitudes squares"
_NUMBER = "absolute negate half increment decrement double triple"
_TEXT = "trim distinct backwards words alnum letters compact no_digits"
_FAMILIES = {
    "parity": (_LIST, "evens odds", "doubles squares cubes unique total count reverse magnitudes"),
    "sign": ("unique reverse offset scale ascending descending cubes", "positives negatives", _LIST+" total count"),
    "boundary": (_LIST, "at_least at_most", _LIST+" total count"),
    "membership": (_LIST, "common without", _LIST+" total count"),
    "ordering": ("unique nonzero odds evens negatives positives above below", "ascending descending", "unique doubles cubes"),
    "scaling": ("evens odds nonzero positives negatives unique reverse", "squares cubes", "total reverse ascending descending unique"),
    "arithmetic": (_NUMBER, "plus minus", _NUMBER+" square cube"),
    "extrema": (_NUMBER, "larger smaller", _NUMBER+" square cube"),
    "adjustment": ("times plus minus absolute half negate", "increment decrement", "double triple square cube absolute negate"),
    "case": (_TEXT, "lower upper", "distinct backwards alphabetize"),
    "characters": ("trim distinct backwards words", "letters digits", "distinct backwards alphabetize length"),
    "sequence": ("trim letters digits alnum no_digits compact", "distinct backwards", "lower upper swapcase title"),
}
_WORDS = {
    "alnum": "keep only alphanumeric characters",
    "trim": "strip whitespace from both ends",
    "common": "keep each entry found in {arg}, in order with duplicates",
    "without": "discard entries found in {arg}, preserving order and duplicates among survivors",
    "at_least": "keep values greater than or equal to {arg}",
    "at_most": "keep values less than or equal to {arg}",
    "above": "keep values strictly above {arg}",
    "below": "keep values strictly below {arg}",
    "offset": "add {arg} to each number",
    "scale": "multiply each number by {arg}",
    "larger": "take the maximum of it and {arg}",
    "smaller": "take the minimum of it and {arg}",
    "minus": "subtract {arg} from it",
    "plus": "add {arg} to it",
    "times": "multiply it by {arg}",
    "half": "halve it rounding down",
    "count": "count the entries",
    "total": "sum the entries",
    "length": "count the characters",
    "unique": "keep the first occurrence of each value in order",
    "distinct": "keep the first occurrence of each character in order",
    "words": "reverse the whitespace-separated words and join with single spaces",
    "compact": "remove all whitespace",
    "title": "use Python title case",
    "alphabetize": "sort the characters by code point",
}
_TEMPLATES = (
    "Write a Python function {sig}. {task}",
    "Please implement {sig}. {task} Show the complete Python function.",
    "Can you code {sig}? {task} Show only the Python definition.",
    "Define {sig}. {task} Provide the complete Python function.",
    'Complete this Python function.\ndef {sig}:\n    """{task}"""',
    "I need a Python helper named {sig}. {task}",
)
_HELD = ("Could you build the Python helper {sig}? {task}",
         "Supply a Python implementation of {sig}. {task}")
_TYPES = {"int":"int", "str":"str", "list":"list[int]"}
_PARAMS = {"int":"x n amount score points", "str":"s phrase raw line message", "list":"xs nums data seq scores"}
_SECOND = {"int":"k b delta factor", "list":"ys other extra"}
_DEV_PAIRS = 5
_TRAIN_PAIRS = 180
_HELD_PARAMS = {"int":"base start", "str":"caption source", "list":"series readings"}


def _names(rng):
    verbs = ("read get make build find pick take load form run check show list map select "
             "apply format process adjust adapt revise compute update prepare derive convert "
             "scan parse handle return render report create collect extract evaluate fetch "
             "view output transform copy set put emit measure record resolve").split()
    nouns = ("item entry batch group part record row line result output answer step field "
             "sample key point block unit task value tag mark data order target metric grade "
             "test code event input case stage ticket request note draft query view report "
             "trial summary product level account range page model detail card form action "
             "option score section rule file job series plan label chunk node cell").split()
    pool = list(product(verbs, nouns))
    rng.shuffle(pool)
    return iter(f"{verb}_{noun}" for verb,noun in pool)


def _pair(family, chains, name, rng, dev):
    kind, second, out = programs.types(chains[0])
    inputs = code_data._probes(kind, second, rng)
    checks = [code_data._checks(c, inputs) for c in chains]
    if len({repr(x) for x in inputs}) != 10:
        raise ValueError("Need ten distinct probes")
    if sum(x != y for x,y in zip(*checks, strict=True)) < 2:
        return
    # Each step must affect at least one final answer. For example, reversing
    # before computing a sum and lowercasing digits both fail this gate.
    for chain,tests in zip(chains,checks,strict=True):
        if len({repr(v) for _,v in tests}) < 2:
            return
        for i in range(len(chain)):
            shorter = chain[:i]+chain[i+1:]
            if all(code_data._reference(shorter,args)==v for args,v in tests):
                return
    params = [rng.choice((_HELD_PARAMS if dev else _PARAMS)[kind].split())]
    if second:
        params.append(rng.choice(_SECOND[second].split()))
    if rng.randrange(2):
        sig = f"{name}({', '.join(params)})"
        types = [_TYPES[t] for t in (kind,second) if t]
        intro = f"Given {' and '.join(f'{p} of type {t}' for p,t in zip(params,types,strict=True))}, "
    else:
        args = [f"{p}: {_TYPES[t]}" for p,t in zip(params,(kind,second))]
        sig = f"{name}({', '.join(args)}) -> {_TYPES[out]}"
        intro = f"Starting with {params[0]}, "
    template = rng.choice(_HELD if dev else _TEMPLATES)
    separator = rng.choice((", then ", ". Next, ", " and then "))
    words = {}
    for key in sorted(set(chains[0]+chains[1])):
        if key in _WORDS:
            words[key] = _WORDS[key].format(arg=params[-1])
        else:
            choices = [s for s in clauses._PHRASES[key] if "return" not in s and "remain" not in s and "result" not in s]
            words[key] = rng.choice(choices)
    rows = []
    for chain,tests in zip(chains,checks,strict=True):
        task = intro + separator.join(words[k] for k in chain) + ". Return the result."
        q = template.format(sig=sig,task=task)
        a = programs.render(chain,sig,params)
        header = f"def {sig}:"
        if not coding.valid(a,header) or coding.propose(q) not in (("header",header),("program",a)):
            raise ValueError(f"Incompatible lesson for {chain}: {q}")
        rows.append((family,q,a,tests))
    return rows


def _split(dev,blocked):
    rng = Random(22451 if dev else 22450)
    # The same shuffled list assigns neutral, disjoint names independently of behavior.
    names = _names(Random(22452))
    if not dev:
        for _ in range(_DEV_PAIRS*len(_FAMILIES)):
            next(names)
    name = next(names)
    rows = []
    for family,(before,contrast,after) in _FAMILIES.items():
        pool = list(product(before.split()+[""],after.split()+[""]))
        rng.shuffle(pool)
        remaining = _DEV_PAIRS if dev else _TRAIN_PAIRS
        for i in range(len(pool)*32):
            first,last = pool[i%len(pool)]
            if dev and not (first and last):
                continue
            chains = [tuple(filter(None,(first,op,last))) for op in contrast.split()]
            if any(len(set(c))!=len(c) for c in chains):
                continue
            pair = _pair(family,chains,name,rng,dev)
            if not pair or any(structure(a) in blocked for _,_,a,_ in pair):
                continue
            rows.extend(pair)
            name = next(names)
            remaining -= 1
            if not remaining:
                break
        if remaining:
            raise ValueError(f"Insufficient {family} contrasts")
    return rows


def development():
    return _split(True,set())


def training():
    return _split(False,{structure(a) for _,_,a,_ in development()})
