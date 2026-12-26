"""Short, locally written contrast pairs with independent executable targets."""
from itertools import product
from random import Random

from model.nano20 import programs as ops
from model.nano21 import code_data as oracle, coding


# Each alternative is an instruction about the current value. The paired
# version changes a single requirement while preserving the input interface.
_FORMS = {
    "trim": "trim whitespace|strip leading and trailing whitespace|strip whitespace from both ends|trim both ends|strip the surrounding whitespace|remove whitespace from the start and end|trim the string",
    "compact": "remove all whitespace|strip out all whitespace|delete every whitespace character",
    "spaces": "normalize whitespace|collapse runs of whitespace to single spaces and trim",
    "letters": "keep only letters|remove nonletters|retain alphabetic characters",
    "digits": "keep only digits|remove nondigits|retain digit characters",
    "no_digits": "remove the digits|drop all digits|filter out digits",
    "alnum": "keep only alphanumeric characters|keep letters and digits",
    "upper": "convert it to uppercase|uppercase the text|make it uppercase|convert to upper case|uppercase it|turn it into uppercase",
    "lower": "convert it to lowercase|lowercase the text|make it lowercase|convert to lower case|lowercase it|turn it into lowercase",
    "title": "convert to title case|apply title case",
    "swapcase": "swap the case|invert the case of each letter",
    "backwards": "reverse the string|reverse it|reverse the order of characters",
    "alphabetize": "sort the characters|order the characters by code point",
    "distinct": "remove duplicate characters in order|keep the first occurrence of each character",
    "length": "count the characters|compute its length|count how many characters remain",
    "word_count": "count the words|compute the word count|count whitespace-separated words",
    "evens": "keep only even integers|remove odd values|filter out odds|keep the evens|select even numbers|keep only numbers divisible by 2",
    "odds": "keep only odd integers|remove even values|filter out evens|keep the odds|select odd numbers",
    "positives": "keep positive numbers|retain the positives|keep only values greater than zero|discard nonpositive entries",
    "negatives": "keep negative numbers|retain the negatives|keep only values less than zero|discard nonnegative entries",
    "nonnegative": "drop negative values|keep nonnegative numbers|remove negatives|keep values greater than or equal to zero",
    "nonpositive": "drop positive values|keep nonpositive numbers|remove positives|keep values less than or equal to zero",
    "nonzero": "remove zeros|drop zero values|keep only nonzero numbers",
    "above": "keep values strictly above @|keep values greater than @|keep values larger than @|keep values above @",
    "below": "keep values strictly below @|keep values less than @|keep values smaller than @|keep values below @",
    "at_least": "keep values at least @|keep values greater than or equal to @|discard values below @",
    "at_most": "keep values at most @|keep values less than or equal to @|discard values above @",
    "unique": "remove duplicates preserving order|keep the first occurrence of each value|deduplicate in order|remove duplicate numbers",
    "reverse": "reverse the list|reverse their order|reverse the order of the elements|reverse it",
    "ascending": "sort ascending|sort in ascending order|sort from smallest to largest|sort the values|sort the list",
    "descending": "sort descending|sort in descending order|sort from largest to smallest|sort in reverse order",
    "squares": "square each value|square each|square them|compute their squares",
    "cubes": "cube each value|cube each|cube them|compute their cubes",
    "doubles": "double each value|double each|double them|multiply each value by two",
    "magnitudes": "take absolute values|replace each number with its absolute value",
    "total": "sum the values|sum them|compute their sum|add them up|compute the total|sum the list",
    "count": "count the values|count them|count how many remain|compute the length of the list",
    "offset": "add @ to every number|increase each element by @",
    "scale": "multiply each value by @|scale every item by @",
    "left": "rotate the list left by @ positions|rotate left by @",
    "right": "rotate the list right by @ positions|rotate right by @",
    "increment": "add one|increment the value|increase it by one",
    "decrement": "subtract one|decrement the value|decrease it by one",
    "double": "double it|multiply it by two|double the value|multiply by two",
    "triple": "triple it|multiply it by three|triple the value|multiply by three",
    "square": "square the value|compute its square|square it|raise it to the second power",
    "cube": "cube the value|compute its cube|cube it|raise it to the third power",
    "absolute": "take the absolute value|take its absolute value|compute the absolute value of it",
    "negate": "negate the value|reverse its sign|negate it",
    "plus": "add @|add @ to it|add it to @|increase it by @|add it and @",
    "minus": "subtract @|subtract @ from it|decrease it by @",
    "from_second": "subtract it from @",
    "times": "multiply by @|multiply it by @|scale it by @",
    "larger": "take the maximum of it and @|take the larger of it and @",
    "smaller": "take the minimum of it and @|take the smaller of it and @",
    "odd": "check whether it is odd|test for oddness",
    "even": "check whether it is even|test for evenness",
    "negative": "check whether it is negative|test if it is negative",
    "positive": "check whether it is positive|test if it is positive",
}

# The middle column is the contrast. A leading or trailing operation is optional.
_GROUPS = (
    ("", "trim compact", "upper lower title backwards length"),
    ("", "trim spaces", "upper lower backwards length"),
    ("", "letters digits", "length backwards distinct alphabetize"),
    ("", "no_digits alnum", "distinct length backwards lower"),
    ("trim spaces letters alnum compact distinct", "lower upper", "backwards distinct alphabetize"),
    ("trim spaces letters", "title swapcase", "backwards distinct"),
    ("upper lower trim", "backwards alphabetize", "distinct"),
    ("trim letters compact", "distinct backwards", "length lower"),
    ("upper lower", "word_count length", "increment double"),
    ("", "evens odds", "total count ascending descending squares cubes doubles unique reverse"),
    ("", "positives negatives", "total count squares descending unique magnitudes"),
    ("", "nonpositive nonnegative", "ascending count total unique"),
    ("", "nonzero unique", "total count ascending descending"),
    ("unique reverse", "above below", "count total squares doubles"),
    ("unique reverse", "at_least at_most", "total count descending reverse"),
    ("evens odds positives negatives", "ascending descending", "unique"),
    ("evens odds nonzero", "squares cubes", "total reverse descending"),
    ("evens odds unique", "doubles magnitudes", "total ascending"),
    ("evens odds unique squares", "count total", "increment square"),
    ("evens odds nonzero", "offset scale", "total ascending"),
    ("unique ascending", "left right", "doubles"),
    ("double triple square", "increment decrement", "absolute negate double"),
    ("increment decrement absolute", "double triple", "square negate"),
    ("plus minus times", "square cube", "increment decrement"),
    ("plus minus times", "absolute negate", "increment double"),
    ("double triple", "plus minus", "double square absolute cube negate"),
    ("increment square", "times plus", "absolute double"),
    ("increment decrement", "minus from_second", "double"),
    ("double increment", "larger smaller", "negate"),
    ("plus minus increment total", "odd even", ""),
    ("plus minus increment total", "negative positive", ""),
)
_TEXTS = (
    "Please implement {sig}. {steps} Return the result.",
    "Write a Python function named {sig}. {steps}",
    "Build a Python helper called {sig}. {steps} Provide only the function.",
    'Complete this Python function.\ndef {sig}:\n    """{steps}"""',
    "Could you define {sig} in Python? {steps}",
)
_KINDS = {"list":"list[int]", "int":"int", "str":"str", "bool":"bool"}


def _checks(chain, inputs):
    probes = oracle._checks(chain, inputs)
    if len({repr(y) for _,y in probes}) < 2:
        return
    for index in range(len(chain)):
        short = chain[:index] + chain[index+1:]
        if short and ops.types(short) and ops.types(short)[0] == ops.types(chain)[0]:
            if not any(oracle._reference(short, args) != y for args,y in probes):
                return
    return probes


def _pair(chains, name, rng, forms):
    source, second, target = ops.types(chains[0])
    inputs = oracle._probes(source, second, rng)
    if len(set(map(repr,inputs))) != 10:
        raise ValueError("Repeated probes")
    tests = [_checks(c,inputs) for c in chains]
    if not all(tests) or sum(x != y for x,y in zip(*tests, strict=True)) < 2:
        return
    params = [rng.choice({"list":"scores vals amounts batch", "str":"phrase s line raw",
                          "int":"amount points n x"}[source].split())]
    if second:
        params.append(rng.choice("delta k limit step".split()))
    args = ", ".join(f"{p}: {_KINDS[t]}" for p,t in zip(params,(source,second)))
    sig = f"{name}({args}) -> {_KINDS[target]}"
    template = rng.choice(_TEXTS)
    words = {}
    for label in sorted(set(chains[0]+chains[1])):
        options = forms[label]
        phrase = options.pop()
        options.insert(0,phrase)
        words[label] = phrase.replace("@",params[-1])
    pair = []
    for chain, probes in zip(chains, tests, strict=True):
        steps = ", then ".join(words[label] for label in chain) + "."
        steps = steps[0].upper() + steps[1:]
        q = template.format(sig=sig,steps=steps)
        answer = ops.render(chain,sig,params)
        if not coding.valid(answer, f"def {sig}:"):
            raise ValueError("Invalid program")
        pair.append((f"{source}_{len(chain)}",q,answer,probes))
    return pair


def training():
    rng = Random(230315)
    prefixes = "process combine read make compute adapt choose prepare check find collect update extract convert normalize reduce change revise measure transform".split()
    nouns = "batch field group list output entry sample data text values object name label note input record value series score amount result report index count order level rating points unit length sum subtotal raw key answer total event pair test packet line part step stage item rule option choice request range change charge price state metric quantity set row code tag".split()
    names = list(product(prefixes,nouns))
    rng.shuffle(names)
    forms = {label:options.split("|") for label,options in _FORMS.items()}
    rows = []
    for before, contrast, after in _GROUPS:
        contexts = list(product(before.split()+[""],after.split()+[""]))
        rng.shuffle(contexts)
        needed = 32
        for i in range(300):
            first, last = contexts[i % len(contexts)]
            chains = [tuple(filter(None, (first,op,last))) for op in contrast.split()]
            if any(len(set(c))!=len(c) for c in chains):
                continue
            if not ops.types(chains[0]) or ops.types(chains[0]) != ops.types(chains[1]):
                continue
            pair = _pair(chains, "_".join(names[-1]), rng, forms)
            if pair:
                names.pop()
                rows.extend(pair)
                needed -= 1
                if not needed:
                    break
        if needed:
            raise ValueError("Insufficient contrast pairs for " + contrast)
    return rows
