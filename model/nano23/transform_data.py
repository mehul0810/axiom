"""Checked contrasts for short ordered sequences. Learn one step, test composition."""
from random import Random
import json

WORDS = ("hazel fern dog lighthouse seven jewel hills entry forest adventure song park "
         "apricot note lake lemon lime line garden broad bush flight bark sky banner leaf bee").split()
PAIRS = {
    "number": [
        ("sort ascending|sort from smallest to largest|sort in ascending order|sort the numbers",
         "sort descending|sort from largest to smallest|sort in descending order|sort in reverse order"),
        ("keep only even numbers|even numbers|even values|keep the evens|remove odd numbers",
         "keep only odd numbers|odd numbers|odd values|keep the odds|remove even numbers"),
        ("keep positive numbers|positive values|positive numbers|remove nonpositive numbers",
         "keep negative numbers|negative values|negative numbers|remove nonnegative numbers"),
        ("remove negative numbers|nonnegative numbers", "remove zeros|nonzero numbers"),
        ("minimum|smallest number|smallest value", "maximum|largest number|largest value"),
        ("sum|sum of the numbers|total|add them up", "difference between the largest and smallest"),
        ("double each value|double each number", "reverse the list|reverse the order"),
    ],
    "word": [
        ("convert to lowercase|lowercase the words|make them lowercase", "convert to uppercase|uppercase the words|make them uppercase"),
        ("initials|first letter of each word|first letters", "last letters|last letter of each word"),
        ("sort by length shortest first|sort shortest to longest","sort by length longest first|sort longest to shortest"),
        ("sort alphabetically|sort the words alphabetically|alphabetize|sort from a to z",
         "sort in reverse alphabetical order|sort from z to a"),
    ],
}
BOTH = [("first item|first element", "last item|last element"),
        ("second item|second element", "number of items|count the items|length"),
        ("reverse the list|reverse the order","remove duplicates|deduplicate|remove duplicates preserving order")]


def order(values, key=None):
    # Stable insertion independent of the runtime sort.
    key = key or (lambda v:v)
    result = []
    for v in values:
        index = sum(key(x)<=key(v) for x in result)
        result.insert(index,v)
    return result


def answers(kind,x):
    lowest = order(x)
    high = lowest[::-1]
    shared = [(x[0], x[-1]), (x[1],len(x)), (x[::-1],[v for i,v in enumerate(x) if v not in x[:i]])]
    if kind=="word":
        return [(list(map(str.lower,x)),list(map(str.upper,x))),
                ([w[:1] for w in x],[w[-1:] for w in x]),
                (order(x,len),order(x,lambda w:-len(w))), (lowest,high)] + shared
    return [(lowest,high),([v for v in x if not v&1],[v for v in x if v&1]),
            ([v for v in x if v>=1],[v for v in x if v<=-1]),
            ([v for v in x if v>=0],list(filter(bool,x))),
            (lowest[0], high[0]),(sum(x), high[0]-lowest[0]),
            ([v+v for v in x],list(reversed(x)))] + shared


def training():
    rng = Random(23119)
    rows = []
    for kind, contrasts in PAIRS.items():
        for index, (left,right) in enumerate(contrasts+BOTH):
            accepted = 0
            for i in range(150):
                if kind=="number":
                    x = [0,-2,3,*rng.sample(range(-99,100),5)]
                else:
                    x = rng.sample(WORDS,7)
                    if index == 0:
                        x[0] = x[0].title()
                x.append(x[2])
                rng.shuffle(x)
                a,b = answers(kind,x)[index]
                if a==b or str(a)==str(b) or not a or not b:
                    continue
                for choices,value in ((left,a),(right,b)):
                    words = choices.split("|")
                    op = words[accepted % len(words)]
                    command = "Return only the "+op if not op.startswith((
                        "sort","remove","reverse","keep","make","convert","count","double","deduplicate",
                        "add","uppercase","lowercase","alphabetize")) else op.capitalize()
                    if isinstance(value,list):
                        command += " as a JSON array"
                    source = json.dumps(x)
                    q = f"Given {source}, {command.lower()}." if i%2 else f"{command}: {source}"
                    answer = json.dumps(value,separators=(",",":")) if isinstance(value,list) else str(value)
                    rows.append((kind,q,answer))
                accepted += 1
                if accepted==40:
                    break
            if accepted!=40:
                raise ValueError("Not enough contrast pairs")
    return rows
