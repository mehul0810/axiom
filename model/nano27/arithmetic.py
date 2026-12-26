"""Finite expression language over one use per source quantity."""
from functools import lru_cache
from itertools import combinations
import operator
import re

OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "//": operator.floordiv}
LIMIT = 1_000_000
NUM = re.compile(r"\b[0-9]+\b")


def numbers(text):
    values = NUM.findall(text)
    if (not 2 <= len(values) <= 4 or any(not 1 <= len(n) <= 4 or n.startswith("0") for n in values)
            or re.search(r"\d[.,:/\-]\d|[+\-−]\s*\d|\d\s*%|[$£€₹]|\d[A-Za-z]", text)):
        return ()
    return tuple(map(int, values))


def operation(a, b, op):
    if op not in OPS or op == "//" and (not b or a % b):
        raise ValueError("Expected an exact operation")
    result = OPS[op](a,b)
    if not 0 <= result <= LIMIT:
        raise ValueError("Quantity outside supported range")
    return result


def execute(facts, program):
    if (not 2 <= len(facts) <= 4 or not 3 <= len(program) <= 7
            or any(type(v) is not int or not 1 <= v < 10000 for v in facts)):
        raise ValueError("Invalid input or program length")
    used, stack = set(), []
    for symbol in program:
        if type(symbol) is int and 0 <= symbol < len(facts) and symbol not in used:
            used.add(symbol)
            stack.append(facts[symbol])
        elif isinstance(symbol, str) and symbol in OPS and len(stack) >= 2:
            right, left = stack.pop(), stack.pop()
            stack.append(operation(left, right, symbol))
        else:
            raise ValueError("Invalid program")
    if len(stack) != 1:
        raise ValueError("Incomplete expression")
    return stack[0]


def plausible(values):
    """Protect earlier answers reachable by any legal subexpression, including a copy."""
    if not 2 <= len(values) <= 4:
        raise ValueError("Expected two to four quantities")

    @lru_cache(maxsize=16)
    def possible(indices):
        if len(indices) == 1:
            return {values[indices[0]]}
        results = set()
        for size in range(1, len(indices)):
            for left in combinations(indices, size):
                right = tuple(i for i in indices if i not in left)
                for a in possible(left):
                    for b in possible(right):
                        for op in OPS:
                            try:
                                results.add(operation(a, b, op))
                            except ValueError:
                                pass
        return results

    return {v for size in range(1,len(values)+1)
            for part in combinations(range(len(values)),size) for v in possible(part)}
