"""Small exact arithmetic grammar shared by chat and local formula checks."""

import ast
from decimal import Decimal, localcontext
from fractions import Fraction
import math
import operator
import re

_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCTIONS = {"abs": abs, "ceil": math.ceil, "floor": math.floor, "min": min, "max": max}
USAGE = ("Use up to 256 characters of decimal arithmetic with + - * / // % and parentheses. "
         "Functions: abs, ceil, floor, min, max.")


def _value(node, source):
    # Inspect syntax only. Never compile or execute model or user expressions.
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        literal = ast.get_source_segment(source, node)
        if not re.fullmatch(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", literal):
            raise ValueError(USAGE)
        result = Fraction(literal)
    elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        result = _UNARY[type(node.op)](_value(node.operand, source))
    elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        result = _BINARY[type(node.op)](_value(node.left, source), _value(node.right, source))
    elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
          and node.func.id in _FUNCTIONS and not node.keywords):
        if not (len(node.args) >= 2 if node.func.id in ("min", "max") else len(node.args) == 1):
            raise ValueError(USAGE)
        result = _FUNCTIONS[node.func.id](*(_value(arg, source) for arg in node.args))
    else:
        raise ValueError(USAGE)
    # Floor division, ceil and floor produce ints. Keep subsequent division
    # rational even when both operands are integral.
    result = Fraction(result)
    if max(result.numerator.bit_length(), result.denominator.bit_length()) > 256:
        raise ValueError("Calculation exceeds 256 bits. Use smaller numbers.")
    return result


def calculate(expression):
    if len(expression) > 256 or not re.fullmatch(r"[0-9a-z.+*/%(), \t-]+", expression):
        raise ValueError(USAGE)
    source = expression.strip()
    try:
        tree = ast.parse(source, mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 96:
            raise ValueError("Too many operations. Split the calculation.")
        result = _value(tree.body, source)
    except (SyntaxError, RecursionError):
        raise ValueError(USAGE) from None
    except ZeroDivisionError:
        raise ValueError("Cannot divide by zero.") from None
    denominator = result.denominator
    for factor in (2, 5):
        while denominator % factor == 0:
            denominator //= factor
    if denominator != 1:
        return str(result)
    # At most 256 binary digits in either component, including powers of two
    # that may require up to 255 decimal places for an exact representation.
    with localcontext() as context:
        context.prec = 340
        return format(Decimal(result.numerator) / Decimal(result.denominator), "f")
