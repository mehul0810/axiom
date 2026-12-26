"""Inference-only checks on the fitted composition model."""
from __future__ import annotations

import ast
import re
from collections import defaultdict
from functools import lru_cache

from . import composer


def _shape(expr):
    """Group trusted operations by type-relevant syntax, ignoring local names."""
    if isinstance(expr, ast.Call):
        if isinstance(expr.func, ast.Name):
            return 'call', expr.func.id.lstrip('_')
        return 'method', expr.func.attr
    if isinstance(expr, ast.Compare):
        return 'compare', type(expr.left), type(expr.ops[0])
    return type(expr)


@lru_cache(maxsize=1)
def _transitions():
    result = defaultdict(set)
    for label, expr in composer._expressions().items():
        result[_shape(expr)].add(composer.rule(label)[:2])
    return dict(result)


def _consistent(answer, clauses):
    # Slicing and len work on both strings and lists. Carry both options
    # forward until the next expression or a noun disambiguates the type.
    body = ast.parse(answer).body[0].body
    steps = [node.value for node in body if isinstance(node, (ast.Assign, ast.Return))]
    if len(steps) != len(clauses):
        return False
    domains = {'int', 'list', 'str'}
    for expr, clause in zip(steps, clauses):
        # "Double it" can mean repeat the entire sequence. Require an
        # element-wise instruction before emitting a map in that case.
        if (isinstance(expr, ast.ListComp) and re.search(r'\b(double|multiply|scale|square|absolute)\b', clause)
                and not re.search(r'\b(each|every|items|entries|values|numbers|elements)\b', clause)):
            return False
        if re.search(r'\b(list|items|entries|elements)\b', clause):
            domains &= {'list'}
        if re.search(r'\b(string|text|characters)\b', clause):
            domains &= {'str'}
        if re.search(r'\binteger\b', clause):
            domains &= {'int'}
        domains = {out for source, out in _transitions().get(_shape(expr), ()) if source in domains}
    return bool(domains)


def predict(weights, text):
    """Reject constraints that the word features can discard or misinterpret."""
    answer = composer.predict(weights, text)
    if answer is None:
        return None
    header = composer._HEADER.search(text)
    # Example literals may legitimately be negative. Check the instruction only.
    instruction = text[header.end():].strip(' \n`:.-').replace('"""', '').replace("'''", '')
    description = instruction.strip().splitlines()[0].lower()
    if re.search(r'[-+]|\b(not|never|without|unless|except|or|instead|otherwise)\b', description):
        return None
    if re.search(r'\bnegative\s+(?:\d+|two|three)\b', description):
        return None
    clauses = composer._SPLIT.split(description)
    if len(clauses) == 1:
        clauses = re.split(r'\s+and\s+', description)
    return answer if _consistent(answer, clauses) else None
