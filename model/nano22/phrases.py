"""Fit complete clauses to typed Python operations on verified training rows.

The caller checks the integrated 2.1 route. This module additionally checks
the prompt-only header proposal. It never evaluates text or generated code.
"""
import ast
import builtins
from collections import defaultdict
from functools import lru_cache
from itertools import product
import re

from model.nano20 import programs
from model.nano21 import coding


def _parse(text, header):
    if (not isinstance(text,str) or len(text)>2048 or not text.isascii()
            or any(c in text for c in "#`$") or programs._EXAMPLE.search(text)
            or coding.propose(text)!=("header",header)):
        return
    match, names, hints, body, tests = coding._request(text)
    bindings = [match["name"], *names]
    if (tests or len(names)>2 or len(set(bindings))!=len(bindings)
            or any(n in vars(builtins) or n.startswith("_") for n in bindings)):
        return
    # Match complete parameter declarations, including case and argument order.
    if body.lower().startswith("given "):
        given, comma, body = body.partition(", ")
        declarations = given[6:].split(" and ")
        if not comma or len(declarations)!=len(names):
            return
        for i,(name,decl) in enumerate(zip(names,declarations,strict=True)):
            param, _, typ = decl.partition(" of type ")
            if param!=name or not typ or hints[i] and hints[i]!=typ:
                return
            hints[i] = typ
    elif body.lower().startswith("starting with "):
        start, comma, body = body.partition(", ")
        if not comma or start[14:]!=names[0]:
            return
    if any(t not in (None,"int","str","list[int]") for t in hints):
        return
    body = re.sub(r"\. return the result$", "", body, flags=re.I)
    if len(names)==2:
        body = re.sub(rf"\b{re.escape(names[1])}\b", "$", body)
    parts = re.split(r", then |\. next, | and then ",body.lower())
    if not 1<=len(parts)<=4 or not all(parts):
        return
    return match[0], names, ["list" if t=="list[int]" else t for t in hints], parts


@lru_cache(maxsize=1)
def _expressions():
    # Some expressions have more than one type, e.g. reversing text or a list.
    expressions = defaultdict(list)
    for label, rule in programs.rules().items():
        expressions[ast.unparse(rule[-1])].append(label)
    return dict(expressions)


def _operations(source, names):
    statements = ast.parse(source).body[0].body
    for index, statement in enumerate(statements):
        value = statement.value
        aliases = dict(zip([names[0] if not index else "result", *names[1:]], ("x","k")))
        for node in ast.walk(value):
            if isinstance(node,ast.Name):
                node.id = aliases.get(node.id,node.id)
        yield _expressions().get(ast.unparse(value),())


def _chains(options, names, hints):
    if not all(1<=len(o)<=4 for o in options):
        return
    for chain in product(*options):
        shape = programs.types(chain)
        if (shape and bool(shape[1])==(len(names)==2)
                and all(not t or t==s for t,s in zip(hints,shape,strict=True))):
            yield chain


def fit(rows):
    """Align each clause to one statement. Reject unverified or ambiguous rows."""
    counts = defaultdict(set)
    for _,text,source in rows:
        header = source.partition("\n")[0]
        parsed = _parse(text,header)
        if not parsed or not coding.valid(source,header):
            raise ValueError("Invalid phrase training row")
        sig,names,hints,parts = parsed
        choices = list(_operations(source,names))
        if len(parts)!=len(choices):
            raise ValueError("Unaligned clauses")
        chains = [c for c in _chains(choices,names,hints)
                  if programs.render(c,sig,names)==source]
        if len(chains)!=1:
            raise ValueError("Missing or ambiguous reference operation")
        for part,label in zip(parts,chains[0],strict=True):
            counts[part].add(label)
    return {"lexicon": {p:sorted(labels) for p,labels in sorted(counts.items())}}


def predict(params, text, header):
    """Return a trusted rendering only when the entire request has one reading."""
    parsed = _parse(text,header)
    if not parsed:
        return
    sig,names,hints,parts = parsed
    options = [params["lexicon"].get(p,()) for p in parts]
    chains = list(_chains(options,names,hints))
    if len(chains)!=1:
        return
    source = programs.render(chains[0],sig,names)
    if coding.valid(source,header):
        return source
