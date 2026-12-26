"""Check simple user-provided examples against a closed set of trusted primitives.

No imports, expressions or function bodies from a prompt or from model output
are run. Only very small literal arguments enter predeclared local operations.
"""
import ast
import math
import re

from model.nano18 import programs


def literal(node):
    if isinstance(node,ast.Constant):
        x = node.value
        if (type(x) is bool or type(x) is int and abs(x)<=256 or
                type(x) is float and math.isfinite(x) and abs(x)<=256 or
                type(x) is str and len(x)<=64 and "%" not in x):
            return x
    if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.USub):
        v = literal(node.operand)
        if type(v) in (int,float):
            return -v
    if isinstance(node,(ast.Tuple,ast.List)) and len(node.elts)<=16:
        if all(isinstance(n,(ast.Constant,ast.UnaryOp)) for n in node.elts):
            values = [literal(n) for n in node.elts]
            if all(type(n) is int for n in values):
                return tuple(values) if isinstance(node,ast.Tuple) else values
    raise ValueError("Unsupported literal")


def probes(text,name):
    lines = text.splitlines()
    result = []
    for i,line in enumerate(lines):
        line = line.strip()
        if line.startswith(">>> ") and i+1<len(lines):
            line = line[4:]+" == "+lines[i+1].strip()
        elif re.search(r"\bassert\s+",line):
            line = re.split(r"\bassert\s+",line,maxsplit=1)[1]
        else:
            continue
        if len(line)>384 or len(result)>=6:
            raise ValueError("Example limit")
        tree = ast.parse(line,mode="eval").body
        if not (isinstance(tree,ast.Compare) and len(tree.ops)==1 and isinstance(tree.ops[0],ast.Eq)
                and isinstance(tree.left,ast.Call) and isinstance(tree.left.func,ast.Name)
                and tree.left.func.id==name and not tree.left.keywords and 1<=len(tree.left.args)<=3):
            raise ValueError("Expected a direct equality check")
        result.append((tuple(literal(arg) for arg in tree.left.args),literal(tree.comparators[0])))
    return result


def consistent(label,tests):
    operation = getattr(programs.Forms,label)
    try:
        for args,expected in tests:
            # The remainder operator on strings is formatting, whose width
            # can exceed the literal size by orders of magnitude.
            if any(isinstance(x,str) and "%" in x for x in args):
                return False
            actual = operation(*args)
            if type(expected) is not type(actual) or actual!=expected:
                return False
    except (ArithmeticError,TypeError,AttributeError,ValueError,IndexError,KeyError):
        return False
    return True


def select(weights,text,previous):
    """Return (contradiction, replacement). Ambiguous probes alone cannot select code."""
    if len(text)>4096 or not ("assert " in text or ">>> " in text):
        return False,None
    signature = programs.request(text)
    if not signature or not signature[0]:
        return False,None
    name,params,_ = signature
    try:
        tests = probes(text,name)
    except (ValueError,SyntaxError,OverflowError,RecursionError):
        return False,None
    if not tests or len({len(args) for args,_ in tests})!=1:
        return False,None
    arity = len(tests[0][0])
    if params and arity!=len(params):
        return False,None
    scores = programs.scores(weights["coefficients"],
                              programs.vector(programs.features(text,signature),weights["idf"]))
    # Require wording evidence too. One small example rarely specifies a function.
    choices = []
    contradicted = False
    for label,form in programs.forms().items():
        if len(form.args.args)!=arity:
            continue
        source = programs.render(label,name,params)
        if source is None:
            continue
        if not consistent(label,tests):
            if previous and source==previous:
                contradicted = True
        elif previous and source==previous:
            return False,None
        elif scores.get(label,0.)>=.12:
            choices.append((scores[label],source))
    choices.sort(reverse=True)
    if not choices or len(choices)>1 and choices[0][0]-choices[1][0]<.10:
        return contradicted,None
    return contradicted,choices[0][1] if not previous or contradicted else None
