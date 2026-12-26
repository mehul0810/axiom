"""Bounded tree decoder. All reductions use induced actions and learned digit cells."""
import re

from model.nano14.digits import predict

# No source execution. Recognize a closed vocabulary of tokens, numeric
# bindings and one final output. Anything outside it falls back to Nano.
_TOKEN = re.compile(r"//|[()+*/%÷×−-]|[a-zA-Z_]\w*|[0-9]+")
_FORMULA = re.compile(r"(?<![\w.,$])[(\s]*[0-9][0-9\s()+*/%÷×−-]*")
_BIND = re.compile(r"(?:(?:var|const|let)\s+)?([a-zA-Z_]\w*)\s*(//|[+*%-])?=\s*(.+)")
_SHOW = re.compile(r"(?:print|console\.log)\s*\((.+)\)")
_LIMIT = 64


class Invalid(ValueError):
    pass


def reduce_cell(table, op, x, y):
    if op=="*" and int(y)>20:
        x,y = y,x
    result = predict(table,[int(x),int(y)],[op])
    if result is None:
        raise Invalid
    return result


def tree(tokens, rules, table, slots):
    """Choose a root by pairwise learned preferences. Recurse on both branches."""
    if not 1<=len(tokens)<=_LIMIT:
        raise Invalid
    if len(tokens)==1:
        key = tokens[0]
        if key in slots:
            return slots[key]
        if key.isdecimal() and len(key)<=3:
            return str(int(key))
        raise Invalid
    root = None
    depth = 0
    for i,t in enumerate(tokens):
        if t=="(":
            depth+=1
        elif t==")":
            depth-=1
            if depth<0:
                raise Invalid
        elif depth==0 and t in rules["actions"]:
            if root is None or rules["right"][tokens[root]][t]:
                root = i
    if depth:
        raise Invalid
    if root is None:
        if tokens[0]!="(" or tokens[-1]!=")":
            raise Invalid
        return tree(tokens[1:-1],rules,table,slots)
    left = tree(tokens[:root],rules,table,slots)
    right = tree(tokens[root+1:],rules,table,slots)
    return reduce_cell(table,rules["actions"][tokens[root]],left,right)


def expression(text, rules, table, slots):
    pieces = _TOKEN.findall(text)
    if "".join(pieces)!="".join(text.split()):
        raise Invalid
    return tree(pieces,rules,table,slots)


def statements(text, rules, table):
    slots = {}
    result = None
    for statement in re.split(r"[;\n]",text):
        part = statement.strip()
        if not part:
            continue
        if result is not None:
            raise Invalid
        match = _BIND.fullmatch(part)
        if match:
            name,op,body = match.groups()
            value = expression(body,rules,table,slots)
            if op:
                if name not in slots:
                    raise Invalid
                value = reduce_cell(table,rules["actions"][op],slots[name],value)
            slots[name] = value
            if len(slots)>16:
                raise Invalid
        elif show:=_SHOW.fullmatch(part):
            result = expression(show[1],rules,table,slots)
        else:
            raise Invalid
    return result


def predict_program(text, rules, table):
    if len(text)>1536 or not 2<=len(re.findall(r"\d+",text))<=16:
        return None
    if re.search(r"[\d][.,]\d|\*\*|\b(?:explain|implement|function|write code|equation|why)\b",text,re.I):
        return None
    try:
        lines = text.strip().splitlines()
        if "print" in text or "console.log" in text:
            code = [s.strip() for s in lines if s.strip() and not s.strip().startswith("\x60\x60\x60")]
            if not code:
                return None
            if not re.search(r"[=()]|\d",code[0]) and len(code)>1:
                code.pop(0)
            return statements("\n".join(code),rules,table)
        # Only admit a single arithmetic span containing all the quantities.
        match = _FORMULA.search(text)
        if match is None:
            return None
        left,right = text[:match.start()],text[match.end():]
        if re.search(r"[\d=+*/%÷×−-]",left) or re.search(r"[\d+*/%÷×−-]",right):
            return None
        if re.search(r"[\w)]$",left) and not match[0][0].isspace():
            return None
        tokens = _TOKEN.findall(match[0])
        if not any(t in rules["actions"] for t in tokens) or "/" in tokens:
            return None
        return tree(tokens,rules,table,{})
    except Invalid:
        return None
