"""Paired multi-step lessons. Validate the rendered text before it reaches the trainer."""
import ast
from operator import add, floordiv, mod, mul, sub
from random import Random
import re

from model.nano12.spans import WORD

_SLOTS = ("_a", "_b", "_c", "_d")
_APPLY = {"+":add, "-":sub, "*":mul, "//":floordiv, "%":mod}
_AST = {ast.Add:add, ast.Sub:sub, ast.Mult:mul, ast.FloorDiv:floordiv, ast.Mod:mod}
_VARS = "n x y a b k p score count total size units base start offset value width t num left".split()
_NAMES = "Noor Li Mia Nia Jules Kai Owen Imani Sue Alice Mira Chris Sasha Ben Uma Ravi Petra Jo Luis Zoe Ada Theo".split()
_ITEMS = "pins coins tickets tokens stickers cards marbles beads buttons stamps pencils shells badges books tiles".split()
_SUFFIXES = (
    "Just the number.", "Answer in digits.", "No explanation.", "Give the integer only.",
    "Return just the result.", "Reply with only the number.", "Only output the answer.",
    "Answer only.", "Give a single number.", "Write only the answer.", "",
)


def _result(values, ops):
    x = values[0]
    for op,y in zip(ops,values[1:],strict=True):
        if op.startswith("r"):
            x,y,op = y,x,op[1:]
        if op in ("*", "//", "%") and not 2<=y<=20:
            return None
        if op in ("//","%") and x<y:
            return None
        x = _APPLY[op](x,y)
        if not 0<=x<=999:
            return None
    return x


def _values(ops, rng):
    """Draw operands in execution order, keeping division and remainder meaningful."""
    x = rng.randint(2, rng.choice((20,49,99,240)))
    values = [x]
    for op in ops:
        if op=="+":
            lo,hi = 2,min(999-x, rng.choice((20,99,400)))
        elif op=="-":
            lo,hi = 2,x-1
        elif op=="*":
            lo,hi = 2,min(20,999//max(1,x))
        elif op in ("//","%"):
            lo,hi = 2,min(x,20)
        else:
            lo,hi = x+2,min(999,x+200)
        if hi<lo:
            return None
        y = rng.randint(lo,hi)
        x = _result([x,y],[op])
        if x is None or (not x and len(values)<len(ops)):
            return None
        values.append(y)
    return values


def _change(values,ops,rng):
    # Move the intervention across all operand positions. Division may hide a
    # change, and a new intermediate may overflow or leave the decoder domain.
    expected = _result(values,ops)
    for _ in range(12):
        i = rng.randrange(len(values))
        low = max(2,values[i]-13)
        high = min(999,values[i]+13)
        changed = values.copy()
        changed[i] = rng.randint(low,high)
        if _result(changed,ops) not in (None,expected):
            return changed
    return None


def _story(rng, n):
    person = rng.choice(_NAMES)
    item = rng.choice(_ITEMS)
    bag = rng.choice(("bags","boxes","packs","baskets"))
    ops = []
    if rng.random()<.36:
        start = rng.choice((
            f"{person} has _a {bag} with _b {item} in each",
            f"{person} receives _a {bag} of _b {item} each",
            f"{person} bought _a {bag}, each holding _b {item}",
            f"There are _b {item} in each of {person}'s _a {bag}",
            f"Each of the _a {bag} that {person} owns contains _b {item}",
            f"{person} starts with _a {bag} containing _b {item} apiece",
        ))
        ops.append("*")
    else:
        start = rng.choice((
            f"{person} had _a {item}", f"{person} starts with _a {item}",
            f"At first, {person} has _a {item}", f"{person} counted _a {item} at home",
            f"In the morning, {person} has _a {item}", f"{person} owns _a {item}",
            f"Initially there are _a {item} in {person}'s collection",
            f"The starting balance for {person} is _a {item}",
        ))
    gain = ("gets {}", "finds {}", "buys another {}", "receives {} as a gift",
            "collects {}", "adds {} to the collection", "wins {}", "picks up {}")
    loss = ("gives {} away", "loses {}", "sells {}", "gives away {}", "donates {}",
            "hands {} to a friend", "uses {}", "trades {} for food")
    ending = rng.choice(("+","-","+","-","*","//","//","%","%","r-"))
    body = start
    transfers = n if ending in ("+","-") else n-1
    while len(ops)<transfers:
        op = rng.choice(("+","-")) if len(ops)<n-1 else ending
        verb = rng.choice(gain if op=="+" else loss)
        slot = _SLOTS[len(ops)+1]
        lead = rng.choice((". Then ", ". Later, ", ". Next, ", ". After that, ", ". "))
        body += lead+person+" "+verb.format(slot+" "+item)
        ops.append(op)
    last = _SLOTS[n]
    if ending in ("+","-"):
        ask = rng.choice((
            f"How many {item} does {person} have now?",
            f"How many {item} are left in the collection?",
            f"What is the final number of {item}?",
            f"How many {item} remain?", f"How many {item} does {person} end up with?",
        ))
    else:
        ops.append(ending)
        if ending=="*":
            ask = rng.choice((
                f"Each remaining {item[:-1]} is worth {last} points. What is the total point value?",
                f"How many points are the remaining {item} worth at {last} points each?",
                f"At {last} cents apiece, how many cents are the remaining {item} worth?",
            ))
        elif ending=="//":
            ask = rng.choice((
                f"How many full groups of {last} {item} can {person} make?",
                f"How many complete sets of {last} {item} can be formed?",
                f"What is the maximum number of people who can each receive {last} {item}?",
                f"How many bundles of {last} {item} can be filled completely?",
            ))
        elif ending=="%":
            ask = rng.choice((
                f"After making as many sets of {last} as possible, how many {item} are left over?",
                f"Split the {item} equally among {last} people. How many are left undistributed?",
                f"How many loose {item} remain after packing as many groups of {last} as possible?",
            ))
        else:
            ask = rng.choice((
                f"How many more {item} does {person} need to reach {last}?",
                f"How many {item} short of the target of {last} is {person}?",
            ))
    # Keep another possible question about exactly the same stock.
    other = None
    if ending=="//":
        other = body+f". After making all possible groups of {last}, how many {item} remain loose?"
    if ending=="%":
        other = body+f". How many complete groups of {last} {item} are possible?"
    return body+". "+ask,ops,other


def _solve_story(text):
    """Read inventory, transfers and final question from words, without op labels."""
    first,*events = text.split(". ")
    counts = [int(v) for v in re.findall(r"\d+",first)]
    if len(counts)==2 and re.search(r"\b(each|Each|apiece)\b",first):
        total = counts[0]*counts[1]
    else:
        total, = counts
    while events:
        part = events[0]
        change = re.search(r"\b(gets|finds|buys|receives|collects|adds|wins|picks|gives|loses|sells|donates|hands|uses|trades)\b",part)
        if not change:
            break
        number, = re.findall(r"\d+",part)
        if change[0] in ("gives","loses","sells","donates","hands","uses","trades"):
            total -= int(number)
        else:
            total += int(number)
        events.pop(0)
    question = ". ".join(events)
    tail = re.findall(r"\d+",question)
    if not tail:
        return total
    factor, = map(int,tail)
    if "points" in question or "cents" in question:
        return total*factor
    if "target" in question or "reach" in question:
        return factor-total
    if any(word in question for word in ("left over","undistributed","loose")):
        return divmod(total,factor)[1]
    if any(word in question for word in ("full","complete","maximum number")):
        return divmod(total,factor)[0]
    raise ValueError("Unrecognized inventory question")


def _formula(rng, slots, ops):
    # Remove parentheses only when the language's precedence will preserve the
    # expression tree. Commutative operators can also take the accumulated
    # expression on the right, which varies the order of the input positions.
    expr = slots[0]
    prec = 3
    for i,(op,slot) in enumerate(zip(ops,slots[1:],strict=True)):
        reverse = op.startswith("r") or (i>0 and op in ("+","*") and rng.random()<.4)
        symbol = op.removeprefix("r")
        priority = 1 if symbol in ("+","-") else 2
        if i and (prec<priority or (reverse and prec==priority) or rng.random()<.32):
            expr = "("+expr+")"
        sep = " " if rng.random()<.8 else ""
        expr = (sep+symbol+sep).join((slot,expr) if reverse else (expr,slot))
        prec = priority
    return expr


def _program(rng,slots,ops):
    names = rng.sample(_VARS,len(slots))
    js = not any("/" in op for op in ops) and rng.random()<.3
    assign = "let " if js else ""
    emit = "console.log" if js else "print"
    lines = []
    style = rng.randrange(5)
    if style==0:
        expr = _formula(rng,slots,ops)
    elif style in (1,2):
        k = 1 if style==1 else len(slots)
        lines.extend(f"{assign}{v} = {s}" for v,s in zip(names[:k],slots[:k],strict=True))
        expr = _formula(rng,names[:k]+slots[k:],ops)
    else:
        expr = names[0]
        lines.append(f"{assign}{expr} = {slots[0]}")
        for i,op in enumerate(ops):
            right = slots[i+1]
            if op.startswith("r"):
                update = f"{right} {op[1:]} {expr}"
            else:
                update = f"{expr} {op} {right}"
            if style==4 and i+1==len(ops):
                expr = update
            elif not op.startswith("r") and rng.random()<.6:
                lines.append(f"{expr} {op}= {right}")
            else:
                lines.append(f"{expr} = {update}")
    lines.append(f"{emit}({expr})")
    return ("JavaScript" if js else "Python"), (";\n" if js else "\n").join(lines)


def _solve_program(text):
    """Inspect only the arithmetic subset emitted here. Never run the snippet."""
    env = {}
    def read(node):
        if isinstance(node,ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node,ast.Name):
            return env[node.id]
        if isinstance(node,ast.BinOp):
            return _AST[type(node.op)](read(node.left),read(node.right))
        raise ValueError("Unexpected syntax in numeric lesson")

    source = text.replace("let ","").replace("console.log(","print(")
    *lines,final = ast.parse(source).body
    for statement in lines:
        if isinstance(statement,ast.Assign):
            var, = statement.targets
            env[var.id] = read(statement.value)
        elif isinstance(statement,ast.AugAssign):
            key = statement.target.id
            env[key] = _AST[type(statement.op)](env[key],read(statement.value))
        else:
            raise ValueError("Unexpected statement")
    if isinstance(final,ast.Expr) and isinstance(final.value,ast.Call):
        call = final.value
        if isinstance(call.func,ast.Name) and call.func.id=="print" and not call.keywords:
            arg, = call.args
            return read(arg)
    raise ValueError("Missing program output")


def _template(kind,rng,n):
    if kind=="stories":
        prompt,ops,other = _story(rng,n)
        return prompt,"{} "+rng.choice(_SUFFIXES),ops,other
    positive = ("+","-","*","//","%")
    ops = [rng.choice(positive)]
    for _ in range(n-1):
        ops.append(rng.choice(positive*2+("r-","r//","r%")))
    slots = list(_SLOTS[:n+1])
    if kind=="code":
        # Capture the rendering choices so both programs use exactly the same
        # variables, assignment forms, spacing and language.
        state = rng.getstate() if ops[0] in ("+","-") else None
        lang,body = _program(rng,slots,ops)
        other = None
        if state and rng.random()<.55:
            twin = Random(0)
            twin.setstate(state)
            changed = ["-" if ops[0]=="+" else "+",*ops[1:]]
            other = _program(twin,slots,changed)[1]
        lead = rng.choice(("What does this {} code print?", "Predict the output of this {} snippet.",
                           "What is the output in {}?", "Give the result logged by this {} program.",
                           "What does this {} program display?", "Trace the following {} code."))
        return body,(lead.format(lang)+" "+rng.choice(_SUFFIXES)).strip()+"\n{}",ops,other
    body = _formula(rng,slots,ops)
    if "//" in body or "%" in body:
        frame = rng.choice(("In Python, what is {}?", "Evaluate the Python expression {}.",
                            "Find the value of {} in Python.", "Using Python rules, calculate {}."))
    else:
        frame = rng.choice(("What is {}?", "Calculate {}.", "Solve {}.", "Work out {}.",
                            "Evaluate {}.", "Find the value of {}.", "What does {} equal?", "{} = ?"))
    return body,frame+" "+rng.choice(_SUFFIXES),ops,None


def groups(kind,seed):
    """Vary one quantity, operator or question. Require the answer to change."""
    if kind not in ("stories","expressions","code"):
        raise ValueError("Unknown numeric lesson category")
    rng = Random(seed)
    while True:
        n = 2 if rng.random()<.7 else 3
        body,frame,ops,other = _template(kind,rng,n)
        values = _values(ops,rng)
        if values is None:
            continue
        alternate = None
        changed = ops.copy()
        if kind=="code" and other:
            changed[0] = "-" if ops[0]=="+" else "+"
            alternate = other
        elif other and rng.random()<.7:
            changed[-1] = "//" if ops[-1]=="%" else "%"
            alternate = other
        elif kind=="expressions" and ops[0]!="*" and rng.random()<.35:
            # The innermost operator always connects _a and _b. Same-precedence
            # substitutions preserve the original parentheses and operand order.
            changed[0] = {"+":"-","-":"+","%":"//","//":"%"}[ops[0]]
            first = body.index("_a")+2
            pivot = body.index(ops[0],first)
            alternate = body[:pivot]+changed[0]+body[pivot+len(ops[0]):]
        if alternate and _result(values,changed) not in (None,_result(values,ops)):
            variant = alternate,values,changed
        else:
            change = _change(values,ops,rng)
            if change is None:
                continue
            variant = body,change,ops
        pair = []
        for template,row,plan in ((body,values,ops),variant):
            words = WORD.findall(frame.format(template))
            positions = [words.index(k) for k in _SLOTS[:n+1]]
            rendered = template
            for slot,value in zip(_SLOTS[:n+1],row,strict=True):
                rendered = rendered.replace(slot,str(value))
            q = frame.format(rendered).strip()
            if kind=="stories":
                a = _solve_story(rendered)
            else:
                a = _solve_program(rendered if kind=="code" else f"print({rendered})")
            if _result(row,plan)!=a:
                raise ValueError("Prompt and execution plan disagree")
            pair.append((q,str(a),positions,plan.copy()))
        yield tuple(pair)
