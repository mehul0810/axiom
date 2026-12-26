"""Original supervised tasks with executable or constructive answer keys."""
import json
import operator
import random

from model.nano.data import NAMES, ITEMS, WORDS, compact

SUFFIX = ("Return only the answer.", "No explanation.", "Give the final result only.",
          "Reply with the answer alone.", "Output just the result.", "Answer only.", "")
OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}


def arithmetic(r):
    n, b, c = r.randint(2, r.choice([10, 30, 99, 500])), r.randint(2, 30), r.randint(2, 12)
    name, other = r.sample(NAMES, 2)
    item = r.choice(ITEMS)
    k = r.randrange(13)
    if k < 4:
        op = r.choice(list(OPS))
        if op == "/":
            n *= b
        value = int(OPS[op](n, b))
        expr = f"{n} {op} {b}"
        if k == 3:
            expr = f"({expr}) + {c}"
            value += c
        q = r.choice([f"What is {expr}?", f"Calculate {expr}.", f"Evaluate: {expr}",
                      f"{expr} = ?", f"Find the value of {expr}.", f"Solve {expr}."])
    elif k == 4:
        expr, value = f"{n} + {b} - {c}", n+b-c
        q = f"{name} had {n} {item}. {other} gave {name} {b} more. After giving away {c}, how many does {name} have?"
        if n+b<c:
            return arithmetic(r)
    elif k == 5:
        expr, value = f"{n} * {c} - {b}", n*c-b
        q = f"A shop received {n} packs of {c} {item} each and sold {b} individual {item}. How many individual {item} remain?"
        if n*c<b:
            return arithmetic(r)
    elif k == 6:
        expr, value = f"{n*c} / {c}", n
        q = f"Divide {n*c} {item} equally among {c} students. How many does each get?"
    elif k == 7:
        pct = r.choice([5,10,15,20,25,30,40,50,60,75,80,90])
        n *= 20
        expr, value = f"{n} * {pct} / 100", n*pct//100
        q = f"What is {pct}% of {n}?"
    elif k == 8:
        expr, value = f"({n*c+b} - {b}) / {c}", n
        q = f"If {c}x + {b} = {n*c+b}, find x."
    elif k == 9:
        expr, value = f"{n} * 60 + {b}", n*60+b
        q = f"Convert {n} hours and {b} minutes to minutes."
    elif k == 10:
        nums = r.sample(range(1, 100), r.randint(3, 7))
        which = r.choice(["largest", "smallest", "median"])
        if which == "median" and len(nums)%2 == 0:
            nums.pop()
        ordered = sorted(nums)
        value = {"largest":max(nums), "smallest":min(nums), "median":ordered[len(nums)//2]}[which]
        return f"Which number is the {which} in {nums}? {r.choice(SUFFIX)}".strip(), str(value)
    elif k == 11:
        expr, value = f"{n*c} / {c} * {c-1}", n*(c-1)
        q = f"Find {c-1}/{c} of {n*c}."
    else:
        expr, value = f"{b} + {n} * {c}", b+n*c
        q = f"An account starts with {b} points. It gains {c} points each day for {n} days. What is the final balance?"
    # A separate parser checks all computed labels using exact rational arithmetic.
    if rational(expr) != value:
        raise ValueError("Incorrect arithmetic")
    if r.random()<.24:
        return q+" Give one equation ending in the answer.", f"{expr} = {value}"
    return (q+" "+r.choice(SUFFIX)).strip(), str(value)


def rational(expr):
    import ast
    from fractions import Fraction
    def solve(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return Fraction(node.value)
        op = {ast.Add:operator.add, ast.Sub:operator.sub, ast.Mult:operator.mul,
              ast.Div:operator.truediv}[type(node.op)]
        return op(solve(node.left), solve(node.right))
    return solve(ast.parse(expr, mode="eval").body)


def reasoning(r):
    names = r.sample(NAMES, r.randint(3, 6))
    labels = r.sample(WORDS, len(names))
    k = r.randrange(6)
    if k == 0:
        high, low, adj = r.choice([("tallest","shortest","taller"), ("oldest","youngest","older"),
                                  ("fastest","slowest","faster"), ("heaviest","lightest","heavier")])
        facts = [f"{a} is {adj} than {b}." for a,b in zip(names,names[1:])]
        ask, answer = r.choice([(high,names[0]),(low,names[-1])])
        question = f"Who is the {ask}?"
    elif k == 1:
        facts = [f"{a} arrived before {b}." for a,b in zip(names,names[1:])]
        a,b = r.sample(names, 2)
        question = f"Did {a} arrive before {b}? Respond yes or no."
        answer = "yes" if names.index(a)<names.index(b) else "no"
    elif k == 2:
        assignments = dict(zip(names,labels))
        facts = [f"{a} chose the card marked {b}." for a,b in assignments.items()]
        who = r.choice(names)
        question,answer = r.choice([(f"Who picked {assignments[who]}?",who),
                                    (f"Which word is on the card {who} picked?",assignments[who])])
    elif k == 3:
        a,b,c = names[:3]
        u,v,w = labels[:3]
        facts = [f"{a}, {b} and {c} each have a different badge from {u}, {v} and {w}.",
                 f"{b} has {v}.", f"{c} does not have {u}."]
        question,answer = r.choice([(f"Which badge does {a} have?",u),(f"Who has {w}?",c)])
        return " ".join(facts+[question, r.choice(SUFFIX)]).strip(), answer
    elif k == 4:
        a,b = r.sample(names,2)
        owner = dict(zip(names,labels))
        facts = [f"{p} holds {v}." for p,v in owner.items()]
        question = f"{a} and {b} trade items. What does {a} hold now?"
        answer = owner[b]
    else:
        nums = r.sample(range(10,99),len(names))
        facts = [f"{a} scored {b} points." for a,b in zip(names,nums)]
        ask,answer = r.choice([("most",names[nums.index(max(nums))]),("fewest",names[nums.index(min(nums))])])
        question = f"Who scored the {ask} points?"
    r.shuffle(facts)
    return " ".join(facts+[question, r.choice(SUFFIX)]).strip(), answer


def instructions(r):
    words = r.sample(WORDS,r.randint(3,8))
    sep = r.choice([",",", ", " ", "-", " | ", "/", "; "])
    option = r.randrange(9)
    if option<4:
        order,values = r.choice([("in reverse order",words[::-1]),("alphabetically",sorted(words)),
                                 ("as given",words),("in descending alphabetical order",sorted(words,reverse=True))])
        mode,fn = r.choice([("uppercase",str.upper),("lowercase",str.lower),("title case",str.title)])
        q = f"List the words {order} in {mode}. Separate them with {json.dumps(sep)}."
        answer = sep.join(map(fn,values))
    elif option==4:
        marker = r.choice(["- ", "* "])
        q = f"Make a list using {json.dumps(marker)} at the start of each line. Keep the order."
        answer = "\n".join(marker+w for w in words)
    elif option==5:
        n = r.randint(1,len(words))
        q = f"Copy the first {n} entries separated by {json.dumps(sep)}."
        answer = sep.join(words[:n])
    elif option==6:
        omit = r.choice(words)
        q = f"Remove {omit}. Keep the other words in order separated by {json.dumps(sep)}."
        answer = sep.join(w for w in words if w!=omit)
    elif option==7:
        q = "Wrap each word in double quotes. Separate entries with a comma and a space."
        answer = ", ".join(map(json.dumps,words))
    else:
        q = "Return the first letter of each word in order as one lowercase string."
        answer = "".join(w[0] for w in words)
    return f"{q} Output only the result.\n{', '.join(words)}", answer


def structured(r):
    vals = dict(name=r.choice(NAMES), code=f"{r.randrange(100):03}", count=r.randrange(100),
                enabled=r.choice([True, False]), note=None, tags=r.sample(WORDS,2),
                item=r.choice(ITEMS), label=r.choice(WORDS), level=r.randint(1,9))
    args = {k:vals[k] for k in r.sample(list(vals), r.randint(2,6))}
    desc = ", ".join(f"{k}={compact(v)}" for k,v in args.items())
    mode = r.randrange(5)
    if mode<2:
        q = r.choice([f"Convert {desc} to a JSON object.",f"Encode the following fields as JSON: {desc}."])
        result = args
    elif mode==2:
        keys = r.sample(list(args),r.randint(1,len(args)))
        q = f"From {compact(args)} return a JSON object containing only these keys in order: {', '.join(keys)}."
        result = {k:args[k] for k in keys}
    else:
        tool, keys = r.choice([("reserve",["name","item","count"]),("set_flag",["code","enabled"]),
                               ("add_tags",["item","tags"]),("create_user",["name","level"]),
                               ("lookup",["code"]),("record_stock",["label","count"])])
        if r.choice([False,True]):
            keys.append("note")
        args = {k:vals[k] for k in keys}
        desc = ", ".join(f"{k}={compact(v)}" for k,v in args.items())
        if mode==3:
            q = f"Encode a call to {tool} with {desc}. Use JSON with name and arguments."
            result = dict(name=tool,arguments=args)
        else:
            q = f"Function: {tool}({', '.join(keys)}). Use {desc.replace('true','True').replace('false','False').replace('null','None')}. Return only the Python call using keywords."
            import ast
            result = f"{tool}({desc.replace('true','True').replace('false','False').replace('null','None')})"
            call = ast.parse(result,mode="eval").body
            if call.func.id!=tool or {a.arg:ast.literal_eval(a.value) for a in call.keywords}!=args:
                raise ValueError("Invalid keyword call")
            return q,result
    answer = compact(result)
    if json.loads(answer)!=result:
        raise ValueError("Invalid structured response")
    return q+" Return JSON only.", answer


def records(kind, seed):
    r = random.Random(seed)
    factory = {"math":arithmetic, "logic":reasoning, "format":instructions, "schema":structured}[kind]
    while True:
        yield factory(r)
