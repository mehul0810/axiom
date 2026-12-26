"""Original prompt-grounding lessons. Generate and check counterfactual pairs offline."""
import ast
import hashlib
import json
import keyword
import operator
import random
import re


_WORDS = ("willow brass moss pencil ring oak garden mine brook marble reef plum hill net lime "
          "north bay fox indigo stone star park frost jet branch autumn ray field clover cloud "
          "seed delta east kite rain tape peach dock hazel oval steel grass trail bell ash "
          "fern opal spring amber bridge lake light bark dusk reed dawn coast path dog time "
          "cache row user record total sync page point shift filter tree unit step yellow meta "
          "find build format read parse save scan print list store update show check group "
          "clean count merge open take split next last draw sort scale rate allow limit").split()
_FIELDS = ("key name location title team project shelf flag code version address status "
           "tag item branch label serial route index zone region seat state file group path").split()
_LINES = ("Answer only.", "Return just the value.", "Copy it exactly, with no added text.",
          "No explanation or surrounding quotes.", "Keep the original spelling. Nothing else.")


def _identifier(r):
    a, b = r.sample(_WORDS, 2)
    return r.choice([a, a+"_"+b, a+b.title(), a+str(r.randrange(100)), a+"_"+b+str(r.randrange(10))])


def _value(r):
    a, b = r.sample(_WORDS, 2)
    return r.choice([_identifier(r), a.title()+" "+b.title(), a.upper()+"-"+str(r.randrange(1000)),
                     f"{a}/{b}.txt", f"{r.randrange(100):04}", a, b.title(), a+"-"+b])


def _distinct(r, make, n):
    result = []
    while len(result)<n:
        value = make(r)
        if value not in result and not keyword.iskeyword(value):
            result.append(value)
    return result


def _join(first, query, body):
    return query+"\n"+body if first else body+"\n"+query


def _copy_pair(r):
    n = r.choice([2, 3, 4, 5])
    keys = r.sample(_FIELDS, n)
    values = _distinct(r, _value, n)
    target, other = r.sample(range(n), 2)
    key = keys[target]
    pattern = r.choice(["{k}={v}", "{k}: {v}", "The {k} is [{v}].", "For {k}, use <{v}>."])
    sep = r.choice(["\n", " | "])
    query = r.choice([f"Which value belongs to {key}?", f"Extract the {key}.", f"What is the {key}?",
                      f"Read back the field named {key}.", f"Find the value assigned to {key}."])
    query += " "+r.choice(_LINES)
    if "[" in pattern or "<" in pattern:
        query += " Omit the delimiters."
    if r.random()<.4:
        keys = r.sample("Ivy Mia Arlo Zoe Liam Jude Kian Sam Kay Lee Omar Ada Hugo Ali Theo Jo Sol".split(), n)
        key = keys[target]
        noun = r.choice(["route","passcode","badge","code","reference","coupon","ticket"])
        pattern = r.choice(["{k} received the "+noun+" {v}.", "{k}'s "+noun+" is {v}.",
                            "The "+noun+" assigned to {k} is {v}."])
        sep = ". "
        pattern = pattern[:-1]
        query = r.choice([f"Which {noun} did {key} get?",f"What is {key}'s {noun}?",
                          f"Find the {noun} assigned to {key}."])+" "+r.choice(_LINES)
    before = r.getrandbits(1)
    matcher = re.compile(re.escape(pattern.format(k=key, v="VALUE")).replace("VALUE", "(.+)"))
    for _ in range(2):
        body = sep.join(pattern.format(k=k, v=v) for k,v in zip(keys, values))
        answer = values[target]
        if [m[1] for line in body.split(sep) if (m := matcher.fullmatch(line))] != [answer]:
            raise ValueError("Ambiguous copied field")
        yield _join(before, query, body+"." if sep==". " else body), answer
        values[target], values[other] = values[other], values[target]


# Expressions are fixed internal text. Neither prompts nor code are executed.
_MATH = (("{x} + {k}", "add {k} to its input", operator.add),
         ("{x} - {k}", "subtract {k} from its input", operator.sub),
         ("{x} * {k}", "multiply its input by {k}", operator.mul),
         ("{x} % {k}", "return the remainder after division by {k}", operator.mod),
         ("{x} // {k}", "return the floor of its input divided by {k}", operator.floordiv),
         ("{x} ** {k}", "raise the input to the power {k}", operator.pow))
_TEXT = (("len({x})", "count all characters"), ("{x}.strip()", "trim whitespace at both ends"),
         ("{x}.upper()", "convert letters to uppercase"), ("{x}.lower()", "convert letters to lowercase"),
         ("{x}.split()", "split into words on whitespace"), ("{x}[::-1]", "reverse the character order"),
         ("{x}.swapcase()", "invert letter case"), ("{x}.title()", "convert to title case"))
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv, ast.Pow: operator.pow}


def _lookup(body, expected):
    """Recover the answer from the displayed definitions without trusting their order."""
    hits = []
    for fn in ast.parse(body).body:
        expr = fn.body[0].value
        if isinstance(expr, ast.BinOp):
            match = (_OPS[type(expr.op)], expr.right.value) == expected
        else:
            match = ast.dump(expr) == expected
        if match:
            hits.append(fn.name)
    if len(hits)!=1:
        raise ValueError("Retrieval needs exactly one matching definition")
    return hits[0]


def _retrieval_pair(r):
    count = r.randint(2, 5)
    names = _distinct(r, _identifier, count)
    arg = r.choice(("value","number","x","n","data"))
    numeric = r.getrandbits(1)
    if not numeric:
        arg = r.choice(("text", "s", "word", "line"))
    rules = r.sample(_MATH if numeric else _TEXT, count)
    target, other = r.sample(range(count), 2)
    k = r.randint(2, 6)
    expressions = [rule[0].format(x=arg,k=k) for rule in rules]
    expected = ((rules[target][2], k) if numeric else
                ast.dump(ast.parse(expressions[target], mode="eval").body))
    goal = rules[target][1].format(k=k)
    domain = "integers" if numeric else "strings"
    question = r.choice([f"Which function is defined to {goal}?", f"Find the function that will {goal}.",
                         f"I need to {goal}. Which function should I call?", f"Select the routine to {goal}."])
    query = f"Python functions on {domain}. "+question+" "+r.choice([
        "Name only.", "Give just the identifier.", "Reply only with the function name.",
        "Copy the correct function name without parentheses."])
    newline = r.choice([" ", "\n    "])
    first = r.getrandbits(1)
    for _ in range(2):
        body = "\n\n".join(f"def {name}({arg}):{newline}return {expr}" for name,expr in zip(names,expressions))
        answer = names[target]
        if _lookup(body,expected)!=answer:
            raise ValueError("Wrong function name")
        yield _join(first, query, body), answer
        names[target], names[other] = names[other], names[target]


def _json(obj):
    return json.dumps(obj, separators=(",",":"), allow_nan=False)


def _fields(r):
    # Type belongs to the literal, never inferred from a field's name.
    n = r.randint(1,4)
    keys = r.sample(_FIELDS,n) if r.getrandbits(1) else _distinct(r,_identifier,n)
    values = [_value(r), r.randrange(-30,100), r.choice([True,False]), None,
              r.sample(_WORDS,2), f"{r.randrange(100):03}", r.randrange(1,100)/10,
              r.choice(_WORDS)+' "' +r.choice(_WORDS)+'"', {r.choice(_FIELDS):r.choice(_WORDS)}]
    return dict(zip(keys,r.sample(values,n)))


def _verify_structured(source, sep, keys, style, tool, answer):
    """Parse the field literals and typed outputs separately, including leading zeroes."""
    inputs = {}
    for line in source.splitlines():
        key, value = line.split(sep,1)
        inputs[key] = json.loads(value)
    if style=="python":
        fn = ast.parse(answer,mode="eval").body
        if fn.func.id!=tool or fn.args:
            raise ValueError("Wrong tool")
        result = {arg.arg:ast.literal_eval(arg.value) for arg in fn.keywords}
    else:
        result = json.loads(answer)
        if style=="call":
            if list(result)!=["name","arguments"] or result["name"]!=tool:
                raise ValueError("Wrong tool envelope")
            result = result["arguments"]
    if _json(result)!=_json({k:inputs[k] for k in keys}):
        raise ValueError("Incorrect fields or types")


def _structured_pair(r, tool):
    fields = _fields(r)
    selected = r.sample(list(fields), r.randint(1,len(fields)))
    style = r.choice(["python","call"]) if tool else "json"
    name = _identifier(r) if tool else None
    keys = ", ".join(selected)
    sep = r.choice([" = ",": ","="])
    changed = r.choice(selected)
    if style=="python":
        query = r.choice([f"Call {name} using only these keyword arguments in order: {keys}.",
                          f"Write the call to {name} with keywords {keys} in that order. Omit other fields."])
        query += " Reply with the Python call only."
    elif style=="call":
        query = r.choice([f"Invoke {name} with only {keys}.", f"Use the tool {name}. Include only fields {keys}."])
        query += ' Return just JSON with "name" and "arguments" in that order. Keep the requested argument order.'
    else:
        query = r.choice([f"Select only {keys}.", f"Extract these fields in order: {keys}.",
                          f"Keep exactly the following keys: {keys}.", f"Build a record with only {keys}."])
        query += r.choice([" Return a JSON object only.", " Respond with just the JSON object.",
                           " Output one JSON object, no markdown."]) + " Use the requested key order."
    query += " Read values as JSON literals."
    first = r.getrandbits(1)
    for _ in range(2):
        source = "\n".join(k+sep+_json(v) for k,v in fields.items())
        data = {k:fields[k] for k in selected}
        if style=="python":
            answer = name+"("+", ".join(f"{k}={v!r}" for k,v in data.items())+")"
        elif style=="call":
            answer = _json(dict(name=name,arguments=data))
        else:
            answer = _json(data)
        _verify_structured(source,sep,selected,style,name,answer)
        yield _join(first, query, source), answer
        value = fields[changed]
        # Contrast strings with numbers, false with zero, and null with a literal string.
        fields[changed] = (int(value) if isinstance(value,str) and value.isdigit()
                           else int(value) if type(value) is bool else _json(value))


def records(seed):
    """Yield unique normalized prompts. Adjacent pairs deliberately share the same task."""
    rng = random.Random(seed)
    seen = set()
    groups = ["copy","retrieval","json","tool"]
    while True:
        rng.shuffle(groups)
        for kind in groups:
            while True:
                if kind=="copy":
                    pair = list(_copy_pair(rng))
                elif kind=="retrieval":
                    pair = list(_retrieval_pair(rng))
                else:
                    pair = list(_structured_pair(rng,kind=="tool"))
                ids = {hashlib.sha256(" ".join(q.casefold().split()).encode()).digest() for q,a in pair}
                if len(ids)!=2 or ids & seen or any(len(q)+len(a)>508 for q,a in pair):
                    continue
                if pair[0][1]==pair[1][1]:
                    raise ValueError("Counterfactual pair should change the answer")
                seen.update(ids)
                break
            for q,a in pair:
                yield kind,q,a
