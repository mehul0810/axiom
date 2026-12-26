"""Distractors that look extractive but require calculation, execution or formatting."""
import json
import operator
import random
import string


def records(seed):
    rng = random.Random(seed)
    pick = rng.choice
    nouns = "pier dock room hall office bin crate floor order shipment flight".split()
    names = "Elise Lena Kiran Shira Matias Milo Sara Max Jo Ravi Ivy Chen Alex Fern".split()
    for i in range(10**6):
        name, other = rng.sample(names,2)
        code = "".join(rng.choices(string.ascii_uppercase,k=3))+f"-{rng.randrange(1000):03d}"
        noun = pick(nouns)
        a,b = rng.sample(range(2,50),2)
        if i%4==0:
            fields = {noun:code,"contact":name,"active":bool(a%2)}
            body = pick(["\n"," | ",", "]).join(f"{k}: {json.dumps(v)}" for k,v in fields.items())
            keys = rng.sample(list(fields),rng.randint(1,3))
            tool = pick(("dispatch","update_"+noun,"lookup"))
            wanted = {k:fields[k] for k in keys}
            if rng.getrandbits(1):
                ask = f"Output a JSON object containing only {', '.join(keys)}. Preserve types."
            else:
                ask = (f"Return a JSON call to {tool}. Use name and arguments as keys. "
                       f"Include only {', '.join(keys)} in arguments.")
                wanted = {"name":tool,"arguments":wanted}
            reply = json.dumps(wanted,separators=(",",":"))
            if json.loads(reply)!=wanted:
                raise ValueError("Invalid typed example")
            kind = "structured"
        elif i%4==1:
            body = f"Delivery {code}. {name} packed {a} boxes. {other} packed {b} boxes."
            if rng.getrandbits(1):
                ask = "How many boxes did they pack altogether?"
                result = a+b
            else:
                ask = "What is the absolute difference between their box counts?"
                result = abs(a-b)
            reply = str(result)
            kind = "quantity"
        elif i%4==2:
            # Fixed arithmetic templates. Only the output mode is supervised.
            symbol,op = pick([("+",operator.add),("-",operator.sub),("*",operator.mul)])
            fn = "adjust_"+noun
            body = pick([f"def {fn}(x):\n    return x {symbol} {b}\n\nprint({fn}({a}))",
                         f"function {fn}(x) {{ return x {symbol} {b}; }}\nconsole.log({fn}({a}));",
                         f"<?php\nfunction {fn}($x) {{ return $x {symbol} {b}; }}\necho {fn}({a});"])
            ask = pick(["What does this print?", "Give the exact output.", "Predict the printed value."])
            reply = str(op(a,b))
            kind = "trace"
        else:
            third = pick([n for n in names if n not in (name,other)])
            order = [name,other,third]
            statements = [f"{name} finished before {other}.",f"{other} finished before {third}."]
            rng.shuffle(statements)
            body = f"Race {code}. "+" ".join(statements)
            position = rng.randrange(3)
            ask = f"Who finished {('first','second','last')[position]}?"
            reply = order[position]
            kind = "ordering"
        ask += pick([" Answer only.", " No commentary.", " Return only the result.", ""])
        yield kind, (body+"\n"+ask if rng.getrandbits(1) else ask+"\n"+body), reply
