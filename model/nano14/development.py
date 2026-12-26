"""Small diagnostic split. The new instruction forms do not come from training generators."""
from random import Random


def cases():
    rng = Random(408)
    numbers = rng.sample(range(4,60),48)
    for i in range(16):
        a,b,c = numbers[3*i:3*i+3]
        first,second = rng.sample("Tina Ibrahim Grace Melissa Marcel Andy Thu".split(),2)
        label = rng.choice(("rose","ocean","crocus","clay","tin"))
        yield "math",f"{first} put {a} things on a shelf and added {b} more. What's the new total?",str(a+b)
        yield "math",f"Find the result of ({a} + {b}) - {c%min(a,b)}.",str(a+b-c%min(a,b))
        yield "output",f"Give the output of this Python program.\nu = {a}\nprint(u + {c})",str(a+c)
        yield "output",f"What is logged?\nlet rate = {b}; console.log(rate * 3);",str(b*3)
        yield "logic",f"{second} came after {first} but before Leo. Who was earliest? Just the name. Round {i}.",first
        yield "reading",f"Box {a} is {label}. {second} owns box {b}. {first} owns box {a}. Whose box is {label}? Name only.",first
        yield "structured",f"Make a JSON record. Set the label to '{label}' and total to {b}.",dict(label=label,total=b)
        yield "structured",f"Represent this as JSON using tool and args. Call mark_row with id={a} and color='{label}'.",dict(tool="mark_row",args=dict(id=a,color=label))
