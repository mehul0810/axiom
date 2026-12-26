"""Compositions held out for diagnosis. No generated training templates imported."""
from random import Random


def cases():
    r = Random(1518)
    for i in range(20):
        a,b,c,d = r.randint(17,48),r.randint(3,8),r.randint(2,7),r.randint(1,5)
        x,y,z = r.sample("Paco Clem Lian Jane Meg Oscar Olive Eric Ira Vik Glen Gia Yumi".split(),3)
        yield "stories",f"{x} left with {a} postcards, mailed {b} along the way and purchased {c} at a kiosk. Count the postcards on hand.",str(a-b+c)
        yield "stories",f"A hall has {a} benches seating {b} spectators apiece. If {c} seats go unfilled, how many spectators came?",str(a*b-c)
        yield "expressions",f"Report the integer value of {a} - ({b} + {c}).",str(a-b-c)
        yield "expressions",f"Only a number please. {a}+{b}*{c}-{d} equals what?",str(a+b*c-d)
        yield "code",f"Identify stdout.\ncredit = {a}\ncredit -= {b}\nprint(credit + {c})",str(a-b+c)
        yield "code",f"Give what this line writes.\nconsole.log(({a}-{b})*{c})",str((a-b)*c)
        yield "order",f"{x} crossed the line ahead of {y} but behind {z}. Which runner won? Just a name.",z
        yield "order",f"{y} is older than {z}. {x} is older than {y}. Name the youngest of the three.",z
        yield "state",f"The journal went from {y} to {z}, then from {z} to {x}. Who ended up with the journal?",x
        yield "reading",f"{z} checks passes. {x}'s pass is ochre. {y}'s is crimson. Only the ochre pass opens the cabin. Which rider can open it?",x
