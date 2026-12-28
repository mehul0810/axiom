"""Verified pairs. Each counterfactual supplies the other's incorrect answer."""
import random
from model.nano45.data import WORDS,p


def examples():
    rng = random.Random(460)
    held = p.Filter(p.reserved(p.material.read(),p.natural.load()["articles"]))
    seen = set()
    records = []
    while len(records)<8192:
        a,b = sorted(rng.sample(range(2,21),2),reverse=True)
        word = rng.choice([True,False])
        x,y = (WORDS[a],WORDS[b]) if word else (str(a),str(b))
        color = rng.choice("blue red orange yellow black white green purple gray".split())
        place = rng.choice("north west east south upper lower central".split())
        item = rng.choice("books crates tickets bags pens shoes cups boxes".split())
        k = rng.randrange(4)
        if k==0:
            context = rng.choice([f"The {color} team scored {x} points and the {place} team scored {y}.",
                                  f"Final scores were {y} for the {place} team and {x} for the {color} team.",
                                  f"With {x} points the {color} team defeated the {place} team, who scored {y}."])
            group = [(context+" "+rng.choice([f"Give the {t} team's score.",f"How many points did the {t} team earn?"]),n)
                     for t,n in ((color,a),(place,b))]
        elif k==1:
            group = [(rng.choice([f"At the {place} station it was {x} degrees {t} zero.",
                                  f"The thermometer at the {place} gate showed {x} degrees {t} freezing on the Celsius scale.",
                                  f"The {place} room was {x} degrees {t} zero."])+" What is the signed temperature?",n)
                     for t,n in (("above",a),("below",-a))]
        elif k==2:
            group = [(rng.choice([f"A shop has {x} {color} {item}. It {t} {y}. How many does it have now?",
                                  f"Starting with {x} {item}, a {place} depot {t} {y} {item}. Find the final count.",
                                  f"The {color} store {t} {y} {item}. Its stock just before that was {x}. What is the new stock?"]),n)
                     for t,n in (("receives",a+b),("sells",a-b))]
        else:
            group = [(rng.choice([f"The {color} truck drove {v} miles, not {w}. How far did it drive in miles?",
                                  f"A report of {w} miles for the {color} van was wrong. The real distance was {v} miles. Give the distance in miles.",
                                  f"Correct the {color} bus mileage from {w} to {v}. What is the corrected mileage?"]),n)
                     for v,w,n in ((x,y,a),(y,x,b))]
        suffix = rng.choice(["Give one integer only.","Reply with just the integer.","Answer with a signed integer.",
                             "Return the number only.","Please output an integer and nothing else."])
        pair = [(q+" "+suffix," "+str(v)) for q,v in group]
        if any(q in seen or held.matches(q) for q,_ in pair):
            continue
        parse = WORDS.index if word else int
        m,n = parse(x),parse(y)
        if [int(answer) for _,answer in pair]!=[[m,n],[m,-m],[m+n,m-n],[m,n]][k]:
            raise ValueError("Incorrect pair")
        seen.update(q for q,_ in pair)
        records.extend(pair)
    return records
