"""Render matched stock changes. Independently reconstruct the ledger from text."""
from random import Random
import re

# Contrast plausible changes for the same countable goods. Keep tense aligned.
FORMS = (
    ("buys","sells","bought","sold"), ("gets","loses","got","lost"),
    ("receives","gives","received","gave"), ("adds","removes","added","removed"),
    ("finds","donates","found","donated"), ("collects","uses","collected","used"),
    ("wins","spends","won","spent"), ("earns","pays","earned","paid"),
    ("acquires","discards","acquired","discarded"), ("purchases","sends","purchased","sent"),
    ("makes","ships","made","shipped"), ("accepts","hands","accepted","handed"),
    ("gains","passes","gained","passed"), ("obtains","distributes","obtained","distributed"),
    ("creates","destroys","created","destroyed"), ("produces","delivers","produced","delivered"),
    ("recovers","drops","recovered","dropped"), ("inherits","forfeits","inherited","forfeited"),
    ("borrows","lends","borrowed","lent"),
)
PAIRS = [row[i:i+2] for row in FORMS for i in (0,2)]
CREDIT = set("""adds added collects collected buys bought receives received gets got finds found
wins won earns earned acquires acquired purchases purchased makes made accepts accepted
gains gained obtains obtained creates created produces produced recovers recovered
inherits inherited borrows borrowed""".split())
DEBIT = set("""sells sold loses lost gives gave removes removed donates donated uses used spends
spent pays paid discards discarded sends sent ships shipped hands handed passes passed
distributes distributed destroys destroyed delivers delivered drops dropped forfeits forfeited
lends lent""".split())
NAMES = ("Bea","Tara","Kai","Amir","Jules","Neal","Ada","Miki","Hana","Ty","Bo","Sol")
ITEMS = ("tokens","coins","coupons","tickets","credits")
ADVERBS = ("also","later","subsequently","soon","next","eventually","separately",
           "promptly","quickly","immediately","afterwards","personally","unexpectedly")
PAST = {v for row in FORMS for v in row[2:]}
PATTERN = re.compile(
    r"(?P<who>\w+) (?P<start>has|had|holds|held) (?P<stock>\d+) (?P<item>\w+)[.;] "
    r"(?P=who) (?P<adverb>\w+) (?P<verb>\w+) (?P<n>\d+) (?P=item)(?P<to> to \w+)?[.;] "
    r"(?P=who) (?P<end>\w+) (?P<m>\d+) (?P=item)\. How many (?P=item) "
    r"(?P<aux>does|did) (?P=who) have (?:now|at the end)\?")


def verify(text,steps,answer):
    """Balance physical units at every step, separately from the model and renderer."""
    match = PATTERN.fullmatch(text)
    if not match or match["adverb"] not in ADVERBS or match["who"] not in NAMES or match["item"] not in ITEMS:
        raise ValueError("Invalid stock evidence")
    if match["to"] and (match["to"].split()[-1] not in NAMES or match["to"].split()[-1]==match["who"]):
        raise ValueError("Invalid recipient")
    units = ["unit"]*int(match["stock"])
    labels = ["start"]
    past = match["start"] in {"had","held"}
    if past!=(match["aux"]=="did"):
        raise ValueError("Temporal mismatch")
    for verb,count in ((match["verb"],int(match["n"])),(match["end"],int(match["m"]))):
        if (verb in PAST)!=past or count<=0:
            raise ValueError("Invalid event")
        if verb in CREDIT:
            units.extend(["unit"]*count)
            labels.append("+")
        elif verb in DEBIT and len(units)>=count:
            del units[:count]
            labels.append("-")
        else:
            raise ValueError("Unsupported or impossible transfer")
    if labels!=steps or str(len(units))!=answer:
        raise ValueError("Printed evidence contradicts training labels")


def render(pair,rng,*,probe=False):
    who,other = rng.sample(NAMES,2)
    item = "tokens" if pair[0] in {"wins","won","earns","earned","makes","made","creates","created","produces","produced"} else rng.choice(("tokens","tickets","coupons"))
    a,b,c = rng.randint(25,94),rng.randint(2,12),rng.randint(2,10)
    past = pair[0] in PAST
    start = rng.choice(("had","held") if past else ("has","holds"))
    end = rng.choice(("bought","lost") if past else ("buys","loses"))
    adverb = rng.choice(ADVERBS[:4] if probe else ADVERBS[4:])
    join,sep = rng.choice((". ","; ")),rng.choice((". ","; "))
    tail = "at the end" if past else "now"
    aux = "did" if past else "does"
    sign = "+" if end in ("buys","bought") else "-"
    group = []
    for verb,action in zip(pair,("+","-"),strict=True):
        to = " to "+other if verb in {"gives","gave","hands","handed","passes","passed","lends","lent"} else ""
        q = (f"{who} {start} {a} {item}{join}{who} {adverb} {verb} {b} {item}{to}{sep}"
             f"{who} {end} {c} {item}. How many {item} {aux} {who} have {tail}?")
        steps = ["start",action,sign]
        answer = str(a+(b if action=="+" else -b)+(c if sign=="+" else -c))
        verify(q,steps,answer)
        group.append((q,steps,answer))
    return group


def dev():
    # New noun, subjects, clause combinations and pronouns. Every pair
    # contrasts an event at the same position with all quantities held fixed.
    rng = Random(1719)
    for up,down in PAIRS:
        past = up in PAST
        for kind in range(3):
            a,b,c = rng.randint(50,90),rng.randint(2,8),rng.randint(2,6)
            for verb,change in ((up,b),(down,-b)):
                to = " to Finn" if verb in {"gives","gave","hands","handed","passes","passed","lends","lent"} else ""
                opened = "started" if past else "starts"
                q = f"Noor {opened} with {a} vouchers. "
                if kind==0:
                    q += f"She {verb} {b} vouchers{to}. How many vouchers remain?"
                    result = a+change
                elif kind==1:
                    q += f"She {verb} {b} vouchers{to} and {'sold' if past else 'sells'} {c} more. What is the final count?"
                    result = a+change-c
                else:
                    q += f"She {'bought' if past else 'buys'} {c} vouchers, then {verb} {b} vouchers{to}. How many does Noor have now?"
                    result = a+c+change
                yield q,str(result)
