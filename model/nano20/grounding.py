"""Original contrast pairs and a bounded, deterministic instruction reader.

A request must parse completely. Data stays literal, including instruction-like
strings inside JSON. Never infer missing fields or silently drop qualifiers.
"""
import json
import re
from random import Random

from model.nano11.sources import normal
from model.nano13.values import compact

# Preserve decimal spelling and the difference between quoted and typed values.
_KEY = r'[a-zA-Z_][a-zA-Z_0-9-]{0,47}'
_STRING = r'"(?:[^"\\\x00-\x1f]|\\["\\/bfnrt]|\\u[0-9A-Fa-f]{4})*"'
_VALUE = rf'{_STRING}|true|false|null|-?(?:0|[1-9][0-9]{{0,63}})(?:\.[0-9]{{1,64}})?'
_BIND = re.compile(rf'(?i:(?:the )?key )?(?:"({_KEY})"|({_KEY})) *(?:=|:| (?i:set to|is) ) *'
                   r'(?:(?i:(?:the )?(integer|number|string|boolean|null)(?: value)? ) *)?'
                   rf'({_VALUE})')
_SEP = re.compile(r'(?: *, *(?:(?i:and) )?| *; *| (?i:and) )')
_VERB = r'(?:please )?(?:return|give me|provide|output|emit|write|respond with|reply with)'
_ONLY = r'(?:(?:only|just) )?'
_JSON = re.compile(_VERB+' '+_ONLY+r'(?:a |an )?(?:compact |valid )?json(?: object)?'
                   r'(?: only)?(?: (?:with|containing|for)(?: these fields)?)?(?: *: *| )', re.I)
_COPY = re.compile(_VERB+r' (?:exactly|only) (?:this|the following) JSON(?: verbatim)? *: *(.+)',re.I|re.S)


def _unique(pairs):
    if len(dict(pairs))!=len(pairs):
        raise ValueError("Duplicate JSON key")
    return dict(pairs)


def _invalid(value):
    raise ValueError("Invalid JSON constant")


class _Number(str):
    """A JSON number retained in its original spelling."""


def _literal(source):
    if source.count("[")+source.count("{")>32:
        raise ValueError("JSON nesting limit")
    parsed = json.loads(source,object_pairs_hook=_unique,parse_constant=_invalid,
                        parse_int=_Number,parse_float=_Number)
    # Reject lone escaped surrogates too.
    compact(parsed).encode()
    return parsed


def _bindings(body):
    fields = {}
    pos = 0
    while len(fields)<16:
        field = _BIND.match(body,pos)
        if not field:
            return
        key = field[1] or field[2]
        if key in fields:
            return
        declared,raw = field[3],field[4]
        value = _literal(raw)
        if declared:
            # No coercion, even for JSON booleans or quoted numerals.
            kind = {_Number:"number",bool:"boolean",str:"string",type(None):"null"}[type(value)]
            if declared.lower()=="integer":
                if kind!="number" or "." in raw:
                    return
            elif declared.lower()!=kind:
                return
        fields[key] = raw
        if body[field.end():] in ("","."):
            return "{"+",".join(compact(k)+":"+v for k,v in fields.items())+"}"
        sep = _SEP.match(body,field.end())
        if not sep:
            return
        pos = sep.end()


def _lookup(text):
    hit = re.fullmatch(r'(?:from|given) (\{.+\})(?: *, *| +)'+_VERB+' '+_ONLY+
                       r'the value (?:of|for) (?:"('+_KEY+r')"|('+_KEY+r'))(?: as JSON)?\.?',text,re.I|re.S)
    if hit:
        fields = _literal(hit[1])
        key = hit[2] or hit[3]
        if key not in fields or isinstance(fields[key],(list,dict)):
            return
        value = fields[key]
        if isinstance(value,_Number):
            return str(value)
        if isinstance(value,str) and not re.search(r' as JSON\.?$',text,re.I):
            return value if value.strip() and value.isprintable() else None
        return compact(value)


_SORT = {"sort alphabetically": False,"sort these words alphabetically": False,
         "sort in alphabetical order": False,"sort in reverse alphabetical order": True}
_DISTINCT = ("remove duplicates","drop duplicates","keep the first occurrence of each word")
_REVERSE = ("reverse the list","reverse the order")
_CASE = {"convert to uppercase":str.upper,"uppercase the words":str.upper,
         "convert to lowercase":str.lower,"lowercase the words":str.lower}


def _list(text):
    parts = re.fullmatch(r'(.{1,240}?) *(?:, then |, | and then | then )'
                         r'(?:join|separate) (?:them |the words )?(?:with|using) ("[^"\w\n]{1,5}")'
                         r' *: *([a-z]+(?: *, *[a-z]+){1,31})\.?',text,re.I|re.ASCII)
    if not parts:
        return
    words = re.split(r' *, *',parts[3])
    if not (all(w.islower() for w in words) or all(w.isupper() for w in words)):
        return
    for step in re.split(r', then |, | and then | then ',parts[1].lower()):
        if step in _SORT:
            words.sort(reverse=_SORT[step])
        elif step in _DISTINCT:
            words = list(dict.fromkeys(words))
        elif step in _REVERSE:
            words.reverse()
        elif step in _CASE:
            words = list(map(_CASE[step],words))
        else:
            return
    sep = json.loads(parts[2])
    if sep.isprintable():
        return sep.join(words)


def predict(text):
    if not isinstance(text,str) or not 1<=len(text)<=2048:
        return
    text = text.strip()
    try:
        literal = _COPY.fullmatch(text)
        if literal:
            _literal(literal[1])
            return literal[1]
        prefix = _JSON.match(text)
        if prefix:
            return _bindings(text[prefix.end():])
        if text.lower().startswith(("from {","given {")):
            return _lookup(text)
        return _list(text)
    except (ValueError,RecursionError):
        return


_PEOPLE = "Asha Carlo Jia Matej Eva Remi Divya Reed Hana Tessa Milan Zoya Pablo Ruth Lin Omar Vera Finn Alma Oscar".split()
_WORDS = ("maple tile barrel jar slate cedar cloth silk chalk brass paper ink rope pin sponge plum "
          "lemon mint pear lime tomato squash peach dill sage rose apple melon cherry fig olive berry").split()
_SITES = ("north gate","studio","side entrance","courtyard","ticket office","bus stop",
          "west wing","lobby","fountain","east gate","cafe","reception desk","oak tree","clock tower")


def _record(rng,dev):
    a,b = rng.sample(range(1,97),2)
    categories = [
        ("owner reviewer author editor contact lead", "sender recipient", rng.sample(_PEOPLE,2)),
        ("copies pages size count hours minutes", "rows columns", (a,b)),
        ("active ready visible approved paid checked", "locked hidden", (True,False)),
        ("source destination start end origin stop", "pickup dropoff", rng.sample(_SITES,2)),
        ("order_id user_id team_id item_id batch_id", "run_id job_id", (str(a),str(b))),
    ]
    train_keys,dev_keys,(left,right) = rng.choice(categories)
    x,y = rng.sample((dev_keys if dev else train_keys).split(),2)
    z,extra = rng.choice([("note",None),("urgent",False),("room",str(a)),
                          ("tag","stock, "+rng.choice(_WORDS))])
    return ({x:left,y:right,z:extra},{x:right,y:left,z:extra})


def _objects(rng,dev):
    prefix,op,sep = rng.choice((
        ("Respond with just a JSON object containing "," set to ",", "),
        ("Please provide compact JSON for these fields: ",": ","; "),
    ) if dev else (
        ("Return only JSON: ","=",", "),
        ("Output a JSON object with "," set to "," and "),
        ("Write compact JSON with ",": ",", "),
        ("Give me JSON only: "," is ",", "),
        ("Reply with a JSON object containing ","=","; "),
    ))
    for record in _record(rng,dev):
        q = prefix + sep.join(k+op+json.dumps(v) for k,v in record.items())+"."
        yield q,compact(record)


def _read(rng,dev):
    records = _record(rng,dev)
    key = rng.choice(list(records[0])[:2])
    copy = rng.random()<.25
    typed = rng.choice([True,False])
    render = json.dumps if dev else rng.choice([compact,json.dumps])
    direct = rng.getrandbits(1)
    for record in records:
        data = render(record)
        if copy:
            prefix = "Please output only the following JSON verbatim" if dev else "Return exactly this JSON"
            yield prefix+": "+data,data
        else:
            q = (f'Given {data}, give me just the value for "{key}"' if dev else
                 f'From {data}, return only the value of {key}' if direct else
                 f'Given {data}, output the value of "{key}"')
            value = record[key]
            yield q+(" as JSON." if typed else "."),value if isinstance(value,str) and not typed else compact(value)


def _words(rng,dev):
    source = rng.sample(_WORDS[-9:] if dev else _WORDS[:-9],rng.randint(3,6))
    source.insert(rng.randrange(len(source)),rng.choice(source))
    sep = rng.choice([" / "," + "," | "] if dev else [", ",":","-","/"," | "," "])
    distinct = rng.choice(["keep the first occurrence of each word"] if dev else
                          ["remove duplicates","drop duplicates"])
    steps = [distinct]
    if rng.choice([True,False]):
        steps.append("uppercase the words" if dev else "convert to uppercase")
    rng.shuffle(steps)
    order = "sort in alphabetical order" if dev else rng.choice(["sort alphabetically","sort these words alphabetically"])
    for reverse in (False,True):
        instructions = [order]+steps
        if reverse:
            instructions += ["reverse the order" if dev else "reverse the list"]
        last = ("separate the words using " if dev else "join them with ")+compact(sep)
        q = (" and then " if dev else ", then ").join(instructions+[last])
        result = sep.join(sorted(set(source),reverse=reverse))
        yield q[0].upper()+q[1:]+": "+", ".join(source)+".",result.upper() if len(steps)==2 else result


def _handoffs(rng,dev):
    people = rng.sample(_PEOPLE[-5:] if dev else _PEOPLE[:-5],3)
    items = rng.sample(_WORDS[-9:] if dev else _WORDS[:-9],3)
    codes = rng.sample(range(12,100),3)
    manifest = list(zip(people,codes))
    cargo = list(zip(codes,items))
    rng.shuffle(manifest)
    rng.shuffle(cargo)
    if dev:
        first = [f"Crate {n} was signed for by {p}." for p,n in manifest]
        second = [f"The label on crate {n} reads {x}." for n,x in cargo]
    else:
        first = [rng.choice((f"{p} collected crate {n}.",f"{p} picked up crate {n}.")) for p,n in manifest]
        second = [rng.choice((f"Crate {n} is labeled {x}.",f"Crate {n} bears the label {x}.")) for n,x in cargo]
    story = " ".join(first+second if rng.getrandbits(1) else second+first)
    owners = ({int(n):p for n,p in re.findall(r"Crate (\d+) was signed for by (\w+)\.",story)} if dev else
              {int(n):p for p,n in re.findall(r"(\w+) (?:collected|picked up) crate (\d+)\.",story)})
    labels = {x:int(n) for n,x in re.findall(r"[Cc]rate (\d+) (?:is labeled|bears the label|reads) (\w+)\.",story)}
    if rng.getrandbits(1):
        template = ("Whose signature goes with the {} label?" if dev else
                    rng.choice(("Who picked up the crate labeled {}?",
                                "Which person collected the crate marked {}?")))
        clues,answers = items,people
    else:
        template = ("What label was on the crate that {} signed for?" if dev else
                    rng.choice(("What label was on the crate {} collected?",
                                "Which label did {}'s crate have?")))
        clues,answers = people,items
    for i in rng.sample(range(3),2):
        if len(labels)!=3 or len(owners)!=3 or owners[labels[items[i]]]!=people[i]:
            raise ValueError("Broken crate record")
        yield story+" "+template.format(clues[i])+" One word only.",answers[i]


def _updates(rng,dev):
    name,other = rng.sample(_PEOPLE[-5:] if dev else _PEOPLE[:-5],2)
    old,new,extra = rng.sample(_SITES,3)
    if dev:
        note = (f"At first, {name} was going to meet us at the {old}. "
                f"{other} will meet us at the {extra}. "
                f"A later message from {name} says to meet at the {new} instead.")
        questions = ("Where was the original meeting with {} supposed to be?",
                     "Where should we go to see {} according to the latest message?")
    else:
        first = rng.choice((f"We arranged to meet {name} at the {old}.",f"Our plan was to meet {name} at the {old}."))
        second = rng.choice((f"{name} then moved our meeting to the {new}.",
                             f"Later, {name} confirmed a change of location to the {new}."))
        distraction = f"We have a separate meeting with {other} at the {extra}."
        clauses = [first,second]
        clauses.insert(rng.randrange(3),distraction)
        note = " ".join(clauses)
        questions = rng.choice((("Where did we first plan to meet {}?","Where are we meeting {} now?"),
                                ("What was the initial meeting place for {}?","What is the revised meeting place for {}?")))
    sites = re.findall(r"(?:at|to) the ([a-z ]+)[.]",note.replace(" instead.","."),re.ASCII)
    if [site for site in sites if site!=extra]!=[old,new] or sites.count(extra)!=1:
        raise ValueError("Ambiguous change of venue")
    for question,answer in zip(questions,(old,new)):
        yield note+" "+question.format(name)+" Give just the place name.",answer


def build(held):
    """Keep entire contrasts together across reservation checks and both splits."""
    seen = set()
    stats = {}
    train,dev = [],[]
    for group,make,n in (("bind",_objects,2048),("read",_read,1024),("list",_words,1024),
                         ("handoffs",_handoffs,2048),("updates",_updates,2048)):
        sizes = stats[group] = {}
        for test,sink,count in ((True,dev,n//32),(False,train,n)):
            rng = Random("nano20-"+group+str(test))
            start = len(sink)
            for _ in range(4*count):
                pair = list(make(rng,test))
                forms = {normal(q) for q,_ in pair}
                if len(forms)!=2 or len({a for _,a in pair})!=2:
                    raise ValueError("Missing contrast")
                if forms & seen or any(held.matches(q) for q,_ in pair):
                    continue
                if make in (_objects,_read,_words) and any(predict(q)!=a for q,a in pair):
                    raise ValueError(f"Instruction readback failed in {group}")
                seen.update(forms)
                sink.extend(pair)
                if len(sink)-start==count:
                    break
            else:
                raise ValueError(f"Insufficient distinct {group} contrasts")
            sizes["validation" if test else "training"] = count
    return train,dev,stats
