"""Paired typed supervision with source offsets and independent JSON round trips."""
import json
import random
from string import ascii_lowercase

from model.nano12.spans import WORD
from . import values as v

KEYS = ("id name office owner days room seats stock count retries city host label status active "
        "enabled closed pin postal_code team colour note paid amount level stage hours item code "
        "region user tag route summary public score distance due priority price tickets place "
        "archived handle project user_id number category limit message visible token flag").split()
NAMES = "Nova Rune Moira Chao Otis Sana Ren Ana Nia Nori Luca Zoë Amélie Vista Bluebay".split()
VERBS = "book save edit open close find create log reset update set archive reserve check send".split()
NOUNS = "desk ticket plan order alert notice shift parcel task event report user".split()


def value(rng,key):
    choice = rng.randrange(12)
    if key in ("active","enabled","closed","paid","public","archived","visible","flag"):
        return rng.choice((True,False))
    if choice==2 and key in ("note","tag","status","message","summary","room","owner"):
        return None
    if key in ("days","seats","stock","count","retries","hours","tickets","level","number","limit","priority"):
        return rng.randrange(501)
    if key in ("amount","score","price","distance"):
        return rng.randint(1,300)/10
    if key in ("pin","postal_code","user_id"):
        return f"{rng.randrange(100):04d}"
    if key=="colour":
        return rng.choice(("red","ochre","beige","green","navy","coral"))
    if key=="status":
        return rng.choice(("open","closed","pending","on hold","in transit"))
    if key in ("name","user","owner","handle","contact"):
        return rng.choice(NAMES)
    name = rng.choice(NAMES)
    return rng.choice((name,name.lower(),name+" "+rng.choice(("Point","Park","Street")),
                       name.upper()+"-"+str(rng.randrange(1000)),name+"_"+str(rng.randrange(100))))


def token(value,quote):
    if isinstance(value,str):
        return quote,value,v.TEXT
    role = {None:v.NULL, True:v.TRUE, False:v.FALSE}[value] if value is None or type(value) is bool else v.NUMBER
    return "",v.compact(value),role


def render(query,tool,first,fields,sep,join,quote,omit,wrapper):
    parts = []
    marks = []
    def emit(text,role=v.SKIP):
        if role:
            marks.append((sum(map(len,parts)),len(text),role))
        parts.append(text)

    def instruction():
        if tool:
            left,right = query.split("@")
            emit(left)
            emit(tool,v.TOOL)
            emit(right)
        else:
            emit(query)

    inline = wrapper==("(",")")
    if inline:
        left,right = query.split("@")
        emit(left)
        emit(tool,v.TOOL)
    elif first:
        instruction()
        emit("\n")
    emit(wrapper[0])
    for i,(key,val) in enumerate(fields.items()):
        if i:
            emit(sep)
        keep = key not in omit
        emit(key,v.KEY if keep else v.SKIP)
        emit(join)
        edge,text,role = token(val,quote)
        emit(edge)
        emit(text,role if keep else v.SKIP)
        emit(edge)
    emit(wrapper[1])
    if inline:
        emit(right)
    elif not first:
        emit("\n")
        instruction()
    prompt = "".join(parts)
    words = list(WORD.finditer(prompt))
    starts = {m.start():i for i,m in enumerate(words)}
    ends = {m.end():i for i,m in enumerate(words)}
    tags = [[0,0] for _ in words]
    for start,length,role in marks:
        i = starts[start]
        tags[i] = [role,ends[start+length]-i]
    answer = {k:val for k,val in fields.items() if k not in omit}
    if tool:
        answer = dict(name=tool,arguments=answer)
    expected = v.compact(answer)
    if v.decode(prompt,words,tags)!=expected or v.compact(json.loads(expected))!=expected:
        raise ValueError("Visible prompt cannot produce the required typed fields")
    return "tool" if tool else "json",prompt,expected,tags


def records(seed):
    rng = random.Random(seed)
    pick = rng.choice
    for i in range(200_000):
        keys = rng.sample(KEYS,rng.randint(1,5))
        if rng.random()<.4:
            keys[0] = "k_"+"".join(rng.choices(ascii_lowercase,k=5))
        fields = {k:value(rng,k) for k in keys}
        omit = rng.sample(keys,1) if len(keys)>1 and rng.random()<.2 else []
        tool = None
        if i%2:
            tool = pick(VERBS)+"_"+pick(NOUNS)
            query = pick(("Use @. Return JSON containing name and arguments.",
                          "Return one JSON tool call to @ with name and arguments.",
                          'Call @. Respond only with {"name":...,"arguments":{...}}.',
                          "Invoke @ with these parameters. Use name and arguments in JSON.",
                          "Tool: @. Encode the call as JSON using name and arguments.",
                          "Please call @ and output its name and arguments as JSON only."))
        else:
            query = pick(("Encode these fields as JSON.", "Output only a JSON object.",
                          "Return one JSON record using the original types.", "Reply in JSON.",
                          "Build an object with these keys and values. Only JSON please.",
                          "I need the following data in JSON. No extra text.",
                          "Convert to JSON. Retain the types of all entries."))
        if omit:
            query += f" Omit {omit[0]}."
        quote = pick(('"','"',"'",""))
        if not quote:
            query += " Preserve zero-padded codes as strings."
        first = rng.getrandbits(1)
        sep = pick((", ","\n","; "," | ",", ","\n- "))
        join = pick((": ","=",":"," = "," is "," -> "))
        wrapper = pick([("",""),("",""),("Data: ",""),("Record:\n",""),("Fields: ",".")])
        if tool and not omit and rng.randrange(4)==0:
            # A compact call can also be the source. These are data, never executable inputs.
            query = pick(("Encode @ as a JSON call using name and arguments.",
                          "Tool call: @. Return just the JSON with name and arguments.",
                          "Convert @ to JSON. Use keys name and arguments."))
            first = True
            sep,join,quote,wrapper = ", ","=",'"',("(",")")
        make = lambda:render(query,tool,first,fields,sep,join,quote,omit,wrapper)
        a = make()
        change = pick([k for k in keys if k not in omit])
        for _ in range(50):
            replacement = value(rng,change)
            if v.compact(replacement)!=v.compact(fields[change]):
                fields[change] = replacement
                break
        b = make()
        if a[1]==b[1] or a[2]==b[2]:
            raise ValueError("Missing counterfactual")
        yield a,b
