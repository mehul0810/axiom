"""Paired natural-language schemas, labelled by their original character offsets."""
import json
from random import Random
from string import ascii_lowercase

from model.nano12.spans import WORD
from model.nano13 import structured as old
from . import layout as v


def render(fields,wrapper,style):
    start,sep,link,quote,ending,columns = style
    parts,marks = [],[]
    def emit(s,role=0,arity=None):
        if role:
            marks.append((sum(map(len,parts)),len(s),role,arity))
        parts.append(s)

    def value(x):
        edge,s,role = old.token(x,quote)
        emit(edge)
        emit(s,role)
        emit(edge)

    def entries(obj):
        for i,(k,x) in enumerate(obj.items()):
            if i:
                emit(sep)
            if isinstance(x,dict):
                emit(k,v.OBJECT,len(x))
                emit(" is the object {")
                entries(x)
                emit("}")
            elif isinstance(x,list):
                emit(k,v.ARRAY,len(x))
                emit(" is the array [")
                for j,item in enumerate(x):
                    if j:
                        emit(", ")
                    value(item)
                emit("]")
            else:
                emit(k,v.KEY)
                emit(link)
                value(x)

    emit(start)
    expected = fields
    if wrapper:
        tool,mode = wrapper
        emit(tool,mode)
        key,args = ("name","arguments") if mode==v.TOOL else ("tool","args")
        expected = {key:tool,args:fields}
        emit(f". Return JSON with {key} set to the function name and {args} to its parameters. ")
    if columns:
        def labels():
            emit("Keys in order: ")
            for i,k in enumerate(fields):
                if i:
                    emit(", ")
                emit(k,v.COLUMN)
        def items():
            emit("Values in order: ")
            for i,x in enumerate(fields.values()):
                if i:
                    emit(", ")
                value(x)
        a,b = (items,labels) if columns==2 else (labels,items)
        a()
        emit("\n")
        b()
    else:
        entries(fields)
    emit(ending)
    q = "".join(parts)
    words = list(WORD.finditer(q))
    starts = {m.start():i for i,m in enumerate(words)}
    ends = {m.end():i for i,m in enumerate(words)}
    tags = [[0,0] for _ in words]
    for pos,size,role,count in marks:
        i = starts[pos]
        tags[i] = [role,count-1 if count else ends[pos+size]-i]
    a = v.compact(expected)
    if v.decode(q,words,tags)!=a or v.compact(json.loads(a))!=a:
        raise ValueError("Wrong labelled layout")
    return q,a,tags


def records(seed):
    rng = Random(seed)
    pick = rng.choice
    for _ in range(150_000):
        keys = rng.sample(old.KEYS,rng.randint(1,4))
        if rng.random()<.3:
            keys[0] = "field_"+"".join(rng.choices(ascii_lowercase,k=5))
        fields = {k:old.value(rng,k) for k in keys}
        mode = rng.randrange(6)
        wrapper = None
        if rng.getrandbits(1):
            tool = pick(old.VERBS)+"_"+pick(old.NOUNS)
            wrapper = (tool,pick((v.CALL,v.TOOL)))
            start = pick(("Call ","Prepare arguments for ","Use the function ","Make a tool call to "))
        else:
            start = pick(("Return JSON only. ","Write a JSON object for these fields.\n",
                          "Respond with a JSON record. ","Convert to JSON. ","JSON object please.\n"))
        style = (start,pick((", ","; ","\n"," | ")),pick((" is "," = ","="," should be ",": ")),
                 pick(('"',"'")),pick(("",".","\nNo other fields.","\nNo commentary.")),
                 mode if mode in (1,2) else 0)
        target = fields
        if mode==3:
            target = {k:old.value(rng,k) for k in rng.sample(old.KEYS,rng.randint(1,3))}
            fields[pick(("details","data","profile","location","booking"))] = target
        elif mode in (4,5):
            key,pool = pick(((pick(("people","hosts","visitors","members","guests")),old.NAMES),
                             ("counts",range(1,300)),("labels",old.NOUNS),("flags",[True,False,None]),
                             ("codes",[f"{n:03d}" for n in rng.sample(range(100),8)])))
            target = rng.choices(pool,k=rng.randint(1,5))
            fields[key] = target
        if mode>=3:
            keys = list(fields)
            rng.shuffle(keys)
            fields = {k:fields[k] for k in keys}
        before = render(fields,wrapper,style)
        if isinstance(target,list):
            i = rng.randrange(len(target))
            target[i] = pick([n for n in pool if n!=target[i]])
        else:
            k = pick(list(target))
            for _ in range(32):
                other = old.value(rng,k)
                if v.compact(target[k])!=v.compact(other):
                    target[k] = other
                    break
        after = render(fields,wrapper,style)
        if before[0]==after[0] or before[1]==after[1]:
            raise ValueError("Unchanged intervention")
        yield before,after
