"""Decode predicted key, value and container positions without executing text."""
import json
from model.nano13.values import (KEY, TEXT, NUMBER, TRUE, FALSE, NULL, SKIP,
    TOOL, WIDTH, NUMERAL, compact)

CALL, OBJECT, ARRAY, COLUMN = range(8,12)
ROLES = 12


def decode(text,pieces,tags):
    """Container labels name one word and predict arity. Other labels predict width."""
    if len(tags)!=len(pieces):
        return None
    nodes = []
    columns = []
    tool = None
    end = 0
    for i,(role,n) in enumerate(tags):
        if role==SKIP:
            continue
        if i<end or not 0<=n<WIDTH:
            return None
        end = i+1 if role in (OBJECT,ARRAY) else i+n+1
        if end>len(pieces):
            return None
        value = text[pieces[i].start():pieces[end-1].end()]
        if role in (TOOL,CALL):
            if tool is not None:
                return None
            tool = role,value
        elif role==COLUMN:
            columns.append((KEY,value,0))
        else:
            nodes.append((role,value,n+1))
    if columns:
        if len(columns)!=len(nodes):
            return None
        nodes = [x for pair in zip(columns,nodes) for x in pair]
    stream = iter(nodes)

    def scalar():
        role,value,_ = next(stream)
        if role==NUMBER and len(value)<=64 and NUMERAL.fullmatch(value):
            return value
        if role==TEXT:
            return compact(value)
        if role in (TRUE,FALSE,NULL):
            return {TRUE:"true",FALSE:"false",NULL:"null"}[role]
        raise ValueError("Expected a value")

    def fields(size=None,depth=0):
        if depth>3:
            raise ValueError("Excessive nesting")
        obj = {}
        while size is None or len(obj)<size:
            item = next(stream,None)
            if item is None and size is None:
                break
            if item is None or item[1] in obj:
                raise ValueError("Duplicate or missing field")
            role,key,count = item
            if role==KEY:
                obj[key] = scalar()
            elif role==OBJECT:
                obj[key] = fields(count,depth+1)
            elif role==ARRAY:
                obj[key] = "["+",".join([scalar() for _ in range(count)])+"]"
            else:
                raise ValueError("Expected a field")
        if not obj:
            raise ValueError("Missing object")
        return "{"+",".join(compact(k)+":"+v for k,v in obj.items())+"}"

    try:
        body = fields()
    except (StopIteration,ValueError):
        return None
    if tool is None:
        return body
    name,args = ("name","arguments") if tool[0]==TOOL else ("tool","args")
    return "{"+compact(name)+":"+compact(tool[1])+","+compact(args)+":"+body+"}"
