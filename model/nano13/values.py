"""Typed output vocabulary. Decode one sequence of predicted source roles."""
import json
import re

SKIP,KEY,TEXT,NUMBER,TRUE,FALSE,NULL,TOOL = range(8)
ROLES = 8
WIDTH = 16
NUMERAL = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?")


def compact(value):
    return json.dumps(value,ensure_ascii=False,separators=(",",":"),allow_nan=False)


def decode(prompt,pieces,tags):
    """A key followed by a typed span forms a field. No repair of invalid outputs."""
    fields = {}
    tool = key = None
    end = 0
    for i,(role,offset) in enumerate(tags):
        if role==SKIP:
            continue
        if i<end or not 0<=offset<WIDTH or i+offset>=len(pieces):
            return ""
        end = i+offset+1
        value = prompt[pieces[i].start():pieces[end-1].end()]
        if role==TOOL:
            if tool is not None:
                return ""
            tool = value
        elif role==KEY:
            if key is not None or value in fields:
                return ""
            key = value
        else:
            if key is None:
                return ""
            if role==NUMBER:
                if len(value)>64 or not NUMERAL.fullmatch(value):
                    return ""
                # Keep the validated JSON numeral verbatim, even beyond float precision.
            elif role in (TRUE,FALSE,NULL):
                value = {TRUE:"true",FALSE:"false",NULL:"null"}[role]
            elif role==TEXT:
                value = compact(value)
            else:
                return ""
            fields[key] = value
            key = None
    if not fields or key is not None:
        return ""
    body = "{"+",".join(compact(k)+":"+v for k,v in fields.items())+"}"
    if tool is None:
        return body
    return '{"name":'+compact(tool)+',"arguments":'+body+"}"
