"""Typed output vocabulary. Decode one sequence of predicted source roles."""
import json
import re

SKIP,KEY,TEXT,NUMBER,TRUE,FALSE,NULL,TOOL,COLUMN = range(9)
ROLES = 9
WIDTH = 16
NUMERAL = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?")


def compact(value):
    return json.dumps(value,ensure_ascii=False,separators=(",",":"),allow_nan=False)


def decode(prompt,pieces,tags):
    """Predict alternating fields or a separate ordered list of column labels."""
    keys,items = [],[]
    tool = layout = None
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
        elif role in (KEY,COLUMN):
            if layout not in (None,role) or value in keys:
                return ""
            if role==KEY and len(keys)!=len(items):
                return ""
            layout = role
            keys.append(value)
        else:
            if layout==KEY and len(keys)!=len(items)+1:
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
            items.append(value)
    if not keys or len(keys)!=len(items):
        return ""
    body = "{"+",".join(compact(k)+":"+v for k,v in zip(keys,items,strict=True))+"}"
    if tool is None:
        return body
    return '{"name":'+compact(tool)+',"arguments":'+body+"}"
