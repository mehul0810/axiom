"""Counterfactual typed records with one schema and a separately displayed row."""
import json
import random

from model.nano12.spans import WORD
from . import structured, values as v


def records(seed):
    rng = random.Random(seed)
    pick = rng.choice
    for i in range(100_000):
        fields = rng.sample(structured.KEYS,pick((1,1,2,2,2,3,4)))
        tool = pick(structured.VERBS)+"_"+pick(structured.NOUNS) if i%2 else None
        data = {key:structured.value(rng,key) for key in fields}
        if tool:
            intro = pick(("Prepare a JSON call to @ with name and arguments.",
                          "Tool @. Reply with its name and arguments in JSON only.",
                          'Give the JSON object {"name":"@","arguments":{...}} for this row.',
                          "Use @ for this request. Output JSON with name and arguments."))
        else:
            intro = pick(("Respond with just the JSON object.","Return one JSON record.",
                          "Convert this row to JSON.", "Give me the result in JSON."))
        schema = pick(("Keys","Column names","Fields","Use these keys","Schema","Parameters"))
        lead = pick(("Corresponding values","Values in order","One row","Data","Values","Row"))
        sep = pick((", "," | ","; ","\t"))
        nl = pick(("\n","  ",". "))
        quote = pick(("'",'"'))
        show_types = rng.getrandbits(1)
        header_first = rng.getrandbits(1)
        ask_first = rng.getrandbits(1)

        def render():
            pieces = []
            def emit(text,role=v.SKIP):
                pieces.append((text,role))

            def ask():
                before,_,after = intro.partition("@")
                emit(before)
                if tool:
                    emit(tool,v.TOOL)
                    emit(after)

            if ask_first:
                ask()
                emit("\n")
            for header in (header_first,not header_first):
                if header!=header_first:
                    emit(nl)
                emit((schema if header else lead)+": ")
                for j,(k,value) in enumerate(data.items()):
                    if j:
                        emit(sep)
                    edge,text,role = structured.token(value,quote)
                    if header:
                        emit(k,v.COLUMN)
                        if show_types:
                            kind = {v.TRUE:"boolean",v.FALSE:"boolean",v.NULL:"null",
                                    v.NUMBER:"number",v.TEXT:"string"}[role]
                            emit(" ("+kind+")")
                    else:
                        emit(edge)
                        emit(text,role)
                        emit(edge)
            if not ask_first:
                emit("\n")
                ask()
            q = "".join(text for text,_ in pieces)
            words = list(WORD.finditer(q))
            tags = [[0,0] for _ in words]
            starts = {m.start():j for j,m in enumerate(words)}
            stops = {m.end():j for j,m in enumerate(words)}
            pos = 0
            for text,role in pieces:
                if role:
                    start = starts[pos]
                    tags[start] = [role,stops[pos+len(text)]-start]
                pos += len(text)
            expected = v.compact(dict(name=tool,arguments=data) if tool else data)
            if v.decode(q,words,tags)!=expected or v.compact(json.loads(expected))!=expected:
                raise ValueError("Schema and data do not align")
            return "columns",q,expected,tags

        first = render()
        key = pick(fields)
        for _ in range(64):
            new = structured.value(rng,key)
            # Vary a single cell without changing the schema.
            if type(new)==type(data[key]) and new!=data[key]:
                data[key] = new
                yield first,render()
                break
