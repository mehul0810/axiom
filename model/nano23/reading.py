"""Learn a small denotation lexicon from fact sheets and their exact answers.

The grammar binds subjects, values and output constraints. Candidate comparison
programs survive only when their results agree with all observed denotations.
No training texts or example answers are retained at prediction time.
"""
from collections import Counter
import json
import operator
import re

_NAME = r"[a-zA-Z][a-zA-Z0-9_-]{0,31}"
_INT = r"-?(?:0|[1-9][0-9]{0,8})"
_OPS = {"lt":operator.lt,"le":operator.le,"gt":operator.gt,"ge":operator.ge}
_RANKS = {"max":-1,"min":0,"penultimate":-2,"second":1}
_SEPARATOR = re.compile(r"(?:, *(?:and )?|; *(?:and )?|\. +| +and +)", re.I)
_LINK = re.compile(rf"({_NAME}) is ([a-z]+) than ({_NAME})",re.I)
_FACT = re.compile(rf"({_NAME})(?:(?: has| had| earned| got| scored| collected| received| owns| holds| recorded| is)? "
                   rf"| *[:=] *)({_INT})(?: ([a-z]+))?",re.I)
_QUERY = re.compile(r"[.?!] +(?=(?:please |who |which |what |how |count |list |give |output |return |show |"
                    r"name |find |rank |sort |select |provide |tell |write |does ))", re.I)
_END = re.compile(r"[.?] (?:(?:(?:reply|answer|respond) (?:only )?with |(?:return|output|give) )?"
                  r"(?:(?:only|just) )?(?:the |a |an )?(name|number|integer|names|answer|result|word|"
                  r"single name|single number)(?: only)?|no explanation)[.!]?$", re.I)
_LIST = re.compile(r"(?:[,.;]? +)(?:(?:return|output|give|respond with|reply with|use) (?:only )?)?"
                   r"(?:(?:them|the names) )?(?:as )?(?:a |an )?(?:compact )?"
                   r"(json (?:array|list)|comma-separated(?: list)?|comma separated|one (?:name )?per line|"
                   r"separated by commas(?: and spaces)?|separated by spaces|joined by commas|"
                   r"separated by pipes|without spaces, separated by commas)(?: only)?$",re.I)
_ORDER = re.compile(r"(?:[,;]? +)(?:in )?(alphabetical order|alphabetically|the order given|"
                    r"original order|input order|the order (?:listed|shown)|descending order|ascending order|"
                    r"from highest to lowest|from lowest to highest)$",re.I)
_ASK = r"(?:list|give(?: me)?|return|output|provide|write|select|show|name|find)"
_PEOPLE = r"(?:people|players|names|teams|students|participants|members|runners|items|entries|candidates)"
_SUBJECT = rf"(?:the )?(?:names of (?:the )?)?(?:all )?{_PEOPLE}"
_HAVE = r"(?:with|who (?:have|had|earned|scored|got|received)|having|that (?:have|had|received))"


def _sheets(text):
    source = _QUERY.split(text,1)[0]
    if len(source) == len(text):
        return
    query = text[len(source)+1:].strip()
    source = re.sub(r"^(?:scores|tallies|results|counts|records|data|facts|points)\s*:\s*", "", source,flags=re.I)
    entries = _SEPARATOR.split(source)
    if not 1 <= len(entries) <= 20:
        return
    links = [_LINK.fullmatch(v) for v in entries]
    if all(links):
        return "relations", [m.groups() for m in links], None, query
    if len(entries) < 2:
        return
    facts = []
    unit = None
    for v in entries:
        hit = _FACT.fullmatch(v)
        if not hit:
            return
        name, number, label = hit.groups()
        if label:
            if unit and unit != label.lower():
                return
            unit = label.lower()
        if any(k.casefold()==name.casefold() for k,_ in facts):
            return
        facts.append((name,int(number)))
    return "numbers", facts, unit, query


def _format(query):
    end = _END.search(query)
    if end:
        query = query[:end.start()]
    query = re.sub(r"^please ", "", query.lower().rstrip("?.!"))
    style = _LIST.search(query)
    if style:
        query = query[:style.start()]
    order = _ORDER.search(query)
    if order:
        query = query[:order.start()]
    suffix = end[1].lower() if end and end[1] else None
    return query, suffix, style[1] if style else None, order[1] if order else None


def _relation_options(links, superlative):
    # Train against chains with arbitrary, mixed orientations. A consistent
    # orientation must produce a connected total ranking, never a partial tie.
    adjectives = sorted({r.lower() for _,r,_ in links})
    if len(adjectives)>2:
        return
    keys = ["relation:"+superlative+":"+word for word in adjectives]
    nodes = {x for a,_,b in links for x in (a,b)}
    if len(nodes)!=len(links)+1 or len({n.casefold() for n in nodes})!=len(nodes):
        return
    for orientation in (False, True):
        flips = {r:(i==0) == orientation for i,r in enumerate(adjectives)}
        next_node = {}
        for a,r,b in links:
            if flips[r.lower()]:
                a,b = b,a
            next_node[a] = b
        roots = nodes - set(next_node.values())
        if len(roots)!=1 or len(next_node)!=len(links):
            continue
        first, = roots
        current = first
        visited = set()
        while current and current not in visited:
            visited.add(current)
            current = next_node.get(current)
        if current is None and visited==nodes:
            yield dict(zip(keys, ("invert" if flips[a] else "direct" for a in adjectives), strict=True)), first


def _strip_unit(spec, unit):
    if not unit:
        return spec
    spec = re.sub(rf" {re.escape(unit)} (or [a-z]+)$",r" \1",spec)
    return re.sub(rf" (?:{re.escape(unit)}|{re.escape(unit.removesuffix('s'))} count)$", "", spec)


def _render(selected, style, order):
    if order and order.startswith("alphabet"):
        selected = sorted(selected,key=lambda r:r[0].lower())
    elif order and order.startswith(("ascending","descending","from ")):
        if len(set(x[1] for x in selected))!=len(selected):
            return
        selected = sorted(selected,key=lambda r:r[1],reverse=order.startswith(("descending","from highest")))
    names = [n for n,_ in selected]
    if style and style.startswith("json"):
        return json.dumps(names,separators=(",",":"))
    if not names:
        return
    joiner = {"one per line":"\n", "one name per line":"\n", "separated by pipes":"|",
              "separated by spaces":" ", "separated by commas and spaces":", "}.get(style,",")
    return joiner.join(names)


def _candidates(text):
    if (not isinstance(text,str) or not 1 <= len(text) <= 2048 or not text.isascii()
            or any(not c.isprintable() and c not in "\n\t" for c in text)):
        return
    parsed = _sheets(" ".join(text.split()))
    if not parsed:
        return
    kind, facts, unit, command = parsed
    ask, suffix, style, order = _format(command)
    if len(ask)>220 or style and suffix and suffix not in ("answer","result","names"):
        return
    numeric = suffix and suffix.lower() in ("number","single number","integer")
    if kind=="relations":
        target = re.fullmatch(r"(?:who is|which (?:person|one) is) (?:the )?([a-z]+)",ask)
        if target and not (numeric or style or order):
            yield from _relation_options(facts,target[1])
        return
    name_only = suffix in ("name","word","single name")
    if not (numeric or name_only or order) and len(set(v for _,v in facts)) == len(facts):
        sorting = re.fullmatch(rf"(?:{_ASK}|sort|rank) (?:only |just )?{_SUBJECT} (?:in |by |from )?([a-z ]+)", ask)
        if sorting:
            term = sorting[1]
            if "score" in term and unit not in (None,"points"):
                return
            for direction in ("ascending","descending"):
                yield {"sort:"+term:direction}, _render(facts,style,direction)
    stats = re.fullmatch(r"(?:what is|give me|return|find) (?:the )?([a-z ]+)", ask)
    if stats and not (style or order or name_only or suffix == "names"):
        key = _strip_unit(stats[1],unit)
        values = [v for _,v in facts]
        for op,answer in (("sum",sum(values)),("range",max(values)-min(values)),
                          ("max",max(values)),("min",min(values))):
            yield {"summary:"+key:op}, str(answer)
    check = re.fullmatch(rf"does ({_NAME}) have (.+)", ask)
    count = re.fullmatch(rf"(?:count {_SUBJECT} {_HAVE}|how many {_PEOPLE} (?:have|had|earned|scored|got)) (.+)",ask)
    listing = re.fullmatch(rf"(?:{_ASK} (?:only |just )?{_SUBJECT} {_HAVE}|who (?:has|had|earned|scored|got)|"
                           rf"which {_PEOPLE} (?:have|had|scored|earned)) (.+)", ask)
    if count or listing or check:
        spec = _strip_unit(check[2] if check else (count or listing)[1], unit)
        bound = re.fullmatch(rf"([a-z ]+) ({_INT})", spec)
        tail = re.fullmatch(rf"({_INT}) (or [a-z]+)", spec)
        if bound or tail:
            if count and (style or order or suffix in ("name","names","word","single name")):
                return
            if listing and numeric:
                return
            phrase, limit = bound.groups() if bound else (tail[2],tail[1])
            for label, op in _OPS.items():
                if check:
                    if style or order or numeric or name_only or suffix=="names":
                        return
                    for person,value in facts:
                        if person.casefold()==check[1]:
                            yield {"limit:"+phrase:label}, "yes" if op(value,int(limit)) else "no"
                    continue
                chosen = [p for p in facts if op(p[1],int(limit))]
                if not count and len(chosen)!=1 and (name_only or
                                                      not style and ask.startswith("who ")):
                    continue
                answer = str(len(chosen)) if count else _render(chosen,style,order)
                if answer is not None:
                    yield {"limit:"+phrase:label}, answer
            return
    rank = re.fullmatch(rf"(?:who (?:has|had|got|earned|scored|received)|which (?:person|player|team|"
                        rf"student|one) (?:has|had|got|earned|scored)|{_ASK} (?:only |just )?(?:the )?name "
                        rf"(?:of the (?:person|player) )?with) (?:the )?([a-z ]+)", ask)
    if rank and not (numeric or style or order):
        spec = _strip_unit(rank[1],unit)
        if not unit or unit=="points":
            spec = spec.removesuffix(" score")
        ordered = sorted(facts,key=lambda p:p[1])
        for label, idx in _RANKS.items():
            name, val = ordered[idx]
            if label in ("second","penultimate") and len(set(v for _,v in ordered)) != len(ordered):
                continue
            if sum(v==val for _,v in ordered)==1:
                yield {"rank:"+spec:label}, name


def fit(rows):
    """Intersect all programs explaining a phrase. Discard ambiguous mappings."""
    possible = {}
    counts = Counter()
    for _, question, answer in rows:
        options = {}
        for program, output in _candidates(question):
            if output == answer:
                for term,label in program.items():
                    options.setdefault(term,set()).add(label)
        if not options:
            raise ValueError("No program matches the supplied answer")
        for term, labels in options.items():
            possible.setdefault(term, set(labels)).intersection_update(labels)
            if not possible[term]:
                raise ValueError("Conflicting supervision")
            counts[term] += 1
    return {term:next(iter(labels)) for term,labels in sorted(possible.items())
            if len(labels)==1 and counts[term]>=2}


def predict(state, text):
    answers = {answer for program,answer in _candidates(text)
               if all(state.get(key)==value for key,value in program.items())}
    if len(answers)==1:
        return answers.pop()
