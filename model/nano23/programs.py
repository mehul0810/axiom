"""Learn typed actions from aligned Python and English, then cover a whole request.

No caller text becomes an expression. Only validated names and type declarations
are copied. Different possible readings must agree on the rendered program.
"""
import builtins
from collections import defaultdict
import re

from model.nano20 import programs as ops
from model.nano21 import coding
from model.nano22 import phrases

# Preserve binding order, comparison boundaries, negation and quantifiers.
# Canonical forms describe the language, not the operation labels.
_WORD = {
    **ops._FORMS,
    **{v:"keep" for v in ("retain","select")},
    **{v:"remove" for v in ("discard","drop","delete")},
    **{v:"text" for v in ("string","str")},
    **{v:"values" for v in ("list","array")},
    "trims":"trim", "strips":"strip", "stripped":"strip", "trimming":"trim",
    "turns":"turn", "keeps":"keep", "sums":"sum", "retains":"retain",
    "incrementing":"increment", "decrementing":"decrement",
    "uppercase":"uppercase", "uppercases":"uppercase", "lowercases":"lowercase",
    "deduplicates":"deduplicate", "counts":"count", "selects":"select",
    "negates":"negate", "applies":"apply", "takes":"take", "sorted":"sort",
    "results":"values", "result":"it", "value":"it", "input":"it",
    "them":"values", "blanks":"spaces",
}
_JOIN = re.compile(r"(?:[,.;]\s*)?\b(?:and then|then|after that|next|finally|followed by|and finally)\b,?\s*|[,.;]\s*",re.I)
_TYP = {"list[int]":"list","list":"list","int":"int","str":"str","bool":"bool"}
_CLOSING = re.compile(r"(?:[.,;] | and )(?:return|output|give) (?:the |a )?(?:final |resulting |new )?"
                      r"(result|value|list|string|text|integer|number|answer|it)\Z", re.I)
_ARTICLES = {"a","an","the","please","resulting","remaining"}
_FILTERS = {"evens","odds","positives","negatives","nonnegative","nonpositive",
            "nonzero","above","below","at_least","at_most"}


def _key(clause):
    s = clause.lower().strip()
    s = re.sub(r"\bstrips? whitespace\b","trim whitespace",s)
    s = re.sub(r"\b(?:trims?|strips?) (?:it|the (?:string|text))\b","trim whitespace",s)
    s = re.sub(r"\b(?:trims?|strips?) whitespace from both ends of (?:the )?(?:it|string|text)\b","trim whitespace",s)
    s = re.sub(r"\b(?:it|its) (plus|minus) (1|one|@)$",
               lambda m: ("add " if m[1]=="plus" else "subtract ")+m[2],s)
    s = re.sub(r"\b((?:upper|lower))[- ]case\b",r"\1case",s)
    s = re.sub(r"\bwhite[- ]space\b","whitespace",s)
    s = re.sub(r"\bnon[- ](negative|positive|zero|letters|digits)\b",r"non\1",s)
    s = re.sub(r"\bfilter(?:s|ing)? out\b","remove",s)
    s = re.sub(r"\b(?:leading and trailing|surrounding) whitespace\b","whitespace from both ends",s)
    s = re.sub(r"\b(?:trims?|strips?|removes?) whitespace (?:at|on|from) both ends\b","trim whitespace",s)
    s = re.sub(r"\b(?:keep|retain|select|remove|drop|discard|delete)s? (?:only |all )?",lambda m:m[0].split()[0]+" ",s)
    s = re.sub(r"\b(?:the |its )?(?:final |intermediate |computed )?result\b","it",s)
    s = re.sub(r"\b(?:increasing|decreasing) order\b",lambda m:"ascending" if m[0][0]=="i" else "descending",s)
    words = []
    for word in s.split():
        if word in _ARTICLES:
            continue
        canonical = _WORD.get(word,word)
        words.append(_WORD.get(canonical,canonical))
    if words and words[0] in ("return","compute","output","give","get","calculate"):
        words.pop(0)
    if words and words[-1]=="it" and words[0] in (
            "trim","strip","reverse","square","cube","double","triple","increment","decrement",
            "lowercase","uppercase","negate","sort","deduplicate"):
        words.pop()
    if words in (["sum"],["count"],["sum","it"],["count","it"]):
        words = [words[0],"values"]
    if words in (["remove","duplicates"],["deduplicate"]):
        words = ["deduplicate","in","order"]
    if words == ["sort"]:
        words.append("ascending")
    if words == ["trim"] or words == ["strip"]:
        words = ["trim","whitespace"]
    if words[:1] == ["keep"] and words[1:2] in (["evens"],["odds"],["positives"],["negatives"]):
        words[1:] = [words[1][:-1],"values"] + words[2:]
    return " ".join(words)


def _parse(text):
    if (not isinstance(text,str) or len(text)>2048 or not text.isascii()
            or any(c in text for c in ("#","$","@","\x00")) or ops._EXAMPLE.search(text)):
        return
    request = coding._request(text)
    if not request:
        return
    match, names, hints, body, tests = request
    bindings = [match["name"], *names]
    if (tests or len(names)>2 or len(set(bindings))!=len(bindings)
            or any(n in vars(builtins) or n.startswith("_") for n in bindings)
            or any(h and h not in _TYP for h in hints)):
        return
    hints = [_TYP.get(h) for h in hints]
    body = body.lstrip("? ")
    closing = _CLOSING.search(body)
    if closing:
        expected = {"list":"list", "string":"str", "text":"str",
                    "integer":"int", "number":"int"}.get(closing[1].lower())
        if expected and hints[-1] and hints[-1]!=expected:
            return
        hints[-1] = expected or hints[-1]
        body = body[:closing.start()]
    prefix, comma, rest = body.partition(", ")
    if comma and prefix.lower().startswith("starting with "):
        if prefix[14:]!=names[0]:
            return
        body = rest
    elif comma and prefix.lower().startswith("given "):
        types = prefix[6:].split(" and ")
        if len(types)!=len(names):
            return
        for i, decl in enumerate(types):
            typ = decl.removeprefix(names[i] + " of type ")
            if typ == decl:
                kind = ops._GIVEN.get(decl.lower())
            else:
                kind = _TYP.get(typ)
            if not kind or (hints[i] and hints[i]!=kind):
                return
            hints[i] = kind
        body = rest
    if len(names)==2:
        body = re.sub(rf"\b{re.escape(names[1])}\b","@",body)
    # A later, explicit reference to the original input may reset the pipeline.
    # Do not silently reinterpret that as a reference to the latest result.
    parts = [p.strip() for p in _JOIN.split(body)]
    if not 1<=len(parts)<=4 or any(not p for p in parts):
        return
    later = parts[1:] + re.split(" and ",parts[0],maxsplit=1,flags=re.I)[1:]
    if any(re.search(rf"\b(?:input|{re.escape(names[0])})\b",p,re.I) for p in later):
        return
    if names[0] not in ("value","text","input","result","values","numbers","items","data"):
        parts[0] = re.sub(rf"\b{re.escape(names[0])}\b","$",parts[0])
    return match[0], names, hints, parts


def fit(rows):
    """Learn action alternatives from the supervised AST, with no labels in prompts."""
    vocabulary = defaultdict(set)
    for _, q, answer in rows:
        request = _parse(q)
        if not request:
            raise ValueError("Invalid program request")
        sig, names, hints, parts = request
        if not coding.valid(answer, f"def {sig}:"):
            raise ValueError("Untrusted program target")
        options = list(phrases._operations(answer,names))
        matches = [chain for chain in phrases._chains(options,names,hints)
                   if ops.render(chain,sig,names)==answer]
        if len(matches)!=1 or len(parts)!=len(options):
            raise ValueError("Ambiguous program target")
        for part, action in zip(parts,matches[0],strict=True):
            key = _key(part.replace("$","it"))
            if not key:
                raise ValueError("Missing action")
            vocabulary[key].add(action)
    if not vocabulary:
        raise ValueError("No program supervision")
    return {key:sorted(actions) for key,actions in sorted(vocabulary.items())}


def _nominal(part):
    """Unwind nested noun phrases from the innermost value to the final action."""
    part = re.sub(r"^(?:returns?|output|compute|find) (?:the )?", "", part.lower())
    part = re.sub(r"^(?:a )?(?:new )?list of ", "", part)
    part = re.sub(r" (?:in|from|of) (?:\$|the (?:list|input list))$", "", part)
    pending = []
    while len(pending)<3:
        head = re.match(r"^(sum|count|number|squares|cubes|absolute values) of (?:the )?",part)
        if not head:
            break
        noun = head[1]
        pending.append("count the values" if noun in ("count","number") else
                       "sum the values" if noun=="sum" else
                       "take absolute values" if noun=="absolute values" else "compute their "+noun)
        part = part[head.end():]
    if part.startswith(("distinct ", "unique ")):
        part = part.split(" ",1)[1]
        pending.append("deduplicate in order")
    if re.fullmatch(r"(?:all )?(?:even|odd|positive|negative|nonnegative|nonpositive|nonzero) (?:numbers|values|integers|elements|items)", part):
        pending.append("keep "+part.removeprefix("all "))
    elif part not in ("$", "values","numbers","integers","elements","items","the values"):
        return
    if pending:
        return tuple(reversed(pending))


def _options(vocab,part):
    key = _key(part.replace("$","it"))
    if key in vocab:
        return [vocab[key]]
    if part.lower().count(" and ") in (1,2,3):
        pieces = re.split(" and ",part,flags=re.I)
        terms = [vocab.get(_key(s.replace("$","it"))) for s in pieces]
        # Two filters joined only by "and" could mean a union or a pipeline.
        if all(terms) and sum(not _FILTERS.isdisjoint(t) for t in terms)<=1:
            return terms
    chain = _nominal(part)
    if chain:
        return [vocab.get(_key(s),()) for s in chain]
    return [()]


def predict(state, text):
    try:
        request = _parse(text)
    except coding._PARSE_ERRORS:
        return
    if not request:
        return
    sig, names, hints, parts = request
    choices = [group for part in parts for group in _options(state,part)]
    if not 1<=len(choices)<=4:
        return
    answers = {ops.render(chain,sig,names) for chain in phrases._chains(choices,names,hints)}
    if len(answers)==1:
        answer = answers.pop()
        if coding.valid(answer, f"def {sig}:"):
            return answer
