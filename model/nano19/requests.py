"""Normalize supported variations before asking the bounded readers to decide."""
import ast
import re
from . import composer,sequences,trace

_FINISH = re.compile(r"(?:how many (?:\w+ )?(?:are (?:there|left)|remain)(?: now)?|"
                     r"what (?:is|'s) (?:the )?(?:final )?(?:total|result|number|value|answer))\??"
                     r"(?: (?:give|reply|return|answer|respond)(?: with)?(?: only)?(?: a| an| the)?"
                     r"(?: final)? (?:number|integer|answer)(?: only)?\.?)?$")


def arithmetic(text):
    simple = sequences.read(text)
    if simple:
        return simple[-1]
    if len(text)>500 or re.search(r"[^\w\s,.;?!'-]|\d[.,]\d",text):
        return
    s = " ".join(text.casefold().split())
    s = re.sub(r"^(?:please |i |you |we |a number |the (?:number|value|counter) )","",s)
    s = re.sub(r"^starts? (?:at|with) ","start with ",s)
    s = re.sub(r"\b(?:once more|again)\b","repeat",s)  # Reject implicit repeated steps.
    s = re.sub(r"\b(?:the answer|the result|this value|that number|the new number)\b","it",s)
    s = re.sub(r"\b(?:and )?(?:lastly|afterwards|afterward|subsequently)\b","then",s)
    s = re.sub(r"\b(?:next|then|finally) (?:we |i |you )", "then ",s)
    s = re.sub(r"\b(?:increase|decrease|multiply|divide) it by\b",lambda m:m[0].replace(" it",""),s)
    s = re.sub(r"\b(?:what (?:is it|do you get)|what's left|where do you end up)\?", "What is the result?",s)
    s = re.sub(r"\b(?:reply|answer|return|give|respond)(?: with)?(?: only)? (?:an? |the )?"
               r"(?:single |final )?(?:integer|number|answer)(?: only)?[.]?$","Answer only.",s)
    simple = sequences.read(s)
    if simple:
        return simple[-1]
    # Accept only a single owner and a single counted unit. Every clause
    # must be consumed. Ambiguous pronouns, transfers and rates defer.
    s = " ".join(text.casefold().split())
    match = re.match(r"(?P<owner>[a-z]+|(?:a|the) [a-z]+) (?:has|had|starts? with|holds|contains) "
                     r"(?P<n>\d{1,5}) (?P<unit>[a-z]+)[.,;] ",s)
    if not match:
        return
    owner,n,unit = match.groups()
    end = _FINISH.search(s)
    if not end or end.start()<=match.end():
        return
    if end[0].startswith("how many ") and not re.match(
            rf"how many (?:{unit} )?(?:are|remain)\b",end[0]):
        return
    chunks = re.split(r"[.,;]|\b(?:then|and|next|finally)\b",s[match.end():end.start()])
    plan = ["start with "+n]
    pronoun = None
    for chunk in chunks:
        clause = chunk.strip()
        if not clause:
            continue
        subject = re.match(r"^(she|he|it|they) ",clause)
        if subject:
            if pronoun and pronoun!=subject[1]:
                return
            pronoun = subject[1]
        clause = re.sub(rf"^(?:{owner}|she|he|it|they) ","",clause)
        delta = re.fullmatch(rf"(gets?|gains?|buys?|adds?|receives?|finds?|loses?|sells?|uses?|"
                             rf"removes?|gives away|spends?) (\d{{1,5}})(?: more)?(?: {unit})?",clause)
        scale = re.fullmatch(rf"(double|triple|halve)s? (?:it|the (?:total|amount|number of {unit}))",clause)
        if delta:
            inc = delta[1].startswith(("get","gain","buy","add","receive","find"))
            plan.append(("add " if inc else "subtract ")+delta[2])
        elif scale:
            plan.append(scale[1]+" it")
        else:
            return
    record = sequences.read(", ".join(plan))
    if record and int(record[-1])>=0:
        return record[-1]


def function_text(text):
    # Keep the signature and constraints intact. Never remove examples.
    text = re.sub(r"^\s*(?:please )?(?:write|provide|return|complete|implement)"
                  r"(?: only)?(?: the| this| a)?(?: complete)?(?: python)?"
                  r"(?: function| implementation| code)?(?: with (?:the )?signature)?[.:]?\s+(?=def\s+\w+\s*\()", "",text,flags=re.I)
    text = re.sub(r"^(?:implement|write) in python\s*:\s*","Implement ",text,flags=re.I)
    header = composer._HEADER.search(text)
    if not header:
        return text
    prefix = text[:header.end()]
    desc,sep,examples = text[header.end():].partition("\n")
    desc = re.sub(r"\b(strip|trim|convert|remove|sort|keep|reverse|add|subtract|double)s\b",
                  r"\1",desc,flags=re.I)
    desc = re.sub(r"\b(?:strip|trim) whitespace (?:from|on) both ends\b","trim whitespace",desc,flags=re.I)
    desc = re.sub(r"\bremove duplicate (?:items|integers|entries|values|elements)\b",
                  "deduplicate in order",desc,flags=re.I)
    ending = re.search(r"[.] +return (the result|a list|a string|an integer|a boolean)\.?\s*$",desc,re.I)
    if ending:
        hint = {"a list":"list","a string":"str","an integer":"int","a boolean":"bool"}.get(ending[1].lower())
        if hint:
            if header["out"] and header["out"].split("[")[0]!=hint:
                return ""
            if not header["out"]:
                prefix+=" -> "+hint
        desc = desc[:ending.start()]
    return prefix+desc+sep+examples


def nested(text):
    """Trace a bounded chain of explicit calls. Never invoke supplied functions."""
    head = re.match(r"what (?:does|will) (?:this|the following) (?:python )?(?:code|program|snippet) print\?\s+",
                    text.strip(),re.I)
    if not head or len(text)>1800:
        return
    source = text.strip()[head.end():]
    try:
        tree = ast.parse(source)
        if len(tree.body)!=3 or sum(1 for _ in ast.walk(tree))>180:
            return
        first,second,last = tree.body
        if any(not isinstance(fn,ast.FunctionDef) or fn.decorator_list or len(fn.body)!=1
               or not isinstance(fn.body[0],ast.Return) for fn in (first,second)):
            return
        names = {first.name,second.name}
        if len(names)!=2 or "print" in names or not isinstance(last,ast.Expr):
            return
        definitions = {}
        for fn in (first,second):
            # The contrast reader simplifies conditionals by equality. In
            # Python True == 1, but their printed answers differ.
            if any(isinstance(n,ast.Constant) and type(n.value) is bool for n in ast.walk(fn)):
                return
            name,arity,expr = trace._definition(ast.get_source_segment(source,fn),names)
            definitions[name] = arity,expr
        call = last.value
        if not (isinstance(call,ast.Call) and isinstance(call.func,ast.Name) and call.func.id=="print"
                and len(call.args)==1 and not call.keywords):
            return
        seen = []
        def read(node):
            if not isinstance(node,ast.Call):
                return trace._integer(ast.literal_eval(node))
            if (node.keywords or not isinstance(node.func,ast.Name) or node.func.id not in names
                    or len(seen)>=8):
                raise trace.Unsupported
            seen.append(node.func.id)
            arity,expr = definitions[node.func.id]
            if len(node.args)!=arity:
                raise trace.Unsupported
            return trace.value(expr,[read(v) for v in node.args])
        answer = read(call.args[0])
        if set(seen)==names and type(answer) in (int,bool):
            return str(answer)
    except (TypeError,ValueError,SyntaxError,ArithmeticError,RecursionError,IndexError):
        return
