"""Normalize supported variations before asking the bounded readers to decide."""
import re
from . import sequences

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
                  r"(?: function| implementation| code)?[.:]?\s+(?=def\s+\w+\s*\()", "",text,flags=re.I)
    return re.sub(r"^(?:implement|write) in python\s*:\s*","Implement ",text,flags=re.I)
