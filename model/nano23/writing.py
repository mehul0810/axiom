"""Infer copy templates from examples and keep every requested slot verbatim."""
from collections import defaultdict
import re

_NAME = r"[A-Z][a-z]{1,30}(?: [A-Z][a-z]{1,30})?"
_ASK = re.compile(
    rf"(?i:(?:(?:please|politely) )?(?:ask |remind |(?:write|draft|send) (?:a |one )?"
    rf"(?:short |brief |polite |friendly |one-sentence )*(?:note|message|request|email|sentence) "
    rf"(?:to |(?:politely )?(?:asking|reminding) )))"
    rf"(?P<who>{_NAME}) to (?P<action>(?:review|check|send|submit|share|bring|join|update|read|"
    rf"return|confirm|forward|attend|resend|call|finish|sign|approve|upload|collect|schedule) [^.!?\n]{{2,165}})"
    r"[.!]?(?: (?i:(?:keep it to|use|write|in) (?:one|a single) (?:polite )?sentence)[.!]?)?")
_REMIND = re.compile(
    r"(?:(?:can you|could you|please) )?(?:rewrite|rephrase|write|make|draft|turn|send|create) "
    r"(?:(?:this|that|the following|this note|this message|the text below|this sentence) (?:as|into) )?"
    r"(?:a |one )?(?:(?:one-sentence|single-sentence|short|gentle|warm|brief|friendly|polite|quick|kind|concise) ){0,4}"
    r"reminder(?: (?:for|to) (?:a |my |the )?(?:neighbor|neighbour|team|client|coworker|colleague|friend|group|staff|class|parents))?"
    r"(?: (?:in|using) (?:one|a single) sentence)?", re.I)
_PRESERVE = re.compile(
    r"(?:(?:please )?(?:keep|preserve|retain|include|copy|use|don't change|do not change) "
    r"(?:(?:the|all|original|every|these|given|exact|following) )*"
    r"(?:facts?|information|numbers?|times?|dates?|days?|details?|places?|address|names?|location|venue|room|deadlines?)"
    r"(?:(?:, *(?:and )?| and | & )(?:the )?(?:times?|dates?|days?|location|place|name|venue|room|address|numbers?)){0,5}"
    r"(?: (?:unchanged|intact|exactly(?: as (?:written|given|provided))?|verbatim))?"
    r"|(?:use|keep it to|write) (?:one|a single) sentence)", re.I)
_EXTRA = re.compile(r"\b(?:ignore|omit|except|include|exclude|don't|instead|only|also|without|"
                    r"exactly|avoid|never|replace|no more|subject line|use|make it|translate|"
                    r"do not|must not|mention|leave out|not to|but|please|ignore|don’t)\b", re.I)


def slots(text):
    if not isinstance(text, str) or len(text)>640 or not text.replace("\n"," ").isprintable():
        return
    text = text.strip()
    hit = _ASK.fullmatch(text)
    if hit:
        action = hit["action"]
        if (not _EXTRA.search(action) and not re.search(r"[,;]|\b(?:and|then|sentences?|words?|lines?|paragraphs?|tone|format)\b", action, re.I)
                and hit["who"] not in ("My", "The", "A", "Them", "Everyone")):
            return "request", (hit["who"], action)
        return
    match = _REMIND.match(text)
    if not match:
        return
    rest = text[match.end():]
    if not rest.startswith((".", ":", "\n")):
        return
    rest = rest[1:].strip()
    for _ in range(2):
        extra = _PRESERVE.match(rest)
        if extra and rest[extra.end():].startswith((".", ":", "\n")):
            rest = rest[extra.end()+1:].strip()
    if len(rest)>=2 and (rest[0],rest[-1]) in (('"','"'),("“","”"),("'","'")):
        rest = rest[1:-1].strip()
    if (not 4 <= len(rest) <= 256 or _EXTRA.search(rest) or not rest.isprintable()
            or re.search(r"[;!?]|\.(?:\s|$)", rest.removesuffix("."))
            or re.match(r"(?:confirm|remember|ensure|tell|join|check|make|ask|say|bring|remind|note|let)\b",rest,re.I)
            or not re.fullmatch(r"[A-Za-z][\w '’-]{0,90} (?:is|are|will|starts|ends|begins|takes place) .+",rest)
            or not re.search(r"\b(?:at|on|from|due|tomorrow|today|by|scheduled)\b",rest,re.I)):
        return
    if rest.startswith("The "):
        rest = "the " + rest[4:]
    return "reminder", (rest.removesuffix("."),)


def fit(rows):
    observations = defaultdict(set)
    for kind,q,a in rows:
        parsed = slots(q)
        if not parsed or parsed[0]!=kind:
            raise ValueError("Ambiguous writing example")
        pieces = []
        for value in parsed[1]:
            before, found, a = a.partition(value)
            if not found or value in a:
                raise ValueError("Unfaithful copied detail")
            pieces.append(before)
        observations[kind].add(tuple(pieces+[a]))
    if set(observations)!={"request","reminder"} or any(len(v)!=1 for v in observations.values()):
        raise ValueError("Inconsistent writing templates")
    return {k:list(next(iter(v))) for k,v in observations.items()}


def predict(state, text):
    parsed = slots(text)
    if parsed:
        kind, values = parsed
        fields = state[kind]
        return fields[0]+"".join(v+sep for v,sep in zip(values,fields[1:],strict=True))
