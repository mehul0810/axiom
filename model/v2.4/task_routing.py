"""Classify requests for generated help without reading stored facts."""
import re

_POLITE = re.compile(r"^(?:please\s+|(?:can|could|would|will) you(?: please)?\s+)")
_ACTION = r"suggest|recommend|brainstorm|help (?:me|us)\s+(?:plan|pick|choose|decide|organize|think|figure out|come up with|prepare)"
_CHOICE = (r"do|start|begin|approach|choose|pick|plan|make|prepare|organize|get started|"
           r"try|bring|pack|draw|paint|write|cook|read|play|practice|use|say|focus on")
_REQUEST = re.compile(
    rf"^(?:{_ACTION})\b"
    rf"|^(?:what|how) (?:can|could|should) (?:i|we) (?:{_CHOICE})\b"
    r"|^(?:any|some) (?:ideas|suggestions|tips|options)\b"
    r"|^(?:what (?:would you|do you) (?:suggest|recommend)|where (?:should|could) (?:i|we) start)\b"
)
_PREFACE = re.compile(r"^(?:(?:actually|instead|also|but|sorry)[, ]+)+")
_REPAIR = re.compile(r"^(?:what (?:if|about)\b|(?:i|we) (?:only have|would rather|would prefer|need|could use|can't|cannot|don't have)\b"
    r"|(?:make|keep|adapt|revise|shorten|expand|change|simplify) (?:it|that|this|the (?:plan|draft|idea|suggestion|list|answer))\b"
    r"|(?:something|anything) (?:simpler|cheaper|quicker|shorter|longer|easier)\b)")
# A sentence containing a question is not automatically a premise for a future task.
_PREMISE = re.compile(r"^(?:i|we)(?: am| are|'m|'re)? (?:planning|trying|hoping|looking|getting ready)\b"
                      r"|^(?:i|we) (?:want|need|would like|just started|just finished)\b")
_OPENING = re.compile(r"^(?:(?:can|could|may|should) (?:i|we) (?:ask|talk|chat)|(?:do|would) you (?:want|like) to hear|mind if i ask)\b")
_REFERENTIAL_CHOICE = re.compile(r"\b(?:another (?:one|idea|option)|a (?:simpler|cheaper|quicker|shorter|longer|easier) (?:one|idea|option))\b")

def classify(text, active_task=False):
    """Return the intended kind of generated help, or None for legacy routing."""
    normalized = ' '.join(text.casefold().replace('’', "'").split())
    follow_up = _POLITE.sub('', _PREFACE.sub('', _POLITE.sub('', normalized, count=1), count=1), count=1)
    if re.match(r"^(?:and )?what about (?:my|our)\b",follow_up):
        return None
    if active_task and _REPAIR.search(follow_up):
        return 'follow-up'
    # Check a request at a sentence boundary so inline time, budget and other
    # constraints can accompany the question. Generation still receives the full turn.
    segments=re.split(r'(?<=[.!?])\s+', normalized)
    questions=[segment for segment in segments if segment.endswith('?')]
    for segment in (questions[-1:] or segments):
        core = _POLITE.sub('', segment, count=1)
        if _REQUEST.search(core):
            if active_task and _REFERENTIAL_CHOICE.search(core):
                return 'follow-up'
            return 'request'
    if _OPENING.search(normalized):
        return 'opening'
    if '?' not in normalized and _PREMISE.search(normalized):
        return 'premise'
    return None
