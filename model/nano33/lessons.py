"""Content-independent instructions, paired reading labels and prompt-only rehearsal."""
from itertools import product
from random import Random
import re

from model.nano11.sources import normal
from model.nano32 import prepare as previous, language
from . import narratives

SEED = 3301
INSTRUCTIONS = (
    "Reply with just one word from the text.",
    "I want a single word, exactly as written.",
    "Please copy the answer without any explanation.",
    "Give one word only.",
    "Use only the relevant word from the passage.",
    "Answer with one word, nothing else.",
    "Pick out the word that answers this.",
    "Find the answer in the story and copy just that word.",
    "Send me only the answer, in a single word.",
    "Your entire response should be one word.",
    "Return exactly one word from the account.",
    "Extract the answer as a single word.",
    "What is the answer? Use one word.",
    "Please respond with the matching word alone.",
    "One word, please.",
    "Write only the word you found in the paragraph.",
)
FRAMES = (
    "{p}\n\n{q}\n{i}", "{i}\n\n{p}\n{q}", "Text: {p}\n\n{i}\nQuestion: {q}",
    "Read this short account.\n{p}\n\n{q} {i}", "{p}\n{i} {q}", "{p}\n{q}\n\n{i}",
    "{q}\n\n{p}\n{i}", "{i}\n{q}\n\n{p}", "Question: {q}\n{i}\nText: {p}",
    "Here is my question. {q}\n\n{p}\n\n{i}", "{q} {i}\n{p}", "{q}\n{i}\n\n{p}",
)
DEV = (
    "{p}\n\nHere's what I need to know. {q}\nQuote one word as your reply.",
    "{q}\n\nThe information is here.\n{p}\n\nAnswer using a word you see here.",
)


def inherited():
    """Reconstitute the two questions from each previously admitted training contrast."""
    data = previous.prior.prior.prior.read()
    rows = list(previous.passages(data["train_language"]))
    pattern = re.compile(re.escape(language.FORMS[0]).replace(r"\{p\}",r"(?P<p>.+)")
                         .replace(r"\{q\}",r"(?P<q>.+)"))
    if len(rows)!=3072:
        raise ValueError("Expected the original 384 passage contrasts")
    for i in range(0,len(rows),8):
        for j in (0,4):
            _,prompt,answer = rows[i+j]
            match = pattern.fullmatch(prompt)
            yield match["p"],match["q"],answer.strip(),rows[i+4-j][2].strip()


def verify_pair(x,y):
    p,q,a,b = x
    t,u,c,d = y
    if ((a,b)!=(d,c) or a.casefold()==b.casefold() or (p==t)==(q==u)
            or not all(word.isalpha() for word in (a,b))):
        raise ValueError("Broken contrast")
    for text,question,_,_ in (x,y):
        for word in (a,b):
            pattern = r"\b"+re.escape(word)+r"\b"
            if (len(re.findall(pattern,text,re.I))!=1 or word not in text
                    or re.search(pattern,question,re.I)):
                raise ValueError("Ambiguous or exposed mention")
    if p!=t:
        swapped = re.sub(r"\b(?:"+a+"|"+b+r")\b",lambda m: b if m[0]==a else a,p)
        if swapped!=t:
            raise ValueError("More than the evidence changed")


def contrasts(development=False):
    rng = Random(SEED)
    groups = [("dev",narratives.development())] if development else [
        ("authored",narratives.training()),("passages",list(inherited()))]
    for kind,rows in groups:
        for x,y in zip(rows[::2],rows[1::2],strict=True):
            verify_pair(x,y)
            if development:
                templates = DEV
            else:
                # Each group has the same two questions in both orders. Select instructions
                # independently of the role, position and intervention.
                frames = [*rng.sample(FRAMES[:6],2),*rng.sample(FRAMES[6:],2)]
                instructions = rng.sample(INSTRUCTIONS,4)
                templates = [f.replace("{i}",s) for f,s in zip(frames,instructions,strict=True)]
            for j in range(len(templates)//2):
                yield [(kind,fmt.format(p=p,q=q),a,b) for p,q,a,b in (x,y)
                       for fmt in (templates[j],templates[j+len(templates)//2])]


def logic():
    """Create ordering and entailment prompts with all positions and truth values balanced."""
    rng = Random(3321)
    names = "Jane Phil Dawn Lily May Ben Kay Ray Tom Will Vera Toby Chris Adam Rose Flora".split()
    colors = "gold red green blue yellow purple black silver".split()
    for before,reverse,first in product((False,True),repeat=3):
        for _ in range(96):
            a,b,c,d = rng.sample(names,4)
            left,right = (a,c) if first else (c,a)
            facts = [f"{a} finished before {b}.",f"{c} finished after {b}.",f"{d} finished last."]
            rng.shuffle(facts)
            query = f"Did {left} finish {'before' if before else 'after'} {right}?"
            yield " ".join([*facts,query,"Reply yes or no."])
            mark,other = rng.sample(colors,2)
            rule = f"All {mark} tags have a star. No {other} tag has a star."
            claim = f"The tag {'bears a star' if reverse else 'has no star'}."
            prompt = f"{a} has a {mark if first else other} tag. {rule} Is this true? {claim} Reply true or false."
            yield prompt


def rehearsal():
    # The prior curriculum was screened against program and benchmark reserves.
    # No old answer is used here, even for coding or arithmetic.
    seen = set()
    positives = {normal(q) for k,q,_ in previous.prior.rows() if k=="evidence"}
    positives.update(normal(q) for k,q,_ in previous.prior.prior.training() if k=="reading")
    for k,q,_ in previous.rows():
        if k in ("prior","extra","code") and normal(q) not in positives:
            seen.add(normal(q))
            yield "prior",q,None,None
    for q in logic():
        if normal(q) not in seen:
            seen.add(normal(q))
            yield "logic",q,None,None
    rng = Random(3330)
    other = ("Explain your reasoning in a sentence.","Return the answer as JSON with key result.",
             "Quote the whole sentence that supports your answer.",
             "Write a sentence that explains how you know.")
    for p,q,a,b in narratives.training()[::4]:
        prompt = rng.choice(FRAMES).format(p=p,q=q,i=rng.choice(other))
        if normal(prompt) not in seen:
            seen.add(normal(prompt))
            yield "format",prompt,None,None
