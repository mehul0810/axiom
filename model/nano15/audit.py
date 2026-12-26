"""Recheck the final corpus against every protected split without printing prompts."""
from collections import Counter
import json
import re

from model.nano11.sources import normal
from model.nano.tokenizer import Tokenizer
from . import prepare,development


def skeleton(q):
    # This detects a limited class of template reuse, not semantic equivalence.
    text = re.sub(r"\b[A-Z][a-z]+\b","@"," ".join(q.split()))
    return re.sub("[0-9]+","#",text).casefold()


def audit():
    screen,seen = prepare.reserved(Tokenizer())
    from evals import blind15
    independent = {skeleton(c["prompt"]) for c in blind15.cases()}
    dev = {skeleton(q) for _,q,_ in development.cases()}
    forms = set()
    counts = Counter()
    pairs = same_values = 0
    rows = iter(prepare.load())
    for row in rows:
        kind = row[0]
        group = [row]
        if kind in prepare.NUMERIC+prepare.RELATIONS:
            other = next(rows,None)
            if not other or other[0]!=kind or other[2]==row[2]:
                raise ValueError("Incomplete or unchanged pair")
            group.append(other)
            pairs+=1
            if kind in prepare.NUMERIC and re.findall(r"\d+",row[1])==re.findall(r"\d+",other[1]):
                same_values+=1
        for record in group:
            prepare.check(*record)
            _,q,a,*_ = record
            key = normal(q)
            shape = skeleton(q)
            if key in seen or screen.matches(key) or screen.matches(normal(a)):
                raise ValueError("Training duplicate or protected text")
            if shape in independent or shape in dev:
                raise ValueError("Protected question form")
            forms.add(shape)
            seen.add(key)
            counts[kind]+=1
    if counts!=prepare.QUOTAS:
        raise ValueError("Incorrect mix")
    return dict(examples=sum(counts.values()),pairs=pairs,numeric_pairs_with_same_values=same_values,
                training_forms=len(forms),heldout_forms=len(independent),development_forms=len(dev))


if __name__=="__main__":
    print(json.dumps(audit()))
