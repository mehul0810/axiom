"""Post-trial diagnostic. Correct only a fallback that failed to quote a supplied fact."""
import argparse
import json
import math
from pathlib import Path
import re
import sys

from axiom_resources import Planner, model_session
from model.nano import __main__ as nano
from model.nano11.sources import digest, normal
from . import runtime

PIN = Path(__file__).with_name("preserved.json")
WH = re.compile(r"\b(?:who|where|when|what|which|whose)\b",re.I)
FACT = re.compile(r"\b(?:passage|paragraph|text|story|note|message|extract|detail|"
                  r"only|just|verbatim|exact|copy|according to)\b",re.I)
DENY = re.compile(r"\b(?:why|how|all|both|difference|total|least|most|largest|smallest|"
                  r"longest|shortest|older|younger|taller|shorter|more than|less than|next number|"
                  r"reason|infer|would|should|not mentioned|unknown|missing|unanswerable|"
                  r"translate|replace|omit|exclude|without using|definition|define|acronym)\b",re.I)
WORD = re.compile(r"[^\W_]+(?:[-’'.:/][^\W_]+)*")
STOP = set("a an the it are of as to at or and in was were on with from is had has his her this that for "
           "there they by did answer name return just only question text passage please exact context".split())


def identity():
    runtime.verify()
    return dict(candidate=digest(runtime.PIN),source=digest(Path(__file__)),
                plan=digest(runtime.HERE/"RECOVERY.md"))


def verify():
    pin = json.loads(PIN.read_text())
    if pin!=identity():
        raise ValueError("Changed preservation policy")
    return pin


def question(text):
    if (not runtime.eligible(text) or text.count("?")!=1 or not FACT.search(text)
            or DENY.search(text) or len(text.split())<12 or any(c in text for c in "()[]=")):
        return
    end = text.index("?")
    start = max(text.rfind(mark,0,end) for mark in ("\n",".","!",":"))+1
    if not WH.search(text[start:end]) or len(text[start:end].split())>32:
        return
    return start,end+1


def candidates(text,query,tok):
    """Only complete source phrases outside the question. Keep real BPE offsets."""
    encoded = tok.bpe.encode(text,add_special_tokens=False)
    left,right = {},{}
    for index,(lo,hi) in enumerate(encoded.offsets):
        part = text[lo:hi]
        if part.strip():
            left[lo+len(part)-len(part.lstrip())] = index+2
            right[hi] = index+2
    start,end = query
    asked = {w.casefold() for w in WORD.findall(text[start:end])}
    words = list(WORD.finditer(text))
    for i,word in enumerate(words):
        lo = word.start()
        if lo not in left or start<=lo<end or word[0].casefold() in STOP|asked:
            continue
        if lo and text[lo-1] in "$+-€£−_":
            continue
        for j in range(i,min(len(words),i+4)):
            last = words[j]
            if j>i and (text[words[j-1].end():last.start()]!=" " or last[0].casefold() in STOP|asked):
                break
            hi = last.end()
            if lo<start<hi or hi-lo>64:
                break
            if hi not in right or (hi<len(text) and text[hi] in "%_"):
                continue
            value = text[lo:hi]
            first = tok.encode(value)[0]
            yield left[lo],right[hi],first,value


def rank(mx,net,tok,ids,text,query):
    """Combine the head's two endpoint likelihoods with the generator's first-token score."""
    options = list(candidates(text,query,tok))
    if not options:
        return
    states,_ = net.language.hidden(mx.array([ids]))
    scores = net.reader(states,mx.array([len(ids)-1]))[0]
    hidden = states[0,-1]
    logits = (hidden @ net.language.embed.weight.astype(hidden.dtype).T).astype(mx.float32)
    firsts = mx.array([r[2] for r in options])
    prior = mx.softmax(logits)[firsts]
    left,right = mx.softmax(scores,axis=-1).tolist()
    ranked = {}
    for (lo,hi,_,value),p in zip(options,prior.tolist(),strict=True):
        # Both endpoints must have support. The abstention slot competes with all spans.
        if min(left[lo],right[hi])<0.025 or left[lo]*right[hi]<=left[-1]*right[-1]:
            continue
        score = math.log(left[lo]*right[hi])+0.35*math.log(max(1e-9,p))
        ranked[value] = max(score,ranked.get(value,-math.inf))
    if ranked:
        best = sorted(ranked,key=ranked.get,reverse=True)
        if len(best)==1 or ranked[best[0]]-ranked[best[1]]>0.35:
            return best[0]


def protect(text,before):
    answer,stop,_,route = before
    reduced = normal(answer).strip(" \t\n.,!?:'\"")
    return (route!="fallback" or not stop or not reduced or reduced in normal(text)
            or reduced in ("yes","no","true","false","none","unknown")
            or any(c.isdigit() for c in answer))


class Decoder:
    def __init__(self,trial):
        self.trial,self.parent = trial,trial.parent

    def attempt(self,mx,tok,ids,limit):
        text = tok.decode(ids[2:-1])
        query = question(text)
        if not query or len(ids)>384:
            return None,None
        before = runtime.previous.generate_counted(mx,self.parent,tok,ids,limit)
        if protect(text,before):
            return before,None
        choice = rank(mx,self.trial,tok,ids,text,query)
        if not choice or len(tok.encode(choice))+1+before[2]>limit:
            return before,None
        after = runtime.previous.completion(tok,choice,"grounded",limit-before[2])
        if not after[1] or after[0]!=choice:
            return before,None
        return before,after

    def propose(self,mx,tok,ids,limit):
        before,after = self.attempt(mx,tok,ids,limit)
        if after is not None:
            return before,after

    def generate(self,mx,tok,ids,limit):
        before,after = self.attempt(mx,tok,ids,limit)
        if after is not None:
            return after[0],after[1],before[2]+after[2],after[3]
        return before or runtime.previous.generate_counted(mx,self.parent,tok,ids,limit)


def load():
    pin = verify()
    trial = runtime.load()
    if verify()!=pin:
        raise ValueError("Policy changed during load")
    return Decoder(trial)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--max-tokens",type=int,default=384)
    args = parser.parse_args()
    if not 1<=args.max_tokens<=384:
        parser.error("Select 1 to 384 output tokens.")
    planner,tok = Planner("eco"),nano.Tokenizer()
    ids = nano.prompt_ids(tok,args.prompt,args.max_tokens)
    with model_session("nano",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        net = load()
        if planner(args.max_tokens).check().max_tokens<args.max_tokens:
            raise ValueError("Insufficient generation budget")
        answer,stop,_,route = net.generate(mx,tok,ids,args.max_tokens)
        print("Nano 2.4 preservation check",route,file=sys.stderr)
        print(answer)
        if not stop:
            print("Generation reached the token limit.",file=sys.stderr)


if __name__=="__main__":
    main()
