"""Sparse residual trained on prompt tokens, word locations and aligned output tokens."""
from collections import Counter,defaultdict
from functools import lru_cache
import math
import re

import numpy as np
from model.nano.tokenizer import EOS

WORD = re.compile(r"[A-Za-z]+|\d+|[+*/-]")
NUMBERS = "zero one two three four five six seven eight nine".split()
DIGITS = {s:str(i) for i,s in enumerate(NUMBERS)}
SENTENCE = re.compile(r"[^.?!;\n]+[.?!;]?")
SEED = 3441


def terms(text):
    words = [DIGITS.get(s,s) for s in WORD.findall(text.lower())]
    x = {"w:"+w for w in words}
    x.update("b:"+a+" "+b for a,b in zip(words,words[1:]))
    # Order and local context help distinguish multiple operands with the same value.
    numbers = [i for i,w in enumerate(words) if w.isdigit()]
    for j,i in enumerate(numbers):
        x.add(f"n{j}:"+words[i])
        for d in (-2,-1,1,2):
            if 0<=i+d<len(words):
                x.add(f"r{d}:"+words[i+d]+" "+words[i])
    return sorted(x),len(numbers)


def vocabulary(rows):
    counts = Counter()
    for x in rows:
        counts.update(x)
    return {w:i for i,w in enumerate(sorted(k for k,n in counts.items() if n>=16))}


def matrix(vocab,inputs):
    x = np.zeros((len(inputs),len(vocab)+1),np.float32)
    x[:,0] = 1.
    for i,words in enumerate(inputs):
        for w in words:
            if w in vocab:
                x[i,1+vocab[w]] = 1.
    return x


def softmax(x):
    a = np.exp(x-x.max(axis=-1,keepdims=True))
    return a/a.sum(axis=-1,keepdims=True)


def ridge(x,y):
    gram = x.T@x
    gram.flat[::len(gram)+1] += 4
    return np.linalg.solve(gram,x.T@y).astype(np.float32)


def train_text(rows,tok):
    """Fit length and token logits. No prompt or reference program is stored."""
    inputs,labels,code,targets = [],[],[],[]
    for k,q,a,b in rows:
        words,n = terms(q)
        inputs.append(words)
        labels.append(2 if k=="code" else int(a is not None))
        if k=="code":
            code.append(words)
            targets.append(tok.encode(a)+[EOS])
    # Keep the classification fit bounded by common prompt terms.
    counts = Counter(w for x in inputs for w in x if w.startswith("w:"))
    routes = {w:i for i,w in enumerate(sorted(k for k,n in counts.items() if n>=180))}
    vocab = vocabulary(code)
    x = matrix(vocab,code)
    routing = ridge(matrix(routes,inputs),np.eye(3,dtype=np.float32)[labels])
    lengths = sorted(set(map(len,targets)))
    length = ridge(x,np.eye(len(lengths),dtype=np.float32)[[lengths.index(len(t)) for t in targets]])
    # Pool columns with the same alphabet across lengths to share variable-token evidence.
    blocks = defaultdict(list)
    layout = {}
    for n in lengths:
        positions = []
        idx = [i for i,t in enumerate(targets) if len(t)==n]
        for j in range(n):
            tokens = [targets[i][j] for i in idx]
            alphabet = tuple(sorted(set(tokens)))
            positions.append(alphabet)
            if len(alphabet)>1:
                blocks[alphabet].append((idx,tokens))
        layout[str(n)] = positions
    matrices = dict(route=routing,length=length)
    spaces = []
    for i,(alphabet,parts) in enumerate(blocks.items()):
        indices = [j for idx,target in parts for j in idx]
        y = [alphabet.index(t) for idx,target in parts for t in target]
        matrices["column"+str(i)] = ridge(x[indices],np.eye(len(alphabet),dtype=np.float32)[y])
        spaces.append(alphabet)
    return dict(routes=routes,vocab=vocab,lengths=lengths,layout=layout,spaces=spaces),matrices


def program(model,weights,features):
    x = matrix(model["vocab"],[features])[0]
    n = model["lengths"][int((x@weights["length"]).argmax())]
    choices = {}
    for i,space in enumerate(model["spaces"]):
        logits = x@weights["column"+str(i)]
        choices[tuple(space)] = space[int(logits.argmax())]
    return tuple(s[0] if len(s)==1 else choices[tuple(s)] for s in model["layout"][str(n)])


def frequencies(rows):
    counts = Counter()
    for _,q,_,_ in rows:
        counts.update(set(WORD.findall(q.lower())))
    return {w:round(min(1.,-math.log(n/(len(rows)+1))/6.),5) for w,n in counts.items()}


def candidates(q,idf):
    """Link sentences by shared mentions. Use no vocabulary of roles or answers."""
    lines = [s.strip() for s in SENTENCE.findall(q) if s.strip()]
    query = set(w for s in lines if s.endswith("?") for w in WORD.findall(s.lower()))
    facts = [WORD.findall(s) for s in lines if not s.endswith("?")]
    locations = defaultdict(list)
    for i,s in enumerate(facts):
        for j,w in enumerate(s):
            locations[w.lower()].append((i,j))
    if not query or len(facts)<2:
        return [],[]
    anchors = [[] for _ in facts]
    shared = [[] for _ in facts]
    for w,indices in locations.items():
        if len(w)<2:
            continue
        salience = idf.get(w,1.)
        if w in query and len(indices)==1:
            i,j = indices[0]
            anchors[i].append((salience,j))
        elif len(indices)==2 and indices[0][0]!=indices[1][0]:
            for (i,j),(s,t) in (indices,indices[::-1]):
                shared[i].append((s,j,t,salience))
    names,features = [],[]
    for i,line in enumerate(facts):
        local = max(anchors[i],default=(0.,0))
        links = [(score*rarity,j) for s,j,t,rarity in shared[i] for score,k in anchors[s]]
        indirect = max(links,default=(0.,0))
        for j,word in enumerate(line):
            w = word.lower()
            if not word.isalpha() or w in query or len(locations[w])!=1:
                continue
            f = idf.get(w,1.)
            direct,other = local[0],indirect[0]
            features.append([f,word.istitle(),min(1.,len(w)/8),j==0,j==len(line)-1,
                             direct,other,abs(j-local[1])<=2,abs(j-indirect[1])<=2,
                             f*direct,f*other,f**2,word.istitle()*direct,word.istitle()*other,
                             min(1.,len(line)/10),max([v for _,_,_,v in shared[i]],default=0.)])
            names.append(word)
    return names,features


def learn_attention(rows,idf):
    """Optimize a shared two-layer word scorer by conditional log likelihood."""
    rng = np.random.default_rng(SEED)
    samples = []
    for k,q,a,b in rows:
        if k in ("code","missing") or a is None:
            continue
        names,x = candidates(q,idf)
        if a in names:
            samples.append((x,names.index(a)))
    if len(samples)<8000:
        raise ValueError("Insufficient word supervision")
    width = len(samples[0][0][0])
    hidden = 24
    theta = [rng.normal(0,.3,(width,hidden)).astype("f"),np.zeros(hidden,"f"),
             rng.normal(0,.2,hidden).astype("f")]
    moments = [[np.zeros_like(w) for w in theta] for _ in range(2)]
    step = 0
    curve = []
    for epoch in range(6):
        cost = 0.
        order = sorted(rng.permutation(len(samples)),key=lambda i:len(samples[i][0]))
        chunks = [order[i:i+96] for i in range(0,len(order),96)]
        rng.shuffle(chunks)
        for ids in chunks:
            batch = [samples[i] for i in ids]
            n,m = len(batch),max(len(x) for x,y in batch)
            x = np.zeros((n,m,width),"f")
            mask = np.full((n,m),-1e6,"f")
            y = []
            for j,(v,index) in enumerate(batch):
                x[j,:len(v)] = v
                mask[j,:len(v)] = 0
                y.append(index)
            h = np.tanh(x@theta[0]+theta[1])
            p = softmax(h@theta[2]+mask)
            cost -= float(np.log(np.maximum(p[np.arange(n),y],1e-25)).sum())
            p[np.arange(n),y] -= 1.
            p /= n
            d = p[:,:,None]*theta[2]*(1-h*h)
            grads = [x.reshape(-1,width).T@d.reshape(-1,hidden),d.sum((0,1)),(p[:,:,None]*h).sum((0,1))]
            step += 1
            for w,g,u,v in zip(theta,grads,*moments,strict=True):
                u[:] = .9*u+.1*g
                v[:] = .99*v+.01*g*g
                w -= .01*(u/(1-.9**step))/(np.sqrt(v/(1-.99**step))+1e-8)
        curve.append(round(cost/len(samples),6))
    return dict(inputs=theta[0],bias=theta[1],output=theta[2]),dict(curve=curve,examples=len(samples))


def propose(q,idf,weights):
    words,x = candidates(q,idf)
    if not words:
        return None,0.
    logits = np.tanh(np.asarray(x,"f")@weights["inputs"]+weights["bias"])@weights["output"]
    p = softmax(logits)
    i = int(p.argmax())
    return words[i],float(p[i])
