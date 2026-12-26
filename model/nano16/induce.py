"""Estimate binary actions and branch preferences on checked three-leaf trees."""
import ast
from collections import Counter
import hashlib
from itertools import product
from random import Random

from model.nano11.sources import normal
from model.nano14.batches import targets
from model.nano15.problems import _AST,_APPLY

SYMBOLS = ("+","-","*","//","%","×","−")
ALIASES = str.maketrans("×−","*-")
LABELS = {ast.Add:"+",ast.Sub:"-",ast.Mult:"*",ast.FloorDiv:"//",ast.Mod:"%"}


def training_rows(screen):
    rng = Random(1624)
    seen = set()
    for u,v in product(SYMBOLS,repeat=2):
        # Collect 16 independent supports for every reduction decision.
        count = 0
        for _ in range(4096):
            a,b,c = (rng.randint(2,20) for _ in range(3))
            text = f"{a} {u} {b} {v} {c}"
            if text in seen or screen.matches(normal(text)):
                continue
            node = ast.parse(text.translate(ALIASES),mode="eval").body
            right = isinstance(node.left,ast.BinOp)
            branch = node.left if right else node.right
            x,y = (a,b) if right else (b,c)
            low,high = (u,v) if right else (v,u)
            inner = _AST[type(branch.op)](x,y)
            x2,y2 = (inner,c) if right else (a,inner)
            if not 0<=inner<=999 or y2==0:
                continue
            result = _AST[type(node.op)](x2,y2)
            if not 0<=result<=999:
                continue
            labels = {low:LABELS[type(branch.op)],high:LABELS[type(node.op)]}
            # Check every intermediate independently of the AST using the
            # same decimal label generator used to supervise 1.5's table.
            try:
                first = targets([x,y],[labels[low]])[0]
                final = targets([x2,y2],[labels[high]])[0]
            except ValueError:
                continue
            if (int(first),int(final))!=(inner,result):
                raise ValueError("Inconsistent reduction")
            seen.add(text)
            yield text,u,v,right,labels,str(result)
            count+=1
            if count==16:
                break
        if count!=16:
            raise ValueError("Insufficient verified reductions")


def fit(screen):
    actions = {k:Counter() for k in SYMBOLS}
    splits = {(u,v):Counter() for u,v in product(SYMBOLS,repeat=2)}
    digest = hashlib.sha256()
    for text,u,v,right,labels,answer in training_rows(screen):
        digest.update(f"{text}={answer}\n".encode())
        for symbol,action in labels.items():
            actions[symbol][action]+=1
        splits[u,v][right]+=1

    def winner(counts):
        if len(counts)!=1 or sum(counts.values())<16:
            raise ValueError("Ambiguous reduction targets")
        return next(iter(counts))

    return dict(actions={u:winner(actions[u]) for u in SYMBOLS},
                right={u:{v:winner(splits[u,v]) for v in SYMBOLS} for u in SYMBOLS},
                training=dict(examples=sum(sum(c.values()) for c in splits.values()),
                              digest=digest.hexdigest()))


def extend(table):
    """Fit missing emissions only. Two training oracles must agree end to end."""
    counts = Counter()
    extra = {}
    for symbol,op in _APPLY.items():
        if symbol in ("+","-"):
            continue
        for x in range(1000):
            for y in range(0 if symbol=="*" else 1,21):
                expected = op(x,y)
                if expected>999:
                    continue
                result,labels = targets([x,y],[symbol])
                if str(expected)!=result:
                    raise ValueError("Digit and integer teachers disagree")
                for index,d,c in labels:
                    if table[index][0]==-1:
                        extra[str(index)] = [d,c]
                        table[index] = [d,c]
                    elif table[index]!=[d,c]:
                        raise ValueError("Conflicting transition")
                counts[symbol]+=1
    return extra,counts
