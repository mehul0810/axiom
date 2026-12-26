"""Small response-only experiment on checked Nano 1.3 training pairs."""
from collections import Counter
import hashlib
import json
from random import Random

import numpy as np

from model.nano.tokenizer import ASSISTANT, BOS
from model.nano11.prepare import Screen
from model.nano11.sources import normal
from model.nano13 import prepare as prior, values
from model.nano_lab.encoding import encode_pairs

SEED = 1617
BATCH = 16
QUOTAS = {**dict.fromkeys(prior.TYPED,384), **dict.fromkeys(("short","function","record","note"),128)}


def development():
    """Separate renderers, names and field combinations for trial selection only."""
    for i in range(8):
        for n in (2*i+1,2*i+2):
            tag = f"bay_{i}"
            price = n + 5
            yield "object",f"As JSON, give label '{tag}' and price {price}. Just the object.",values.compact(
                dict(label=tag,price=price))
            yield "flag",f"Use a JSON object to show that index is {n} and ready is true.",values.compact(
                dict(index=n,ready=True))
            yield "tool",f"Represent reserve_slot(slot={n}) in JSON with name and arguments.",values.compact(
                dict(name="reserve_slot",arguments=dict(slot=n)))
            yield "ticket",f'JSON only. Name the tool log_job in name. In arguments put job "Q{n}" and rank {i}.',values.compact(
                dict(name="log_job",arguments=dict(job=f"Q{n}",rank=i)))


def collect(tok,screen,familiar):
    dev = list(development())
    protected = Screen({normal(q) for _,q,_ in dev} | set(familiar))
    rows,counts,seen = [],Counter(),set()
    source = iter(row for row in prior.load() if row[0] in QUOTAS)
    for left,right in zip(source,source,strict=True):
        kind = left[0]
        if kind!=right[0] or left[2]==right[2]:
            raise ValueError("Incomplete training pair")
        if counts[kind]>=QUOTAS[kind]:
            continue
        pair = (left,right)
        keys = {normal(r[1]) for r in pair}
        if len(keys)!=2 or keys & seen:
            continue
        if any(s.matches(normal(v)) for r in pair for v in r[1:3] for s in (screen,protected)):
            continue
        for row in pair:
            prior.checked(row)
            if kind in prior.TYPED and values.compact(json.loads(row[2]))!=row[2]:
                raise ValueError("Invalid typed target")
        seen.update(keys)
        rows.extend(r[:3] for r in pair)
        counts[kind]+=2
        if counts==QUOTAS:
            break
    if counts!=QUOTAS:
        raise ValueError("Incomplete training sample")
    turns = list(encode_pairs(tok,((q,a) for _,q,a in rows)))
    tokens = sum(map(len,turns))
    if not 100_000<=tokens<=250_000 or max(map(len,turns))>2048:
        raise ValueError("Unexpected language budget")
    stats = dict(counts=dict(counts),tokens=tokens,seed=SEED,
                 targets=sum(len(row)-list(row).index(ASSISTANT)-1 for row in turns),
                 sha256=hashlib.sha256(values.compact(rows).encode()).hexdigest())
    return turns,stats


def batches(turns):
    """Sort locally to limit padding, then shuffle complete minibatches."""
    if len(turns)%BATCH:
        raise ValueError("Incomplete batch")
    turns = sorted(turns,key=len)
    starts = list(range(0,len(turns),BATCH))
    Random(SEED).shuffle(starts)
    for start in starts:
        yield masked(turns[start:start+BATCH])


def masked(rows):
    """Each active position predicts the following answer token or final EOS."""
    width = 32*((max(map(len,rows))+31)//32)
    tokens = np.full((len(rows),width),BOS,np.int32)
    mask = np.zeros((len(rows),width-1),np.float32)
    for i,row in enumerate(rows):
        tokens[i,:len(row)] = row
        mask[i,list(row).index(ASSISTANT):len(row)-1] = 1
    return tokens,mask
