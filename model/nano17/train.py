"""Feedback chooses the next interventions. A second ledger owns all labels."""
from collections import Counter
import json
import math
from random import Random

from model.nano.tokenizer import Tokenizer
from model.nano16 import runtime as parent
from model.nano16.train import fingerprint, transitions
from . import events, practice, prepare

SEEDS = (1707,1711,1721)
ROUNDS = 3
BUDGET = 12
EPOCHS = 4
POLICIES = ("fixed","adaptive","coverage")


def encode(group,table):
    packed = []
    for q,steps,answer in group:
        practice.verify(q,steps,answer)
        row = events.parse(q)
        if (len(row)!=3 or row[0].structural!="start" or any(e.grouped or e.recipient for e in row)
                or events.decode(table,[e.amount for e in row],steps)!=answer):
            raise ValueError("Evidence and frozen decimal transitions disagree")
        packed.append([(e,1 if label=="+" else -1) for e,label in zip(row[1:],steps[1:],strict=True)])
    if len({a for _,_,a in group})!=2 or packed[0][0][1]==packed[1][0][1]:
        raise ValueError("Ineffective intervention")
    return packed


def generate(index,rng,held,tok,table,seen,*,probe=False):
    for _ in range(100):
        group = practice.render(practice.PAIRS[index],rng,probe=probe)
        if any(held.matches(q) or tok.decode(tok.encode(q))!=q for q,_,_ in group):
            continue
        packed = encode(group,table)
        shapes = {prepare.prior.shape(q) for q,_,_ in group}
        codes = {tuple((e.cues,e.recipient) for e,_ in row) for row in packed}
        if len(shapes)!=2 or len(codes)!=2 or (shapes | codes) & seen:
            continue
        seen.update(shapes | codes)
        return group
    raise ValueError("Unable to generate a new verified contrast")


def features(row):
    return dict(events.features(row[0][0]))


def update(weights,groups,table):
    # Fit only features that separate the opposing events. A shared
    # adverb must never acquire a direction simply through co-occurrence.
    rows = [encode(g,table) for g in groups]
    for _ in range(EPOCHS):
        for batch in rows:
            grad = Counter()
            active = set(features(batch[0])) ^ set(features(batch[1]))
            for row in batch:
                event,y = row[0]
                err = y/(1+math.exp(y*events.margin(weights,event)))
                for key,value in events.features(event):
                    if key in active:
                        grad[key] += err*value
            for key,value in grad.items():
                weights[key] = weights.get(key,0.) + .5*value


def evaluate(weights,table,examples):
    scores = Counter()
    for q,answer in examples:
        actual = events.predict(weights,q,table)
        scores["correct" if actual==answer else "defer" if actual is None else "wrong"]+=1
    return dict(scores,score=scores["correct"]-2*scores["wrong"])


def experiment(seed,held,table,tok):
    rng = Random(seed)
    dev = list(practice.dev())
    if any(held.matches(q) for q,_ in dev):
        raise ValueError("Protected development prompt")
    seen = {prepare.prior.shape(q) for q,_ in dev}
    anchors = [generate(i,rng,held,tok,table,seen) for i in range(4)]
    base = {}
    update(base,anchors,table)
    arms = {name:dict(base) for name in POLICIES}
    # Same number of verified contrasts, epochs and replay. Coverage is
    # a strong nonadaptive control cycling once through the remaining verbs.
    ids = list(range(len(practice.PAIRS)))
    cycle = rng.sample(ids[4:],len(ids)-4)+rng.sample(ids[:4],4)
    report = dict(seed=seed,initial=evaluate(base,table,dev),rounds=[],
                  anchors=fingerprint(anchors),dev=len(dev),dev_digest=fingerprint(dev),
                  distinct_dev_inputs=len({tuple((e.cues,e.recipient,e.structural,e.grouped)
                    for e in events.parse(q)) for q,_ in dev}))
    history = {name:set(seen) for name in arms}
    for r in range(ROUNDS):
        probes = [generate(i,rng,held,tok,table,seen,probe=True) for i in ids]
        fixed = rng.sample(ids,BUDGET)
        cover = cycle[r*BUDGET:(r+1)*BUDGET]
        order = rng.sample(ids,len(ids))
        lesson_seed = rng.getrandbits(32)
        log = dict(probes=fingerprint(probes),probe_prompts=2*len(probes))
        for name,weights in arms.items():
            # Exact answer failures, then weakest signed margin, break ties
            # with the same ordering in each arm. Only adaptive uses this rank.
            misses = [sum(events.predict(weights,q,table)!=a for q,_,a in group)
                      for group in probes]
            def priority(i):
                return (-misses[i],min(y*events.margin(weights,e)
                        for row in encode(probes[i],table) for e,y in row))
            ranked = sorted(order,key=priority)
            selected = dict(fixed=fixed,adaptive=ranked[:BUDGET],coverage=cover)[name]
            if len(set(selected))!=BUDGET:
                raise ValueError("Unequal practice budget")
            # Render a separate verified variant. Probe labels do not train
            # the model, and the same family receives the same random seed.
            lessons = [generate(i,Random(lesson_seed+i),held,tok,table,history[name])
                       for i in selected]
            update(weights,lessons+anchors,table)
            log[name] = dict(selected=selected,missed=sum(misses),
                targeted=sum(misses[i] for i in selected),training=fingerprint(lessons),
                dev=evaluate(weights,table,dev))
        report["rounds"].append(log)
    return report,arms


def train(held,folder):
    parent.verify()
    table = parent.Actions(parent.EXPORT,transitions()).table
    tok = Tokenizer()
    results = []
    for seed in SEEDS:
        report,arms = experiment(seed,held,table,tok)
        results.append(report)
        if seed==SEEDS[0]:
            for key in POLICIES[:2]:
                (folder/(key+".json")).write_text(json.dumps(arms[key],sort_keys=True))
    scores = {k:sum(run["rounds"][-1][k]["dev"]["score"] for run in results)
              for k in POLICIES}
    return dict(seeds=results,selected=max(POLICIES[:2],key=scores.get),scores=scores,
                probe_prompts_per_policy=2*ROUNDS*len(practice.PAIRS),
                training_prompts_per_policy=2*(4+ROUNDS*BUDGET),
                replay_prompts_per_policy=2*4*ROUNDS,epochs=EPOCHS)
