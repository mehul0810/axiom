"""One bounded recovery experiment before 1.9 evaluation. No benchmark labels."""
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
from random import Random
import tempfile

from axiom_resources import Planner,model_session
from model.nano.tokenizer import ASSISTANT,Tokenizer
from model.nano11.sources import digest,normal
from model.nano12 import prepare as history
from model.nano16.train import fingerprint
from model.nano_lab.encoding import encode_pairs
from . import prepare,train

DEST = prepare.RUN/"recovery"
INITIAL = prepare.HERE/"initial.json"
MIX = .65
STEPS = 2
QUOTAS = dict(implementation=1152,execution=1152,math=1152,logic=1452,schema=1452,format=552)
KEEP = 3456


def collect(tok,folder):
    initial = json.loads(INITIAL.read_text())["training"]
    current,dev,info = prepare.collect(folder,tok)
    if info!=initial["data"] or train.sources()!=initial["sources"]:
        raise ValueError("Changed first trial mixture")
    seen = {normal(tok.decode(row[2:row.tolist().index(ASSISTANT)].tolist())) for row in current}
    seen.update(normal(q) for _,q,_ in dev)
    held = prepare.screen()
    counts = Counter()
    replay,check = [],[]
    for kind,q,a in history.load():
        if kind not in history.REHEARSE or counts[kind]>=QUOTAS[kind]+96:
            continue
        key = normal(q)
        if key in seen or held.matches(key):
            continue
        seen.add(key)
        (check if counts[kind]<96 else replay).append((kind,q,a))
        counts[kind]+=1
    if counts!={k:v+96 for k,v in QUOTAS.items()}:
        raise ValueError(f"Incomplete earlier-skill mix: {counts}")
    replay_tokens = list(encode_pairs(tok,((q,a) for _,q,a in replay)))
    retained = Random(191901).sample(current,KEEP)
    turns = replay_tokens+retained
    if max(map(len,turns))>384:
        raise ValueError("Overlong rehearsal")
    record = dict(replay=fingerprint(replay),validation=fingerprint(check),
                  new=fingerprint([r.tolist() for r in retained]),new_turns=KEEP,
                  groups=dict(Counter(k for k,_,_ in replay)),tokens=sum(map(len,turns)),
                  targets=sum(len(r)-r.tolist().index(ASSISTANT)-1 for r in turns))
    return turns,dev,check,record


def fit(mx,nn,tok,folder,planner,turns,dev,check):
    from mlx.utils import tree_flatten,tree_map
    trainer = train.engine.Projected()
    model = trainer.net
    train.engine.initialize(model)
    initial = json.loads(INITIAL.read_text())["training"]["training"]
    selected = initial["selected"]
    epoch = train.DEST/f"epoch-{selected}.safetensors"
    if digest(epoch)!=initial["epochs"][selected-1]["sha256"]:
        raise ValueError("Unexpected initial fit")
    from model.nano.model import Decoder
    tuned = Decoder("fp16")
    tuned.load_weights(str(epoch),strict=True)
    model.update(tree_map(lambda a,b:(1-MIX)*a+MIX*b,model.parameters(),tuned.parameters()))
    mx.eval(model.parameters())
    blended = dict(tree_flatten(model.parameters()))
    def evaluate():
        new = train.validation(mx,nn,model,dev,tok)
        old = train.validation(mx,nn,model,check,tok)
        return dict(current=new,prior=old,loss=(new["loss"]+old["loss"])/2)
    before = evaluate()
    print("Blend",before,flush=True)
    step = 0
    total = len(turns)//train.BATCH*STEPS
    results = []
    for i in range(1,STEPS+1):
        for batch,mask in train.batches(turns,i+100):
            if step%24==0:
                planner.before_load()
            step+=1
            trainer.step(batch,mask,train.rate(step,total)*.5)
            if step%100==0:
                print("Step",step,"of",total,flush=True)
        stats = evaluate()
        print("Rehearsal",i,stats,flush=True)
        if any(not mx.isfinite(v).all().item() or mx.array_equal(blended[k],v).item()
               for k,v in tree_flatten(model.parameters())):
            raise ValueError("Training tensor integrity failed")
        path = folder/f"epoch-{i}.safetensors"
        model.save_weights(str(path))
        results.append(dict(epoch=i,sha256=digest(path),dev=stats))
    if step!=total or trainer.opt.step.item()!=total:
        raise ValueError("Missing updates")
    best = min(results,key=lambda r:r["dev"]["loss"])
    return dict(initial=before,selected=best["epoch"],epochs=results,steps=step,mix=MIX,
                peak_rate=train.PEAK*.5,parent=train.engine.PARENT_SHA)


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    tok = Tokenizer()
    sources = {**train.sources(),"nano19/recover.py":digest(Path(__file__)),
               "nano12/prepare.py":digest(history.HERE/"prepare.py")}
    with tempfile.TemporaryDirectory(dir=prepare.RUN) as temp:
        folder = Path(temp)/"trial"
        folder.mkdir()
        turns,dev,check,record = collect(tok,folder)
        print("Verified",record,flush=True)
        planner = Planner("eco")
        with model_session("training",planner=planner):
            import mlx.core as mx
            import mlx.nn as nn
            mx.set_default_device(mx.gpu)
            stats = fit(mx,nn,tok,folder,planner,turns,dev,check)
        report = dict(data=record,training=stats,mlx=version("mlx"),sources=sources,trial=digest(INITIAL))
        (folder/"meta.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
        folder.rename(DEST)


if __name__=="__main__":
    main()
