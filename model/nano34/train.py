"""Fit one shared encoder and estimate its preference over frozen 3.3 on separate stories."""
import argparse
from importlib.metadata import version
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from axiom_resources import Planner,model_session
from evals import public
from evals.nano12_controls import save
from model.nano.tokenizer import EOS
from model.nano11.sources import digest
from model.nano31 import train as optimizer
from model.nano32 import train as prefix
from model.nano33 import runtime as parent, train as previous
from model.nano_lab import budget,storage
from . import prepare

FIT = prepare.RUN/"fit"
PIN = prepare.HERE/"fit.json"
BATCH,EPOCHS,RATE = 32,8,.001


def identity():
    base = parent.verify()
    paths = [Path(__file__),prepare.PLAN,prepare.PIN,parent.PIN,Path(parent.__file__),
             Path(previous.__file__),Path(prefix.__file__),Path(optimizer.__file__),Path(budget.__file__),
             prepare.HERE/"network.py",prepare.ROOT/"model/nano33/network.py",
             prepare.ROOT/"model/nano32/network.py",prepare.ROOT/"model/nano/engine.py"]
    return dict(files=prepare.files(paths),parent=base["weights"],batch=BATCH,epochs=EPOCHS,
                peak=RATE,seed=prepare.SEED,mlx=version("mlx"),numpy=np.__version__)


def alphabet(rows):
    return sorted({int(y) for seq,n,_,mode,_ in rows if mode in (prepare.WRITE,prepare.MISSING)
                   for y in seq[n+1:]} | {EOS})


def check_starts(rows):
    from model.nano.tokenizer import Tokenizer
    tok = Tokenizer()
    pieces = [tok.decode([i]) for i in range(len(tok.ids)+4)]
    for seq,end,src,mode,foil in rows:
        if mode!=prepare.READ:
            continue
        for loc in (src,foil):
            if loc<0:
                continue
            piece = pieces[seq[loc]]
            space = not piece.strip() and loc+1<end and pieces[seq[loc+1]].isalpha()
            if not (piece.startswith(" ") and (piece.strip().isalpha() or space)):
                raise ValueError("Unsupported pointer label")


def batch(rows,symbols,rng):
    # The span head predicts only an offset. No teacher answer enters its input.
    samples = [(seq[:n+1],n,-1,0) if mode==prepare.READ else (seq,n,-1,mode!=prepare.PRESERVE)
               for seq,n,_,mode,_ in rows]
    ids,pos,labels,mask,_ = prefix.batch(samples,symbols)
    source,mode,foil = np.array([r[2:] for r in rows],np.int32).T
    index = np.arange(ids.shape[1])
    end = np.array([n for _,n,*_ in rows])[:,None]
    if (np.any((source>=2)!=(mode==prepare.READ)) or np.any(source>=end[:,0])
            or np.any((foil>=0)&((foil==source)|(foil>=end[:,0])|(foil<2)))):
        raise ValueError("Invalid evidence labels")
    interior = (index>=2)&(index<end)&(mode[:,None]==prepare.READ)
    keep = (~interior | (rng.random(ids.shape)>=.12)).astype(np.float32)
    return ids,pos,labels,mask,mode,source,foil,keep


def update(mx,net,step,rng,rows,symbols,rate):
    ids,*args = batch(rows,symbols,rng)
    loss,norm = step(mx.array(rate),mx.array(ids),net.embeddings,*map(mx.array,args))
    mx.eval(loss,norm,net.update.parameters())
    if not math.isfinite(loss.item()+norm.item()):
        raise ArithmeticError("Non-finite update")
    return loss.item(),int(args[2].sum()),int((args[3]==prepare.READ).sum())


def fit_preference(features,labels):
    """Ridge-regularized logistic regression on decisive parent vs reader predictions."""
    x,y = np.asarray(features,dtype=np.float64),np.asarray(labels,dtype=np.float64)
    if (x.shape!=(len(y),5) or not np.isfinite(x).all() or set(y)!={0.,1.}):
        raise ValueError("Need both kinds of preference supervision")
    w = np.zeros(5)
    for _ in range(16):
        p = 1/(1+np.exp(-np.clip(x@w,-35,35)))
        h = (x.T*(p*(1-p)))@x + np.eye(5)
        w -= np.linalg.solve(h,x.T@(p-y)+w)
    return w.round(7).tolist()


def calibrate(mx,net,planner,groups):
    from .network import evidence_features
    rows = prepare.align(groups)[0]
    features,labels = [],[]
    for j in range(0,len(rows),16):
        planner.before_load()
        batch = rows[j:j+16]
        width = max(len(seq) for seq,*_ in batch)
        inputs = np.zeros((len(batch),width),np.int32)
        for i,(seq,n,_,_,_) in enumerate(batch):
            inputs[i,:len(seq)] = seq
        ids = mx.array(inputs)
        _,end,_,logits = net.update.encode(ids,net.embeddings)
        old = net.base(ids)[0]
        idx = mx.arange(len(batch))
        first = old[idx,end]
        probs = mx.softmax(logits,axis=-1)
        selected = probs.argmax(-1)
        x = evidence_features(mx,probs,first.argmax(-1),mx.exp(first.max(-1)),ids[idx,selected])
        predictions = old.argmax(-1).tolist()
        for (seq,n,src,_,_),guess,position,v in zip(batch,predictions,selected.tolist(),x.tolist(),strict=True):
            previous_hit = guess[n:len(seq)-1]==seq[n+1:].tolist()
            reader_hit = position==src
            if previous_hit!=reader_hit:
                features.append(v)
                labels.append(int(reader_hit))
    w = fit_preference(features,labels)
    net.comparison = mx.array(w)
    return dict(coefficients=w,examples=len(rows),reader_wins=sum(labels),parent_wins=len(labels)-sum(labels))


def check(mx,net,rows):
    samples = [(seq,n,s,f) for seq,n,s,m,f in rows if m in (prepare.READ,prepare.WRITE)]
    return previous.check(mx,net,samples)


def run(mx,planner,examples,calibration,path,smoke):
    from model.nano.engine import rate
    from .network import Decoder
    base = parent.load()
    mx.random.seed(prepare.SEED)
    rng = np.random.default_rng(prepare.SEED)
    symbols = alphabet(examples)
    net = Decoder(base,symbols)
    mx.eval(net.update.parameters())
    step,opt = optimizer.fit_step(mx,net)
    if smoke:
        before,original = net.update.query.weight,net.embeddings
        mixed = [examples[i] for i in np.linspace(0,len(examples)-1,num=BATCH,dtype=int)]
        if len({r[3] for r in mixed})!=4:
            raise ValueError("Need all four types")
        loss,_,_ = update(mx,net,step,rng,mixed,symbols,RATE)
        if not (net.update.query.weight!=before).any().item() or (net.embeddings!=original).any().item():
            raise ValueError("Wrong update boundary")
        print("Verified mixed batch",loss,check(mx,net,examples))
        return
    order = list(budget.schedule([len(row[0]) for row in examples],batch=BATCH,epochs=EPOCHS,seed=prepare.SEED))
    print(net.counts(),len(order),"steps",flush=True)
    expected = sum(len(seq)-n-1 for seq,n,_,mode,_ in examples if mode in (prepare.WRITE,prepare.MISSING))
    words = sum(mode==prepare.READ for _,_,_,mode,_ in examples)
    mx.reset_peak_memory()
    start = perf_counter()
    curve,losses,tokens,spans = [],[],0,0
    for i,(epoch,indices) in enumerate(order):
        if i%16==0:
            planner.before_load()
        loss,n,s = update(mx,net,step,rng,[examples[j] for j in indices],symbols,RATE*rate(i,len(order))/.0005)
        losses.append(loss)
        tokens += n
        spans += s
        if i+1==len(order) or order[i+1][0]!=epoch:
            if (tokens,spans)!=(expected*(epoch+1),words*(epoch+1)):
                raise ValueError("Missing supervision")
            curve.append(dict(epoch=epoch+1,steps=i+1,loss=sum(losses)/len(losses),tokens=tokens,spans=spans))
            print(curve[-1],flush=True)
            losses.clear()
    mx.eval(opt.state)
    seconds,peak = perf_counter()-start,mx.get_peak_memory()
    if opt.step.item()!=len(order):
        raise ValueError("Incomplete run")
    net.update.eval()
    preference = calibrate(mx,net,planner,calibration)
    proof = check(mx,net,examples)
    net.update.save_weights(str(path))
    return dict(curve=curve,order=public.digest(order),seconds=seconds,peak_mlx_bytes=peak,
                symbols=symbols,preference=preference,weights=digest(path),bytes=path.stat().st_size,verified=proof)


def main(smoke=False,reproduce=False):
    if not (smoke or reproduce) and (FIT.exists() or PIN.exists()):
        raise FileExistsError("Original fit already present")
    stamp = identity()
    examples = prepare.training()
    check_starts(examples)
    prepare.RUN.mkdir(parents=True,mode=0o700,exist_ok=True)
    storage.require_space(prepare.RUN,96*1024**2)
    planner = Planner("eco")
    with TemporaryDirectory(dir=prepare.RUN) as temp:
        stage = Path(temp)/"fit"
        stage.mkdir()
        with model_session("training",planner=planner):
            import mlx.core as mx
            mx.set_default_device(mx.gpu)
            mx.set_memory_limit(7*1024**3)
            mx.set_cache_limit(512*1024**2)
            record = run(mx,planner,examples,prepare.load("calibration"),stage/"model.safetensors",smoke)
        if smoke:
            return
        if stamp!=identity():
            raise ValueError("Inputs changed during training")
        record["identity"] = stamp
        if reproduce:
            first = json.loads(PIN.read_text())
            if any(first[k]!=record[k] for k in record if k not in ("seconds","peak_mlx_bytes")):
                raise ValueError("Different reproduction")
            print("Reproduced weights, supervision, loss curve and schedule")
            return
        save(stage/"record.json",record)
        stage.rename(FIT)
        save(PIN,record)
        print("Frozen",record["weights"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--smoke",action="store_true")
    group.add_argument("--reproduce",action="store_true")
    main(**vars(parser.parse_args()))
