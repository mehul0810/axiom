"""Train only the new contrastive reader. Freeze before measuring held-out performance."""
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
from model.nano32 import conservative as parent, train as previous
from model.nano_lab import budget,storage
from . import prepare

FIT = prepare.RUN/"fit"
PIN = prepare.HERE/"fit.json"
BATCH,EPOCHS,RATE = 32,8,.001


def identity():
    base = parent.verify()
    paths = [Path(__file__),prepare.PLAN,prepare.PIN,parent.PIN,Path(parent.__file__),
             Path(previous.__file__),Path(optimizer.__file__),Path(budget.__file__),
             prepare.HERE/"network.py",prepare.ROOT/"model/nano32/network.py",
             prepare.ROOT/"model/nano/engine.py"]
    return dict(files=prepare.files(paths),parent=base["weights"],support=base["support"],
                batch=BATCH,epochs=EPOCHS,peak=RATE,seed=prepare.SEED,mlx=version("mlx"))


def batch(rows,rng):
    # Only copied words and EOS are supervised. The same BPE label always
    # points at its original source position, even if a fragment is repeated.
    samples = [(seq,pos,source,int(source>=0)) for seq,pos,source,_ in rows]
    ids,pos,labels,mask,learn = previous.batch(samples,[EOS])
    foil = np.array([r[3]+1 for r in rows],np.int32)
    if np.any((learn==1) & ((foil<3) | (foil>pos[:,0]) | (foil==labels[:,0]))):
        raise ValueError("Invalid competing span")
    # Drop lexical vectors, never the underlying token IDs or copy targets.
    index = np.arange(ids.shape[1])
    interior = (index>=2) & (index<np.array([s for _,s,_,_ in rows])[:,None])
    keep = (~interior | (rng.random(ids.shape)>=.15)).astype(np.float32)
    return ids,pos,labels,mask,learn,foil,keep


def update(mx,net,step,rng,rows,rate):
    ids,pos,labels,mask,learn,foil,keep = batch(rows,rng)
    loss,norm = step(mx.array(rate),mx.array(ids),net.embeddings,
                     *map(mx.array,(pos,labels,mask,learn,foil,keep)))
    mx.eval(loss,norm,net.update.parameters())
    if not math.isfinite(loss.item()+norm.item()):
        raise ArithmeticError("Nonfinite update")
    return loss.item(),int(mask.sum())


def check(mx,net,examples):
    proof = optimizer.check(mx,net)
    for source in (True,False):
        seq,start,_,_ = next(r for r in examples if (r[2]>=0)==source)
        prompt = seq[:start+1].tolist()
        x = mx.array([prompt+suffix for suffix in ([8,9,10],[12,13,14])])
        logits,_ = net(x)
        if (mx.max(mx.abs(logits[0,:start+1]-logits[1,:start+1])).item()>.01
                or not mx.isfinite(logits).all().item()
                or mx.max(mx.abs(mx.exp(logits).sum(-1)-1)).item()>1e-4):
            raise ValueError("Invalid probabilities or future leakage")
        cache = None
        for i,j in ((0,start),(start,start+1),(start+1,start+2),(start+2,start+4)):
            last,cache = net(x[:,i:j],cache,only_last=True)
            if mx.max(mx.abs(mx.exp(last[:,0])-mx.exp(logits[:,j-1]))).item()>.025:
                raise ValueError("Cached predictions differ")
    return proof


def run(mx,planner,examples,path,smoke):
    from model.nano.engine import rate
    from .network import Decoder
    base = parent.load()
    mx.random.seed(prepare.SEED)
    rng = np.random.default_rng(prepare.SEED)
    net = Decoder(base)
    mx.eval(net.update.parameters())
    step,opt = optimizer.fit_step(mx,net)
    if smoke:
        before,original = net.update.query.weight,net.embeddings
        indices = np.linspace(0,len(examples)-1,num=BATCH,dtype=int)
        loss,_ = update(mx,net,step,rng,[examples[i] for i in indices],RATE)
        if not (net.update.query.weight!=before).any().item() or (net.embeddings!=original).any().item():
            raise ValueError("Wrong update boundary")
        print("Verified mixed batch",loss,check(mx,net,examples))
        return
    order = list(budget.schedule([len(row[0]) for row in examples],batch=BATCH,epochs=EPOCHS,seed=prepare.SEED))
    targets = sum(len(seq)-pos-1 for seq,pos,*_ in examples)
    print(net.counts(),len(order),"steps",flush=True)
    mx.reset_peak_memory()
    start = perf_counter()
    curve,losses,tokens = [],[],0
    for i,(epoch,ids) in enumerate(order):
        if i%16==0:
            planner.before_load()
        loss,n = update(mx,net,step,rng,[examples[j] for j in ids],RATE*rate(i,len(order))/.0005)
        losses.append(loss)
        tokens += n
        if i+1==len(order) or order[i+1][0]!=epoch:
            if tokens!=targets*(epoch+1):
                raise ValueError("Missing supervision")
            curve.append(dict(epoch=epoch+1,steps=i+1,loss=sum(losses)/len(losses),targets=tokens))
            print(curve[-1],flush=True)
            losses.clear()
    mx.eval(opt.state)
    seconds,peak = perf_counter()-start,mx.get_peak_memory()
    if opt.step.item()!=len(order):
        raise ValueError("Incomplete run")
    proof = check(mx,net,examples)
    net.update.save_weights(str(path))
    return dict(curve=curve,order=public.digest(order),seconds=seconds,peak_mlx_bytes=peak,
                weights=digest(path),bytes=path.stat().st_size,verified=proof)


def main(smoke=False,reproduce=False):
    if not (smoke or reproduce) and (FIT.exists() or PIN.exists()):
        raise FileExistsError("Original fit already present")
    stamp = identity()
    examples = prepare.training()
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
            record = run(mx,planner,examples,stage/"model.safetensors",smoke)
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
