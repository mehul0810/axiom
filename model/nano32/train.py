"""Fit one prefix model with the frozen Nano embeddings. No evaluation items are loaded."""
import argparse
from importlib.metadata import version
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from axiom_resources import Planner, model_session
from evals import public
from evals.nano12_controls import save
from model.nano.tokenizer import EOS
from model.nano11.sources import digest
from model.nano31 import runtime as parent, train as previous
from model.nano_lab import budget, storage
from . import prepare

FIT = prepare.RUN/"fit"
PIN = prepare.HERE/"fit.json"
BATCH, EPOCHS, RATE = 32,8,.001


def identity():
    pin = parent.verify()
    files = [Path(__file__),prepare.PIN,prepare.PLAN,parent.PIN,prepare.HERE/"network.py",
             Path(previous.__file__),Path(budget.__file__),prepare.ROOT/"model/nano/engine.py"]
    return dict(files=prepare.files(files),parent=pin["weights"],trunk=pin["parent"],
                batch=BATCH,epochs=EPOCHS,peak=RATE,seed=prepare.SEED,mlx=version("mlx"))


def alphabet(examples):
    return sorted({int(token) for seq,pos,source,learn in examples if learn and source<0
                   for token in seq[pos+1:]} | {EOS})


def batch(rows,symbols):
    """Place generation labels first and source offsets after the generation alphabet."""
    lookup = {s:i for i,s in enumerate(symbols)}
    b = len(rows)
    size = max(len(seq) for seq,*_ in rows)
    length = max(len(seq)-pos-1 for seq,pos,*_ in rows)
    ids = np.zeros((b,32*((size+31)//32)),np.int32)
    pos = np.zeros((b,max(8,8*((length+7)//8))),np.int32)
    labels,mask,learn = np.zeros_like(pos),np.zeros_like(pos,np.float32),np.zeros(b,np.float32)
    for i,(seq,start,source,update) in enumerate(rows):
        ids[i,:len(seq)] = seq
        learn[i] = update
        if not update:
            if len(seq)!=start+1:
                raise ValueError("Rehearsal target present")
            continue
        if seq[-1]!=EOS:
            raise ValueError("Missing end marker")
        for j,token in enumerate(seq[start+1:]):
            mask[i,j],pos[i,j] = 1,start+j
            if source>=0 and token!=EOS:
                if source+j>=start or seq[source+j]!=token:
                    raise ValueError("Incorrect source")
                labels[i,j] = len(symbols)+source+j
            else:
                labels[i,j] = lookup[int(token)]
    return ids,pos,labels,mask,learn


def step_batch(mx,net,step,rows,symbols,lr):
    ids,pos,labels,valid,learn = batch(rows,symbols)
    loss,norm = step(mx.array(lr),mx.array(ids),net.base.base.embed.weight,
                     mx.array(pos),mx.array(labels),mx.array(valid),mx.array(learn))
    mx.eval(loss,norm,net.update.parameters())
    if not math.isfinite(loss.item()+norm.item()):
        raise ArithmeticError("Nonfinite update")
    return loss.item(),int(valid.sum())


def check(mx,net,examples):
    verified = previous.check(mx,net)
    for source_mode in (True,False):
        seq,start,_,_ = next(row for row in examples if row[3] and (row[2]>=0)==source_mode)
        x = mx.array([seq.tolist(),seq[:start+1].tolist()+[0]*(len(seq)-1-start)])
        out,_ = net(x)
        if mx.max(mx.abs(out[0,:start+1]-out[1,:start+1])).item()>.01:
            raise ValueError("Future answer leakage")
        cache = None
        for i,j in ((0,start+1),(start+1,start+2),(start+2,len(seq))):
            last,cache = net(x[:,i:j],cache,only_last=True)
            diff = mx.abs(mx.exp(last[:,0])-mx.exp(out[:,j-1]))
            if diff.max().item()>.025:
                raise ValueError("Inconsistent prefix cache")
    return verified


def run(mx,planner,examples,path,smoke):
    from model.nano.engine import rate
    from .network import Decoder
    base = parent.load()
    symbols = alphabet(examples)
    mx.random.seed(prepare.SEED)
    net = Decoder(base,symbols)
    mx.eval(net.update.parameters())
    step,opt = previous.fit_step(mx,net)
    if smoke:
        before = net.update.write.weight
        original = base.base.embed.weight
        sample = [examples[i] for i in range(0,len(examples),len(examples)//BATCH)]
        loss,_ = step_batch(mx,net,step,sample,symbols,RATE)
        if (not (before!=net.update.write.weight).any().item()
                or (base.base.embed.weight!=original).any().item()):
            raise ValueError("Wrong optimization boundary")
        print("One batch verified",loss,check(mx,net,examples))
        return
    schedule = list(budget.schedule([len(row[0]) for row in examples],batch=BATCH,
                                    epochs=EPOCHS,seed=prepare.SEED))
    mx.reset_peak_memory()
    start = perf_counter()
    losses, curve, tokens = [], [], 0
    print("Training",net.counts(),len(schedule),"steps",flush=True)
    for i,(epoch,indices) in enumerate(schedule):
        if i%16==0:
            planner.before_load()
        lr = RATE*rate(i,len(schedule))/.0005
        loss,count = step_batch(mx,net,step,[examples[j] for j in indices],symbols,lr)
        losses.append(loss)
        tokens += count
        if i+1==len(schedule) or schedule[i+1][0]!=epoch:
            curve.append(dict(epoch=epoch+1,steps=i+1,loss=sum(losses)/len(losses),targets=tokens))
            print(curve[-1],flush=True)
            losses.clear()
    mx.eval(opt.state)
    seconds,peak = perf_counter()-start,mx.get_peak_memory()
    if opt.step.item()!=len(schedule):
        raise ValueError("Incomplete training")
    verified = check(mx,net,examples)
    net.update.save_weights(str(path))
    return dict(curve=curve,order=public.digest(schedule),seconds=seconds,peak_mlx_bytes=peak,
                weights=digest(path),bytes=path.stat().st_size,verified=verified,symbols=symbols)


def main(smoke=False,reproduce=False):
    if not (smoke or reproduce) and (FIT.exists() or PIN.exists()):
        raise FileExistsError("Refusing to overwrite the original fit")
    stamp = identity()
    examples = prepare.training()
    prepare.RUN.mkdir(parents=True,exist_ok=True,mode=0o700)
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
        record["identity"] = stamp
        if stamp!=identity():
            raise ValueError("Inputs changed during training")
        if reproduce:
            first = json.loads(PIN.read_text())
            if any(first[k]!=record[k] for k in ("identity","order","weights","verified","symbols")):
                raise ValueError("Reproduction differs")
            print("Reproduced weights and schedule")
            return
        save(stage/"record.json",record)
        stage.rename(FIT)
        save(PIN,record)
        print("Frozen",record["weights"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--smoke",action="store_true")
    action.add_argument("--reproduce",action="store_true")
    main(**vars(parser.parse_args()))
