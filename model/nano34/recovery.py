"""Calibrate one alternative CPU-trained residual and load it over the 3.3 distribution."""
import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from axiom_resources import Planner,model_session
from evals import public
from evals.nano12_controls import save
from model.nano import __main__ as nano
from model.nano.tokenizer import ASSISTANT,EOS
from model.nano11.sources import digest
from model.nano33 import runtime as parent
from . import evidence,prepare,refit

PLAN = refit.PLAN
PIN = prepare.HERE/"recovery.json"
LIMIT = 256


def verified_fit():
    stored = json.loads(refit.PIN.read_text())
    if (stored["inputs"]!=refit.inputs() or stored["weights"]!=digest(refit.MODEL)
            or stored!=json.loads((refit.FIT/"record.json").read_text())):
        raise ValueError("Different recovery weights or training inputs")
    return stored


def tensors():
    with np.load(refit.MODEL,allow_pickle=False) as data:
        weights = dict(data)
    meta = json.loads(weights.pop("metadata").tobytes())
    for layout in meta["layout"].values():
        varying = [tuple(alphabet) for alphabet in layout if len(alphabet)>1]
        if len(set(varying))!=len(varying):
            raise ValueError("Ambiguous token columns in recovery layout")
    return meta,weights


def identity(calibration):
    fit = verified_fit()
    base = parent.verify()
    if (calibration["rows"]!=sum(json.loads(prepare.PIN.read_text())["calibration"]["counts"].values())
            or not 0<calibration["floor"]<=1 or calibration["decisive"]<1):
        raise ValueError("Invalid calibration")
    paths = [Path(__file__),PLAN,prepare.PIN,refit.PIN,parent.PIN,Path(refit.__file__),Path(evidence.__file__)]
    return dict(weights=public.digest([fit["weights"],calibration]),residual=fit["weights"],
                parent=base["weights"],calibration=calibration,files=prepare.files(paths),
                counts=dict(total=base["counts"]["total"]+fit["parameters"]+1,trained=fit["parameters"]+1),
                checkpoint_bytes=fit["bytes"],shared_bytes=base["shared_bytes"]+base["checkpoint_bytes"])


def verify():
    record = json.loads(PIN.read_text())
    if record!=identity(record["calibration"]):
        raise ValueError("Changed recovery checkpoint")
    return record


def calibrate(mx,model,meta,weights,planner):
    """Only the independent calibration stories inform the confidence floor."""
    groups = prepare.load("calibration")
    examples = prepare.align(groups)[0]
    proposals = [(*evidence.propose(q,meta["idf"],weights),a) for g in groups for k,q,a,b in g]
    if len(proposals)!=len(examples):
        raise ValueError("Incomplete calibration")
    winners = []
    stats = Counter()
    for j in range(0,len(examples),16):
        planner.before_load()
        rows = examples[j:j+16]
        ids = np.zeros((len(rows),max(len(x) for x,*_ in rows)),np.int32)
        for i,(x,*_) in enumerate(rows):
            ids[i,:len(x)] = x
        guesses = model(mx.array(ids))[0].argmax(-1).tolist()
        for i,((seq,n,*_),out) in enumerate(zip(rows,guesses,strict=True)):
            result,p,a = proposals[j+i]
            older = out[n:len(seq)-1]==seq[n+1:].tolist()
            hit = result==a
            stats.update(rows=1,parent=int(older),reader=int(hit),decisive=int(hit!=older))
            if hit and not older:
                winners.append(p)
    if not winners:
        raise ValueError("No demonstrated preference over the parent")
    return dict(stats,floor=round(float(np.quantile(winners,.05)),7))


class Decoder:
    def __init__(self,base,meta,weights,floor):
        self.base,self.meta,self.weights,self.floor = base,meta,weights,floor
        self.tok = nano.Tokenizer()
        # Bound retained prompt state to this model instance and a small recent batch.
        self.proposal = lru_cache(maxsize=32)(self.predict)

    def predict(self,prompt):
        text = self.tok.decode(prompt)
        features,numbers = evidence.terms(text)
        routing = evidence.matrix(self.meta["routes"],[features])[0]@self.weights["route"]
        if routing[2]>.55 and numbers>=2:
            return evidence.program(self.meta,self.weights,features)
        if routing[1]<.50 or "?" not in text:
            return ()
        word,p = evidence.propose(text,self.meta["idf"],self.weights)
        if word and p>=self.floor:
            return (*self.tok.encode(" "+word),EOS)
        if "w:unknown" in features:
            return (*self.tok.encode("unknown"),EOS)
        return ()

    def __call__(self,ids,cache=None,only_last=False):
        import mlx.core as mx
        old,state = self.base(ids,cache,only_last=only_last)
        tokens = state[0][0][0][-1][2]
        b,t = old.shape[:2]
        start = tokens.shape[1]-t
        if start>=LIMIT:
            return old,state
        targets = np.full((b,t),-1,np.int32)
        for i,row in enumerate(tokens[:,:LIMIT].tolist()):
            if ASSISTANT not in row:
                continue
            marker = row.index(ASSISTANT)
            if marker<2:
                continue
            out = self.proposal(tuple(row[2:marker]))
            lo,hi = max(start,marker),min(marker+len(out),start+t,LIMIT)
            if hi>lo:
                targets[i,lo-start:hi-start] = out[lo-marker:hi-marker]
        if targets.max()<0:
            return old,state
        y = mx.array(targets)
        votes = mx.arange(old.shape[-1])==y[:,:,None]
        updated = mx.log(mx.maximum(.02*mx.exp(old)+.98*votes,1e-30))
        return mx.where((y>=0)[:,:,None],updated,old),state


def load():
    record = verify()
    result = Decoder(parent.load(),*tensors(),record["calibration"]["floor"])
    if verify()!=record:
        raise ValueError("Changed model while loading")
    return result


def seal():
    verified_fit()
    meta,weights = tensors()
    planner = Planner("eco")
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7*1024**3)
        mx.set_cache_limit(512*1024**2)
        base = parent.load()
        calibration = calibrate(mx,base,meta,weights,planner)
        net = Decoder(base,meta,weights,calibration["floor"])
        for q in (prepare.load("calibration")[0][0][1],prepare.coding.training()[0][0]):
            ids = nano.prompt_ids(net.tok,q,32)
            y = mx.array([ids+[37,41],ids+[12,23]])
            full = net(y)[0]
            if (not mx.isfinite(full).all().item() or mx.max(mx.abs(mx.exp(full).sum(-1)-1)).item()>1e-4
                    or mx.max(mx.abs(full[0,:len(ids)]-full[1,:len(ids)])).item()>.01):
                raise ValueError("Invalid probabilities or future leakage")
            cache = None
            for i,j in ((0,len(ids)),(len(ids),len(ids)+1),(len(ids)+1,len(ids)+2)):
                last,cache = net(y[:,i:j],cache,only_last=True)
                if mx.max(mx.abs(mx.exp(full[:,j-1])-mx.exp(last[:,0]))).item()>.025:
                    raise ValueError("Cache mismatch")
    record = identity(calibration)
    if not PIN.exists():
        save(PIN,record)
    if record!=verify():
        raise ValueError("Calibration changed")
    print("Verified",record["weights"],calibration)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-tokens",type=int,default=96)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--calibrate",action="store_true")
    group.add_argument("--check",action="store_true")
    group.add_argument("--ask")
    args = parser.parse_args()
    if not 1<=args.max_tokens<=384:
        parser.error("Choose a limit from 1 through 384.")
    try:
        if args.calibrate:
            seal()
        elif args.check:
            print("Nano 3.4r experiment",verify()["weights"])
        else:
            tok = nano.Tokenizer()
            ids = nano.prompt_ids(tok,args.ask,args.max_tokens)
            with model_session("nano",mode="eco"):
                import mlx.core as mx
                mx.set_default_device(mx.gpu)
                answer,stop = nano.generate(mx,load(),tok,ids,args.max_tokens)
            print(answer or "[empty answer]")
            if not stop:
                print("[token limit reached]")
    except (FileNotFoundError,ValueError) as exc:
        parser.error("Missing local checkpoint. See model/nano34/README.md."
                     if isinstance(exc,FileNotFoundError) else str(exc))
