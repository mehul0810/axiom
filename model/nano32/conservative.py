"""Reproduce or verify the independent retention trial and its training-only confidence filter."""
import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from axiom_resources import Planner, model_session
from evals.nano12_controls import save
from model.nano11.sources import digest
from model.nano31 import runtime as parent
from model.nano_lab import storage
from . import prepare, recovery_data as data, train

FIT = prepare.RUN/"retention_fit"
MODEL = FIT/"model.safetensors"
SUPPORT = FIT/"support.npy"
PIN = prepare.HERE/"retention_candidate.json"
BUCKETS = 1<<19
DISTANCES = (1,2,3)


def support(examples):
    """Count prompt frequency, once per token pair regardless of repetitions or distance."""
    counts = [Counter(),Counter()]
    for seq,n,_,update in examples:
        prompt = list(map(int,seq[2:n]))
        counts[update].update({1+a*16384+b for d in DISTANCES for a,b in zip(prompt,prompt[d:])})
    # Store full signed IDs. Any hash collision abstains, never transferring one pair's vote.
    table = np.zeros(BUCKETS,dtype=np.int32)
    collision = np.iinfo(np.int32).min
    for i,items in enumerate(counts):
        for key,count in items.items():
            if count>=32 and key not in counts[1-i]:
                bucket = (key*2654435761 % (1<<32)) >> 13
                table[bucket] = (key if i else -key) if table[bucket]==0 else collision
    table[table==collision] = 0
    return table


def qualified(mx,ids,boundary,table):
    ids = ids.astype(mx.int32)
    visible = mx.arange(ids.shape[1])[None,:]<boundary[:,None]
    yes,no = mx.zeros_like(visible),mx.zeros_like(visible)
    for d in DISTANCES:
        if ids.shape[1]<=d+2:
            continue
        left = mx.pad(ids[:,:-d],[(0,0),(d,0)])
        keys = 1+left*16384+ids
        buckets = (keys.astype(mx.uint32)*mx.array(2654435761,mx.uint32)) >> 13
        found = table[buckets]
        valid = visible & (mx.arange(ids.shape[1])[None,:]>=2+d)
        yes = yes | (valid & (found==keys))
        no = no | (valid & (found==-keys))
    return (yes.sum(-1)>=2) & ~no.any(-1)


def decoder(base,symbols,table):
    import mlx.core as mx
    from .network import Decoder,Update

    class Supported(Update):
        def features(self,ids,weight):
            h,boundary,score = super().features(ids,weight)
            ok = qualified(mx,ids,boundary,self._support)
            return h,boundary,mx.where(ok,score,0.)

    class RetentionDecoder(Decoder):
        def __init__(self):
            self.base = base
            self.update = Supported(symbols)
            self.update._support = mx.array(table)
    return RetentionDecoder()


def sources():
    paths = [Path(__file__),data.PIN,data.PLAN,prepare.HERE/"network.py",
             Path(train.__file__),parent.PIN,prepare.HERE/"__main__.py"]
    return prepare.files(paths)


def verify():
    record = json.loads(PIN.read_text())
    if (record!=json.loads((FIT/"record.json").read_text()) or record["files"]!=sources()
            or record["parent"]!=parent.verify()["weights"] or digest(MODEL)!=record["weights"]
            or digest(SUPPORT)!=record["support"]):
        raise ValueError("Changed retention trial or parent")
    return record


def build(path,table,symbols):
    import mlx.core as mx
    net = decoder(parent.load(),symbols,table)
    net.update.load_weights(str(path),strict=True)
    net.update.eval()
    mx.eval(net.update.parameters())
    return net


def load():
    record = verify()
    net = build(MODEL,np.load(SUPPORT,allow_pickle=False),record["symbols"])
    if record["counts"]!=net.counts() or record!=verify():
        raise ValueError("Inconsistent retention decoder")
    return net


def fit(reproduce=False):
    if not reproduce and (FIT.exists() or PIN.exists()):
        raise FileExistsError("Refusing to overwrite the retention trial")
    stamp = sources()
    identity = train.identity()
    examples = data.training()
    table = support(examples)
    storage.require_space(prepare.RUN,96*1024**2)
    planner = Planner("eco")
    with TemporaryDirectory(dir=prepare.RUN) as temp:
        stage = Path(temp)/"model"
        stage.mkdir()
        path = stage/MODEL.name
        np.save(stage/SUPPORT.name,table,allow_pickle=False)
        with model_session("training",planner=planner):
            import mlx.core as mx
            mx.set_default_device(mx.gpu)
            mx.set_memory_limit(7*1024**3)
            mx.set_cache_limit(512*1024**2)
            record = train.run(mx,planner,examples,path,False)
            checked = train.check(mx,build(path,table,record["symbols"]),examples)
        if (record["verified"]!=checked or stamp!=sources() or identity!=train.identity()
                or record["curve"][-1]["steps"]!=train.EPOCHS*((len(examples)+train.BATCH-1)//train.BATCH)):
            raise ValueError("Incomplete run or inconsistent sources")
        record.update(identity=identity,files=stamp,parent=identity["parent"],support=digest(stage/SUPPORT.name),
                      counts=checked["counts"],checkpoint_bytes=record["bytes"]+(stage/SUPPORT.name).stat().st_size,
                      positive=int((table>0).sum()),negative=int((table<0).sum()))
        if reproduce:
            first = verify()
            if any(record[k]!=first[k] for k in record if k not in ("seconds","peak_mlx_bytes")):
                raise ValueError("Retention reproduction differs")
            print("Reproduced weights, support and schedule")
            return
        save(stage/"record.json",record)
        stage.rename(FIT)
        save(PIN,record)
        print("Frozen",verify()["weights"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fit",action="store_true")
    mode.add_argument("--reproduce",action="store_true")
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--ask")
    parser.add_argument("--max-tokens",type=int,default=96)
    args = parser.parse_args()
    if args.fit or args.reproduce:
        fit(args.reproduce)
    else:
        try:
            if args.check:
                print("Nano 3.2r",verify()["counts"],verify()["weights"])
            else:
                from model.nano import __main__ as nano
                if not 1<=args.max_tokens<=384:
                    parser.error("Choose a limit from 1 through 384.")
                tok = nano.Tokenizer()
                ids = nano.prompt_ids(tok,args.ask,args.max_tokens)
                with model_session("nano",mode="eco"):
                    import mlx.core as mx
                    mx.set_default_device(mx.gpu)
                    answer,stop = nano.generate(mx,load(),tok,ids,args.max_tokens)
                print(answer or "[empty answer]")
                if not stop:
                    print("[token limit reached]")
        except FileNotFoundError:
            parser.error("Missing local Nano files. See model/nano32/README.md.")
        except ValueError as error:
            parser.error(str(error))
