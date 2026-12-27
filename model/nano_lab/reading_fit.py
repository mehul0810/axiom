"""Matched next-token and pairwise objectives on previously verified modern reading lessons."""
from collections import Counter
from importlib.metadata import version
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from axiom_resources import Planner,model_session
from model.nano.data import BASE,ROOT
from model.nano.tokenizer import EOS,Tokenizer
from model.nano11.sources import digest
from model.nano21 import apple
from model.nano29 import runtime
from model.nano_lab import budget,curriculum,encoding,reading_pairs,storage

HERE = Path(__file__).parent
PIN = HERE/"reading_fit.json"
RUN = BASE/"experiment29/reading"
FIT = RUN/"fit"
SEED, BATCH, LR = 2941,8,.00035


def identity():
    paths = [Path(m.__file__) for m in (budget,curriculum,encoding,reading_pairs)]
    paths.extend((Path(__file__),runtime.HERE/"data.json",runtime.PIN,ROOT/"evals/reading_baseline.json",
                  ROOT/"evals/reading_samples.json",ROOT/"model/nano/engine.py",HERE/"READING_PLAN.md"))
    return dict(parent=runtime.verify()["parent"],seed=SEED,batch=BATCH,peak_lr=LR,mlx=version("mlx"),
                files={str(p.relative_to(ROOT)):digest(p) for p in paths})


def path(key):
    if key not in ("copy","contrast"):
        raise ValueError("Unknown reading objective")
    return FIT/(key+".safetensors")


def verify():
    record = json.loads(PIN.read_text())
    if (record["identity"]!=identity() or record!=json.loads((FIT/"record.json").read_text())
            or any(digest(path(k))!=v["weights"] for k,v in record["arms"].items())):
        raise ValueError("Mismatched reading experiment")
    return record


class Decoder:
    """One additional decoder block, no options, lookups, thresholds or task detection."""
    def __init__(self,base,layer):
        self.base,self.layer = base,layer
        self.embed,self.dtype = base.embed,base.dtype

    def hidden(self,ids,cache=None,only_last=False):
        h,states = self.base.hidden(ids,None if cache is None else cache[:-1])
        y,kv = self.layer(h,None if cache is None else cache[-1])
        return (y[:,-1:] if only_last else y),states+[kv]

    def __call__(self,ids,cache=None,only_last=False):
        y,states = self.hidden(ids,cache,only_last)
        return y@self.embed.weight.astype(self.dtype).T,states


def load(key):
    import mlx.core as mx
    from model.nano.model import Block
    record = verify()
    base = apple.language(runtime.PARENT,record["identity"]["parent"])
    layer = Block()
    layer.load_weights(str(path(key)),strict=True)
    layer.eval()
    mx.eval(layer.parameters())
    if verify()!=record:
        raise ValueError("Changed trial during load")
    return Decoder(base,layer),dict(weights=record["arms"][key]["weights"],parent=digest(runtime.PARENT))


def loss_terms(mx,nll,target,mask):
    """Only correct answers receive token CE. Rank complete answers excluding EOS."""
    pos = mask[::2]
    token_loss = (nll[::2]*pos).sum()/pos.sum()
    words = mask*(target!=EOS)
    cost = (nll*words).sum(-1)/words.sum(-1)
    ranking = mx.logaddexp(0.,cost[::2]-cost[1::2]).mean()
    return token_loss,ranking


def trainer(mx,layer,contrast):
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_map
    opt = optim.AdamW(LR,betas=[.9,.95],weight_decay=.01)
    opt.init(layer.trainable_parameters())
    state = [layer.state,opt.state]

    def objective(h,weight,positions,target,valid):
        states,_ = layer(h,None)
        selected = states[mx.arange(h.shape[0])[:,None],positions]
        logits = (selected@weight.T).astype(mx.float32)
        nll = nn.losses.cross_entropy(logits,target)
        token,ranking = loss_terms(mx,nll,target,valid)
        return 32.*(token+float(contrast)*ranking)

    grad = nn.value_and_grad(layer,objective)

    def update(h,weight,positions,target,valid,rate):
        opt.learning_rate = rate
        loss,gradient = grad(h,weight,positions,target,valid)
        clipped,norm = optim.clip_grad_norm(tree_map(lambda x:x/32.,gradient),1.)
        opt.update(layer,clipped)
        return loss/32.,norm
    return mx.compile(update,inputs=state,outputs=state),opt


def train_arm(mx,base,planner,key,groups,schedule,folder):
    from mlx.utils import tree_flatten
    from model.nano.engine import rate
    from model.nano.model import Block
    from model.nano29.check import check
    mx.random.seed(SEED)
    layer = Block()
    # Exact identity at initialization, including both residual branches.
    for proj in (layer.out,layer.down):
        proj.weight = mx.zeros_like(proj.weight)
    step,opt = trainer(mx,layer,key=="contrast")
    positives = foils = 0
    for i,(_,indices) in enumerate(schedule):
        if i%16==0:
            planner.before_load()
        x,pos,target,valid = reading_pairs.batch([groups[j] for j in indices])
        h,_ = base.hidden(mx.array(x[:,:-1]))
        if i==0 and (layer(h,None)[0]!=h).any().item():
            raise ValueError("Nonidentity initialization")
        lr = LR*rate(i,len(schedule))/.0005
        loss,norm = step(h,base.embed.weight,mx.array(pos),mx.array(target),mx.array(valid),mx.array(lr))
        mx.eval(loss,norm,layer.parameters(),opt.state)
        if not math.isfinite(loss.item()+norm.item()):
            raise ArithmeticError("Nonfinite optimization")
        positives += int(valid[::2].sum())
        foils += int(valid[1::2].sum())
        if i%50==0:
            print(key,i+1,"of",len(schedule),positives,"positive targets",flush=True)
    if opt.step.item()!=len(schedule) or positives!=foils:
        raise ValueError("Unmatched objectives")
    check(mx,Decoder(base,layer),groups[0][0].tolist())
    file = folder/path(key).name
    layer.save_weights(str(file))
    return dict(weights=digest(file),steps=len(schedule),targets=positives,
                parameters=base.count()+sum(v.size for _,v in tree_flatten(layer.parameters())))


def main():
    from evals import reading_collect as pipeline,public
    from evals.nano12_controls import save
    from model.nano29 import prepare
    if PIN.exists() or FIT.exists():
        raise FileExistsError(FIT)
    stamp = identity()
    choice = pipeline.decision()
    groups = list(reading_pairs.contrasts(prepare.read()["train_language"]))
    if len(groups)!=1888:
        raise ValueError("Expected all verified training pairs")
    encoded = reading_pairs.encode(Tokenizer(),groups)
    lengths = [max(map(len,g)) for g in encoded]
    schedule = list(budget.schedule(lengths,batch=BATCH,epochs=1,seed=SEED))
    record = dict(identity=stamp,objective=choice,groups=Counter(k for k,_ in groups),
                  data=public.digest(groups),schedule=public.digest(schedule),arms={})
    storage.require_space(RUN,96*1024**2)
    planner = Planner("eco")
    with TemporaryDirectory(dir=RUN) as tmp:
        folder = Path(tmp)/"fit"
        folder.mkdir()
        with model_session("training",planner=planner):
            import mlx.core as mx
            mx.set_default_device(mx.gpu)
            mx.set_memory_limit(7*1024**3)
            mx.set_cache_limit(512*1024**2)
            base = apple.language(runtime.PARENT,stamp["parent"])
            for k in (pipeline.TRIALS if choice=="contrast" else pipeline.TRIALS[:1]):
                result = train_arm(mx,base,planner,k,encoded,schedule,folder)
                record["arms"][k] = result
        if stamp!=identity():
            raise ValueError("Changed training inputs")
        (folder/"record.json").write_text(json.dumps(record))
        folder.rename(FIT)
    save(PIN,record)
    print("Verified",verify()["arms"])


if __name__=="__main__":
    main()
