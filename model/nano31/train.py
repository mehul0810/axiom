"""Train only the new residual, with a prompt-level constraint on the replay split."""
import argparse
from importlib.metadata import version
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from axiom_resources import Planner, model_session
from evals import public
from evals.nano12_controls import save
from model.nano import __main__ as nano
from model.nano11.sources import digest
from model.nano30 import runtime as parent, measure
from model.nano_lab import budget, storage
from . import prepare

FIT = prepare.RUN/"fit"
PIN = prepare.HERE/"fit.json"
BATCH, EPOCHS, RATE = 16, 6, .0006


def identity():
    pin = parent.verify()
    paths = [Path(__file__), prepare.PIN, prepare.PLAN, parent.PIN, prepare.HERE/"network.py"]
    paths.extend(prepare.ROOT/f"model/{name}.py" for name in (
        "nano/engine", "nano_lab/budget", "nano_lab/encoding", "nano_lab/curriculum",
        "nano_lab/engine", "nano30/network", "nano30/measure", "nano30/prepare"))
    return dict(files=prepare.files(paths), parent=pin["weights"], trunk=pin["parent"],
                batch=BATCH,epochs=EPOCHS,peak=RATE,seed=prepare.SEED,mlx=version("mlx"))


def fit_step(mx, net):
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_map
    params = net.update.trainable_parameters()
    if "_numbers" in params:
        raise ValueError("Ordinal features must be fixed")
    opt = optim.AdamW(RATE, betas=[.9,.95], weight_decay=.01)
    opt.init(params)
    state = [net.update.state, opt.state]
    grad = nn.value_and_grad(net.update, lambda *args: 32*net.update.objective(*args))

    def step(rate, *args):
        opt.learning_rate = rate
        loss, grads = grad(*args)
        clipped, norm = optim.clip_grad_norm(tree_map(lambda x:x/32., grads), 1.)
        opt.update(net.update, clipped)
        return loss/32., norm
    return mx.compile(step, inputs=state, outputs=state), opt


def update(mx, net, step, rows, lr):
    seqs, source, learn = zip(*rows, strict=True)
    x, ix, y, valid = measure.batch(seqs)
    ids = mx.array(x)
    z, _ = net.base.hidden(ids)
    loss, norm = step(mx.array(lr), z, ids, net.base.embed.weight, mx.array(ix), mx.array(y),
                      mx.array(valid), mx.array(source), mx.array(learn))
    mx.eval(loss, norm, net.update.parameters())
    if not math.isfinite(loss.item()+norm.item()):
        raise ArithmeticError("Nonfinite update")
    return loss.item(), sum(int(n) for n,active in zip(valid.sum(1),learn) if active)


def check(mx, net):
    """Compare cached and full prediction and ensure prefix and prose invariance."""
    tok = nano.Tokenizer()
    ids = nano.prompt_ids(tok, "Start with 8, add 4. Reply with just the integer.", 32)
    ids += tok.encode("12")
    x = mx.array([ids, ids[:-1]+[12]])
    logits, _ = net(x)
    if (not mx.isfinite(logits).all().item() or mx.max(mx.abs(mx.exp(logits).sum(-1)-1)).item()>1e-4
            or mx.max(mx.abs(logits[0,:-1]-logits[1,:-1])).item()>.01):
        raise ValueError("Invalid probability or causal boundary")
    cut = ids.index(nano.ASSISTANT)
    baseline = net.base(x)[0]
    if mx.max(mx.abs(logits[:,:cut]-baseline[:,:cut])).item()>1e-6:
        raise ValueError("Prose logits changed")
    cached = None
    start = 0
    for end in (2, cut, cut+1, len(ids)):
        out, cached = net(x[:,start:end], cached, only_last=True)
        a,b = mx.exp(out[:,0]), mx.exp(logits[:,end-1])
        if mx.max(mx.abs(a-b)).item()>.025 or (a.argmax(-1)!=b.argmax(-1)).any().item():
            raise ValueError(f"Incremental prediction mismatch at {end}")
        start = end
    return dict(length=len(ids),counts=net.counts())


def run(mx, planner, examples, dev, path, smoke):
    from model.nano.engine import rate
    from .network import Decoder
    base = parent.load()
    mx.random.seed(prepare.SEED)
    net = Decoder(base)
    mx.eval(net.update.parameters())
    step, opt = fit_step(mx, net)
    if smoke:
        initial = net.update.output.block.out.weight
        original = base.tail.output.block.out.weight
        batch = [examples[i] for i in (0,2,5,10,1536,1700,2700,3072,3140,3500,3840,3890,4300,4999,5100,5887)]
        loss,_ = update(mx,net,step,batch,RATE)
        if (not (net.update.output.block.out.weight!=initial).any().item()
                or (base.tail.output.block.out.weight!=original).any().item()):
            raise ValueError("Wrong optimization boundary")
        print("One batch verified",loss,check(mx,net))
        return
    schedule = list(budget.schedule([len(x) for x,_,_ in examples],batch=BATCH,epochs=EPOCHS,seed=prepare.SEED))
    mx.reset_peak_memory()
    start = perf_counter()
    losses, curve, tokens = [], [], 0
    print("Training",net.counts(),len(schedule),"steps",flush=True)
    for i,(epoch,indices) in enumerate(schedule):
        if i%16==0:
            planner.before_load()
        loss, count = update(mx,net,step,[examples[j] for j in indices],RATE*rate(i,len(schedule))/.0005)
        losses.append(loss)
        tokens += count
        if i+1==len(schedule) or schedule[i+1][0]!=epoch:
            curve.append(dict(epoch=epoch+1,steps=i+1,loss=sum(losses)/len(losses),answer_tokens=tokens))
            print(curve[-1],flush=True)
            losses.clear()
    mx.eval(opt.state)
    seconds, peak = perf_counter()-start, mx.get_peak_memory()
    if opt.step.item()!=len(schedule):
        raise ValueError("Incomplete training")
    verified = check(mx,net)
    net.update.save_weights(str(path))
    development = {}
    for name, model in (("base",base),("constrained",net),("full",net)):
        net.full = name=="full"
        development[name] = measure.development(mx,model,nano.Tokenizer(),*dev,planner)
        print(name,development[name],flush=True)
    net.full = False
    return dict(curve=curve, order=public.digest(schedule), seconds=seconds, peak_mlx_bytes=peak,
                weights=digest(path), bytes=path.stat().st_size, verified=verified, development=development)


def main(smoke=False, reproduce=False):
    if not (smoke or reproduce) and (FIT.exists() or PIN.exists()):
        raise FileExistsError("Refusing to overwrite the original fit")
    stamp = identity()
    examples = prepare.training()
    dev = prepare.prior.development() if not smoke else None
    if dev and public.digest(dev)!=json.loads(prepare.PIN.read_text())["development"]:
        raise ValueError("Changed development split")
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
            record = run(mx,planner,examples,dev,stage/"model.safetensors",smoke)
        if smoke:
            return
        record["identity"] = stamp
        if stamp!=identity():
            raise ValueError("Inputs changed during training")
        if reproduce:
            first = json.loads(PIN.read_text())
            if any(first[k]!=record[k] for k in ("identity","order","weights","verified","development")):
                raise ValueError("Reproduction differs")
            print("Reproduced weights, schedule and development checks")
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
