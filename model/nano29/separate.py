"""Keep language continuation separate from a constrained neural stopping decision."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

from axiom_resources import Planner,model_session
from model.nano import __main__ as nano
from model.nano.data import BASE
from model.nano.tokenizer import BOS,EOS,USER,ASSISTANT,Tokenizer
from model.nano11.sources import digest
from . import runtime

HERE = runtime.HERE
MODEL = BASE/"experiment29/fit/prose.safetensors"
PLAN = HERE/"FOLLOWUP.md"
PIN = HERE/"separate.json"


def identity():
    return dict(files={p.name:digest(p) for p in (PLAN,Path(__file__),runtime.PIN,runtime.FIT)},
                parent=runtime.verify()["parent"])


def verify():
    record = json.loads(PIN.read_text())
    if record["identity"]!=identity() or record["weights"]!=digest(MODEL):
        raise ValueError("Changed follow-up")
    return record


class Decoder:
    """The raw LM and instruction modes share the original decoder and vocabulary."""
    def __init__(self,model,prose):
        self.base,self.ending = model.base,model.layer
        self.prose = prose
        self.embed,self.dtype = model.embed,model.dtype
        self.margin = model.margin

    def hidden(self,ids,cache=None,only_last=False):
        import mlx.core as mx
        h,states = self.base.hidden(ids,None if cache is None else cache[:-1])
        u,kv = self.ending(h,None if cache is None else cache[-1])
        if only_last:
            h,u,ids = h[:,-1:],u[:,-1:],ids[:,-1:]
        weight = self.embed.weight.astype(self.dtype).T
        p = mx.softmax((h@weight).astype(mx.float32),axis=-1)
        q = mx.softmax((u@weight).astype(mx.float32),axis=-1)
        higher = (p>p[...,EOS:EOS+1]).sum(-1)
        token = p.argmax(-1)
        content = (token<BOS)|(token>ASSISTANT)
        stop = ((ids!=ASSISTANT)&content&(higher<3)&(q[...,EOS]>.95)
                &(q[...,EOS]-p.max(-1)>self.margin))
        return mx.where(stop[...,None],u,h),states+[kv]

    def __call__(self,ids,cache=None,only_last=False):
        y,state = self.hidden(ids,cache,only_last)
        return y@self.embed.weight.astype(self.dtype).T,state

    def complete(self,ids,cache=None,only_last=False):
        h,states = self.base.hidden(ids,None if cache is None else cache[:-1])
        y,kv = self.prose(h,None if cache is None else cache[-1])
        if only_last:
            y = y[:,-1:]
        return y@self.embed.weight.astype(self.dtype).T,states+[kv]


def load():
    import mlx.core as mx
    from model.nano.model import Block
    record = verify()
    layer = Block()
    layer.load_weights(str(MODEL),strict=True)
    layer.eval()
    mx.eval(layer.parameters())
    net = Decoder(runtime.load(),layer)
    if record!=verify():
        raise ValueError("Changed language block")
    return net


def fit():
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from model.nano_lab.extension import Fit
    from model.nano_lab import curriculum
    from model.nano26.train import dev_rows
    from evals.nano20_language import measure
    from . import prepare,train,check
    if PIN.exists() or MODEL.exists():
        raise FileExistsError(PIN)
    stamp = identity()
    data = prepare.read()
    cfg = train.read()["run"]["text"]
    planner,tok = Planner("eco"),Tokenizer()
    with model_session("training",planner=planner):
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7*1024**3)
        mx.set_cache_limit(512*1024**2)
        model = runtime.load()
        mx.random.seed(2905)
        update = Fit(model.base)
        seqs = prepare.prior.encode_prose(data["prose"],tok)
        phase = curriculum.phase(update,planner,tok,"text",seqs,seed=cfg["seed"],size=cfg["batch"],
                                 rate=cfg["rate"],causal=True)
        if any(cfg[k]!=v for k,v in phase.items() if k!="seconds"):
            raise ValueError("Different paragraph training")
        layer = update.net.layer
        net = Decoder(model,layer)
        ids = [BOS,USER,*tok.encode("One fine morning a small owl went for a walk. "*6),ASSISTANT]
        check.check(mx,net,ids)
        check.check(mx,net.complete,ids[2:-1])
        dev = {}
        for k in ("guard","dev","code_dev"):
            rows = dev_rows(tok,data[k])
            a = measure(mx,model.base,rows,planner)
            b = measure(mx,net,rows,planner)
            dev[k] = dict(before=len(a),after=len(b),lost=len(a-b),gained=len(b-a))
        total,before,after = 0,0.,0.
        texts = prepare.prior.encode_prose(data["text_dev"],tok)
        for i in range(0,len(texts),12):
            planner.before_load()
            x,mask = curriculum.batch(texts[i:i+12],True)
            def nll(fn):
                logits = fn(mx.array(x[:,:-1]))[0].astype(mx.float32)
                return (nn.losses.cross_entropy(logits,mx.array(x[:,1:]))*mx.array(mask)).sum().item()
            total += int(mask.sum())
            before += nll(net.base)
            after += nll(net.complete)
        if not 0<after<before or any(r["lost"] for r in dev.values()):
            raise ValueError("Development check failed")
        record = dict(identity=stamp,run=phase,development=dev,targets=total,
                      before=before/total,after=after/total,
                      parameters=runtime.verify()["params"]+sum(x.size for _,x in tree_flatten(layer.parameters())))
        if identity()!=stamp:
            raise ValueError("Changed inputs")
        with tempfile.TemporaryDirectory(dir=MODEL.parent) as folder:
            path = Path(folder)/MODEL.name
            layer.save_weights(str(path))
            path.rename(MODEL)
        prepare.save(PIN,dict(**record,weights=digest(MODEL)))
    print(verify())


def main():
    p = argparse.ArgumentParser(prog="python -m model.nano29.separate",description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--fit",action="store_true",help="reproduce the one-pass paragraph phase once")
    mode.add_argument("--complete",metavar="TEXT",help="continue plain prose")
    mode.add_argument("--ask",metavar="PROMPT",help="answer an instruction")
    p.add_argument("--max-tokens",type=int,default=128,help="1 through 384 tokens")
    args = p.parse_args()
    if not 1<=args.max_tokens<=384:
        p.error("Expected 1 through 384 tokens")
    if args.fit:
        return fit()
    try:
        if args.check:
            print("Nano 2.9 separate",verify()["weights"])
            return
        text = args.complete if args.complete is not None else args.ask
        if not text.strip() or len(text)>65536:
            raise ValueError("Expected 1 through 65,536 nonblank characters")
        tok = Tokenizer()
        ids = ([BOS,*tok.encode(text)] if args.complete is not None else
               nano.prompt_ids(tok,text,args.max_tokens))
        if len(ids)+args.max_tokens>2048:
            raise ValueError("Shorten input to leave room for generation")
        planner = Planner("eco")
        with model_session("nano",planner=planner):
            import mlx.core as mx
            mx.set_default_device(mx.gpu)
            net = load()
            if planner(args.max_tokens).check().max_tokens<args.max_tokens:
                raise ValueError("Insufficient output budget")
            fn = net.complete if args.complete is not None else net
            answer,stop,_ = nano.generate_counted(mx,fn,tok,ids,args.max_tokens)
            print(answer)
            if not stop:
                print("Generation reached the token limit.",file=sys.stderr)
    except (OSError,ValueError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
