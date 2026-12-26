"""Smoke-test gradients, causal masking, position offsets and the frozen trunk on MLX."""
import argparse
from axiom_resources import Planner,model_session
from model.nano.tokenizer import Tokenizer, BOS
from model.nano_lab import curriculum
from model.nano_lab.encoding import encode_pairs
from . import prepare,runtime


def check(mx,net,ids):
    # Split prefill into uneven chunks spanning multiple 16-token Recall windows.
    x = mx.array([ids])
    full = net(x)[0]
    offset,cache = 0,None
    for end in (11,16,17,33,len(ids)):
        if end>len(ids) or end<=offset:
            continue
        value,cache = net(x[:,offset:end],cache,only_last=True)
        expected = full[:,end-1:end]
        diff = mx.max(mx.abs(expected-value)).item()
        if not diff<.25 or value.argmax(-1).item()!=expected.argmax(-1).item():
            raise ValueError(f"Incremental mismatch at {end}, maximum logit error {diff}")
        offset=end
    if offset!=len(ids):
        raise ValueError("Truncated test prompt")


def run(frozen):
    planner = Planner("eco")
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        from mlx.utils import tree_flatten
        from model.nano_lab.extension import Fit,Extended
        from model.nano28 import runtime as parent
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7*1024**3)
        mx.set_cache_limit(512*1024**2)
        tok = Tokenizer()
        ids = [BOS,*tok.encode("One fine morning a small owl went for a walk. "*6)]
        if frozen:
            check(mx,runtime.load(),ids)
            return
        data = prepare.read()
        base = parent.load(raw=True)
        first = base(mx.array([ids]))[0]
        mx.eval(first)
        mx.random.seed(2905)
        fit = Fit(base)
        phase = curriculum.phase
        prose = prepare.prior.encode_prose(data["prose"][:12],tok)
        phase(fit,planner,tok,"smoke",prose,seed=1,size=12,rate=.0005,causal=True)
        start = tree_flatten(fit.net.layer.parameters())
        mx.eval(start)
        for aux in (False,True):
            fit = Fit(base,start,auxiliary=aux)
            rows = data["arithmetic"][:32]
            phase(fit,planner,tok,"supervised",rows,seed=2,size=32,rate=.00025,labels=data["aux"][:32])
            if not any((a!=b).any().item() for (_,a),(_,b) in zip(
                    start,tree_flatten(fit.net.layer.parameters()),strict=True)):
                raise ValueError("No update")
            check(mx,Extended(base,fit.net.layer,0.),ids)
        if (first!=base(mx.array([ids]))[0]).any().item():
            raise ValueError("Base logits changed")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen",action="store_true")
    run(parser.parse_args().frozen)
    print("Incremental and full predictions agree on smoke positions")
