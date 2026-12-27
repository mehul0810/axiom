"""Check causal boundaries, label gathering, normalization and incremental inference."""
from axiom_resources import model_session
from model.nano29 import runtime as old
from model.nano21 import apple
from model.nano.__main__ import prompt_ids, Tokenizer


def verify(mx, net):
    tok = Tokenizer()
    ids = prompt_ids(tok, "The box is blue. We moved the blue box to the yard. " * 3, 32)
    ids += tok.encode(" blue")
    x = mx.array([ids, ids[:-2] + [12, 15]])
    logits, _ = net(x)
    if not mx.isfinite(logits).all().item() or mx.max(mx.abs(mx.exp(logits).sum(-1)-1)).item() > 1e-4:
        raise ValueError("Non-normalized output")
    if mx.max(mx.abs(logits[0, :-2]-logits[1, :-2])).item() > .01:
        raise ValueError("Future token changed the prefix")
    idx = mx.array([[3, 4, 12, len(ids)-1]] * 2)
    y = mx.array([[ids[3], ids[3], 29, 257]] * 2)
    h = net.prefix(x)[0]
    costs = net.tail.predictions(h, x, net.embed.weight, idx, y)
    reference = logits[mx.arange(2)[:, None], idx, y]
    if not mx.isfinite(costs).all().item() or mx.abs(costs+reference).max().item() > 1e-4:
        raise ValueError("Training and inference probabilities differ")
    cache, start = None, 0
    for end in [1, 13, 16, 17, len(ids)-1, len(ids)]:
        z, cache = net(x[:, start:end], cache, only_last=True)
        p, q = mx.exp(z[:, 0]), mx.exp(logits[:, end-1])
        if (not mx.isfinite(z).all().item() or mx.max(mx.abs(p-q)).item() > .025
                or (p.argmax(-1)!=q.argmax(-1)).any().item()):
            raise ValueError(f"Cached inference diverged at {end}")
        start = end
    return dict(tokens=len(ids), counts=net.counts())


def smoke():
    with model_session("training", mode="eco"):
        import mlx.core as mx
        from .network import Decoder
        pin = old.verify()
        for update in (False, True):
            trunk = apple.language(old.PARENT, pin["parent"])
            mx.random.seed(3010)
            net = Decoder(trunk, update)
            print(update, verify(mx, net))


if __name__ == "__main__":
    smoke()
