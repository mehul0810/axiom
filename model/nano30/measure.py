"""Direct model measurements. No examples or responses are sent off device."""
import numpy as np
from model.nano import __main__ as nano
from model.nano.tokenizer import ASSISTANT, BOS, EOS, USER
from model.nano_lab import curriculum
from model.nano_lab.encoding import encode_pairs


def batch(seqs):
    if not seqs or any(len(s) > 2048 or list(s[:2]) != [BOS, USER] or s[-1] != EOS
                       or list(s).count(ASSISTANT) != 1 or list(s).count(EOS) != 1 for s in seqs):
        raise ValueError("Expected complete, untruncated single turns")
    x, mask = curriculum.batch(seqs, False)
    n = mask.sum(axis=1).astype(np.int32)
    if min(n) < 2:
        raise ValueError("Missing answer")
    relative = np.arange(8*((max(n)+7)//8))
    valid = relative < n[:, None]
    positions = np.where(valid, mask.argmax(axis=1)[:, None]+relative, 0).astype(np.int32)
    target = x[np.arange(len(x))[:, None], positions+1]
    if not np.all(target[np.arange(len(x)), n-1] == EOS):
        raise ValueError("Labels must include the final stop")
    return x[:, :-1], positions, target, valid.astype(np.float32)


def measure(mx, net, seqs):
    """Complete token agreement and mean answer cost per continuation, excluding EOS in cost."""
    values = []
    for start in range(0, len(seqs), 8):
        ids, ix, y, valid = batch(seqs[start:start+8])
        out, _ = net(mx.array(ids))
        selected = out[mx.arange(len(ids))[:, None], mx.array(ix)]
        cost = -mx.take_along_axis(selected, mx.array(y)[..., None], axis=-1)[..., 0]
        mask = mx.array(valid * (y != EOS))
        nll = (cost*mask).sum(1)/mask.sum(1)
        correct = ((selected.argmax(-1)==mx.array(y)) | ~mx.array(valid.astype(bool))).all(1)
        mx.eval(correct, nll)
        values.extend(zip(correct.tolist(), nll.tolist(), strict=True))
    return values


def micro_sequences(tok, rows):
    if len(rows) != 128:
        raise ValueError("Expected 64 question pairs")
    examples = []
    for (_, q, a), (_, s, b) in zip(rows[::2], rows[1::2], strict=True):
        if a == b or q == s or any(w.strip() not in p for w in (a,b) for p in (q,s)):
            raise ValueError("Invalid pair")
        examples.extend([(q,a), (q,b), (s,b), (s,a)])
    return list(encode_pairs(tok, examples))


def micro(mx, net, seqs):
    result = measure(mx, net, seqs)
    cost = np.array([v for _, v in result]).reshape(-1, 2)
    preferred = cost[:, 0] < cost[:, 1]
    exact = np.array([c for c, _ in result[::2]])
    return dict(ranked=int(preferred.sum()), both=int(preferred.reshape(-1,2).all(1).sum()),
                exact=int(exact.sum()), exact_pairs=int(exact.reshape(-1,2).all(1).sum()),
                nll=float(cost[:, 0].mean()))


def development(mx, net, tok, dev, controls, planner):
    options = [(r["prompt"], " "+word) for r in dev for word in r["choices"]]
    cost = np.array([v for _, v in measure(mx, net, list(encode_pairs(tok, options)))]).reshape(-1,4)
    ranked = exact = 0
    for i, (row, scores) in enumerate(zip(dev, cost, strict=True)):
        if i % 16 == 0:
            planner.before_load()
        answer = nano.generate(mx, net, tok, nano.prompt_ids(tok, row["prompt"], 32), 32)[0].strip()
        exact += int(answer == row["expected"])
        if (scores == min(scores)).sum() == 1:
            ranked += int(row["choices"][scores.argmin()] == row["expected"])
    result = dict(ranked=[ranked, len(dev)], exact=[exact, len(dev)])
    for k, rows in controls.items():
        seqs = list(encode_pairs(tok, ((q,a) for _,q,a in rows)))
        result[k] = [sum(hit for hit, _ in measure(mx, net, seqs)), len(rows)]
    return result
