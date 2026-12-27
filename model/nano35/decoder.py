"""Use only the user prefix to propose one bounded response over frozen 3.4."""
from functools import lru_cache
import math
import re
import numpy as np

from model.nano.tokenizer import ASSISTANT, BOS, EOS, USER, Tokenizer
from . import features as f

LIMIT = 640
MIN_ROUTE, MIN_WORD, MIN_PROGRAM = .985, .70, .98


class Decoder:
    def __init__(self, base, update, spec):
        self.base, self.update, self.spec = base, update, spec
        self.tok = Tokenizer()
        # Repeated likelihood probes of one prompt must see the same proposal.
        self.propose = lru_cache(maxsize=32)(self.predict)

    def program(self, mx, ids, shape):
        cut = len(ids)
        x = np.zeros(cut+f.MAX_CODE, np.int32)
        x[:cut], x[cut] = ids, f.START
        spans = np.zeros((1, len(x), f.WIDTH), np.float32)
        spans[0,:cut] = shape
        inputs, end = mx.array(spans), mx.array([cut])
        pieces, mass = [], 0.
        for i in range(f.MAX_CODE):
            h = self.update.hidden(mx.array(x[None]), inputs, end)
            p = mx.softmax(self.update.write(h[0,cut+i]))
            token = int(p.argmax().item())
            confidence = p[token].item()
            if not math.isfinite(confidence) or confidence < .55:
                return ()
            mass += math.log(confidence)
            if not token:
                if not pieces or math.exp(mass/(i+1)) < MIN_PROGRAM:
                    return ()
                return (*self.tok.encode("".join(pieces)), EOS)
            pieces.append(self.spec["symbols"][token-1])
            if i+1 < f.MAX_CODE:
                x[cut+i+1] = self.update.size+token
        return ()

    def predict(self, prompt, trusted_word):
        import mlx.core as mx
        text = self.tok.decode(prompt)
        # Training covers one function name. Support prose requests for
        # that name as well as literal signatures, without renaming outputs.
        named = re.search(r"\bprocess\b", text) is not None
        if not named and "?" not in text:
            return ()
        parsed = f.words(text, self.spec["vocab"])
        if parsed is None:
            return ()
        raw, ids, shape = parsed
        features = mx.array(shape[None])
        h = self.update.hidden(mx.array(ids[None]), features, mx.array([len(ids)]))
        route, logits = self.update.scores(h, features)
        _, read, write = mx.softmax(route[0]).tolist()
        if named and write >= MIN_ROUTE:
            return self.program(mx, ids, shape)
        if not read >= MIN_ROUTE or "?" not in text or not shape[:,0].any():
            return ()
        # A confident first token matching a prompt word is a conservative
        # reason to abstain. This cannot certify a complete parent answer.
        if trusted_word and trusted_word in raw:
            return ()
        p = mx.softmax(logits[0])
        idx = int(p.argmax().item())
        if not shape[idx,0] or not p[idx].item() >= MIN_WORD:
            return ()
        return (*self.tok.encode(" "+raw[idx-1]), EOS)

    def __call__(self, ids, cache=None, only_last=False):
        import mlx.core as mx
        old, state = self.base(ids, None if cache is None else cache[0], only_last=False)
        start = 0 if cache is None else cache[1]
        stop = start+ids.shape[1]
        known = ids[:,:LIMIT] if cache is None else cache[2]
        if cache is not None and start < LIMIT:
            known = mx.concatenate([known, ids[:,:LIMIT-start]], axis=1)
        proposals = [None]*len(ids) if cache is None else list(cache[3])
        if start < LIMIT and None in proposals:
            for i, row in enumerate(known.tolist()):
                if proposals[i] is not None or ASSISTANT not in row:
                    continue
                marker = row.index(ASSISTANT)
                if row[:2] != [BOS,USER] or marker < max(start,3):
                    proposals[i] = (marker, ())
                    continue
                first = old[i,marker-start]
                top = int(first.argmax().item())
                word = self.tok.decode([top]).strip() if first[top].item() > math.log(.55) else ""
                result = self.propose(tuple(row[2:marker]), word)
                proposals[i] = (marker, result if marker+len(result) <= LIMIT else ())
        saved = state, stop, known, tuple(proposals)
        if only_last:
            old, start = old[:,-1:], stop-1
        targets = np.full(old.shape[:2], -1, np.int32)
        for i, proposal in enumerate(proposals):
            if proposal is None:
                continue
            marker, result = proposal
            a, b = max(marker, start), min(marker+len(result), stop)
            if b > a:
                targets[i,a-start:b-start] = result[a-marker:b-marker]
        if targets.max() < 0:
            return old, saved
        y = mx.array(targets)
        hits = mx.arange(old.shape[-1]) == y[:,:,None]
        updated = mx.log(mx.maximum(.02*mx.exp(old)+.98*hits,1e-30))
        return mx.where((y>=0)[:,:,None], updated, old), saved

    def counts(self):
        added = self.update.count()
        return dict(trained=added, total=self.base.counts()["total"]+added)
