"""Bounded neural proposals with the frozen 3.5 distribution as the default."""
import re

from model.nano.tokenizer import EOS
from model.nano35.decoder import Decoder as ParentDecoder
from . import coding, features as f

MIN_ROUTE, MIN_SPAN, MIN_SLOT = .985, .96, .95


def protects_prefix(prefix,raw):
    # The parent's first BPE token can be only part of a source word.
    return bool(prefix and any(word.startswith(prefix) for word in raw))


class Decoder(ParentDecoder):
    """Reuse the causal marker, cache and probability mixing contract from 3.5."""
    def predict(self,prompt,trusted_word):
        import mlx.core as mx
        text = self.tok.decode(prompt)
        named = re.search(r"\bprocess\b",text) is not None
        if not named and "?" not in text:
            return ()
        parsed = f.parse(text,self.spec["vocab"])
        if not parsed:
            return ()
        raw, ids, shape = parsed
        route, word, slots = self.update.scores(mx.array(ids[None]),mx.array(shape[None]))
        p = mx.softmax(route[0])
        mode = int(p.argmax().item())
        if not p[mode].item() >= MIN_ROUTE:
            return ()
        if mode == f.PROGRAM and named:
            fields = []
            for column,logits in zip(self.spec["slots"],slots,strict=True):
                prob = mx.softmax(logits[0])
                slot = int(prob.argmax().item())
                if not prob[slot].item() >= MIN_SLOT:
                    return ()
                fields.append(column[slot])
            try:
                answer = coding.render(fields)
            except ValueError:
                return ()
        elif "?" not in text or named:
            return ()
        elif mode == f.UNKNOWN and any(w.casefold()=="unknown" for w in raw):
            answer = " unknown"
        elif mode == f.READ and not protects_prefix(trusted_word,raw):
            prob = mx.softmax(word[0])
            pos = int(prob.argmax().item())
            if not shape[pos,0] or not prob[pos].item() >= MIN_SPAN:
                return ()
            answer = " "+raw[pos-1]
        else:
            return ()
        return (*self.tok.encode(answer), EOS)
