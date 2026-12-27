"""One joint decision on the user prefix. The causal trunk handles general language."""
import re

from model.nano.tokenizer import EOS
from model.nano35.decoder import Decoder as CausalCache
from . import coding, features as f

MIN_ACTION, MIN_SPAN, MIN_SLOT = .9, .55, .80


def best(mx, logits, threshold):
    p = mx.softmax(logits)
    index = int(p.argmax().item())
    return index if p[index].item() >= threshold else None


class Decoder(CausalCache):
    """Reuse cache, response boundary and token mixing only. No older proposal model."""
    def predict(self,prompt,trusted_word):
        import mlx.core as mx
        text = self.tok.decode(prompt)
        named = re.search(r"\bprocess\b",text) is not None
        if not named and "?" not in text:
            return ()
        parsed = f.parse(text,self.spec["vocab"])
        if not parsed:
            return ()
        raw,ids,shape = parsed
        route,words,slots = self.update.scores(mx.array(ids[None]),mx.array(shape[None]))
        mode = best(mx,route[0],MIN_ACTION)
        if named and mode == f.PROGRAM:
            fields = []
            for labels,logits in zip(self.spec["slots"],slots,strict=True):
                slot = best(mx,logits[0],MIN_SLOT)
                if slot is None:
                    return ()
                fields.append(labels[slot])
            try:
                answer = coding.render(fields)
            except ValueError:
                return ()
        elif "?" not in text:
            return ()
        elif mode == f.UNKNOWN and any(w.casefold()=="unknown" for w in raw):
            answer = " unknown"
        elif mode == f.READ:
            pos = best(mx,words[0],MIN_SPAN)
            if not pos or not shape[pos,0]:
                return ()
            answer = " "+raw[pos-1]
        else:
            return ()
        return (*self.tok.encode(answer),EOS)
