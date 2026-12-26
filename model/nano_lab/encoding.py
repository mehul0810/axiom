"""Bounded, order-preserving tokenization for verified Nano training pairs."""
from itertools import islice
import re

import numpy as np

from model.nano.tokenizer import ASSISTANT, BOS, EOS, USER

_BATCH = 256
# Allow tabs, newlines and carriage returns in code and structured text.
_INVALID = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff]")
# The original 16K vocabulary inserts four role IDs after the first 256 bytes.
_IDS = [*range(BOS), *range(ASSISTANT + 1, 16384)]


def encode_pairs(tok, pairs):
    """Yield complete uint16 turns after checking both sides of every batch."""
    if tok.ids != _IDS:
        raise ValueError("Unexpected Nano vocabulary or role mapping")
    source = iter(pairs)
    while batch := list(islice(source, _BATCH)):
        texts = []
        for pair in batch:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError("Expected a prompt and answer pair")
            for text in pair:
                if not isinstance(text, str) or not text.strip() or _INVALID.search(text):
                    raise ValueError("Empty text or invalid control in Nano pair")
                texts.append(text)
        # Offsets are unused. Verify the source text from the actual BPE IDs
        # before applying the validated one-to-one role reservation above.
        encoded = tok.bpe.encode_batch_fast(texts, add_special_tokens=False)
        raw = [entry.ids for entry in encoded]
        if tok.bpe.decode_batch(raw) != texts:
            raise ValueError("Nano pair failed tokenizer round trip")
        for q, a in zip(raw[::2], raw[1::2], strict=True):
            question = [_IDS[i] for i in q]
            answer = [_IDS[i] for i in a]
            yield np.asarray([BOS, USER, *question, ASSISTANT, *answer, EOS], dtype=np.uint16)
