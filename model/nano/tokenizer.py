"""Byte BPE with stable role IDs. User strings can never generate role tokens."""
from pathlib import Path
from tokenizers import Tokenizer as BPE
BOS,EOS,USER,ASSISTANT=range(256,260)
VOCAB=Path(__file__).with_name('vocab.json')
class Tokenizer:
    def __init__(self,path=VOCAB):
        self.bpe=BPE.from_file(str(path))
        self.ids=[i if i<256 else i+4 for i in range(self.bpe.get_vocab_size())]
        self.control=[i for i in range(256) if not self.bpe.decode([i]).isprintable()]
    def encode(self,text):
        return [self.ids[i] for i in self.bpe.encode(text,add_special_tokens=False).ids]
    def decode(self,ids):
        return self.bpe.decode([int(i) if i<256 else int(i)-4 for i in ids if not 256<=i<260])
