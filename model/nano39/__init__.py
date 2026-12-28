"""Conservative encoder cooperation and a fail-closed development gate."""
import re
from model.nano37.decoder import Decoder as Previous


def defer(text, trusted, proposed):
    """A confident prompt token can challenge a span or abstention, never a program."""
    return (bool(trusted) and trusted.isalpha() and trusted.lower() != "unknown"
            and proposed.isalpha() and proposed != trusted
            and trusted in re.findall(r"\b\w+\b", text))


class Decoder(Previous):
    def predict(self, prompt, trusted_word):
        proposal = super().predict(prompt, trusted_word)
        if proposal and defer(self.tok.decode(prompt), trusted_word,
                              self.tok.decode(proposal[:-1]).strip()):
            return ()
        return proposal


def gate(before, after):
    if not before or not all(type(i) is int and 0 <= i < 864 for i in before | after):
        raise ValueError("Invalid guard identities")
    lost = sorted(before - after)
    return dict(lost=lost, gained=sorted(after-before), advance=not lost)
