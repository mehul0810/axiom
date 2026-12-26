"""Training-only data access. Reserve benchmark text solely for overlap rejection."""
from pathlib import Path
import re

from model.nano.data import BASE
from model.nano.tokenizer import Tokenizer
from model.nano11.prepare import Screen
from model.nano11.sources import normal
from model.nano15 import prepare as previous

HERE = Path(__file__).parent
RUN = BASE/"experiment16"


def shape(text):
    return re.sub(r"\d+", "#", normal(text))


class Exclusions(Screen):
    def __init__(self, prompts):
        super().__init__(prompts)
        self.shapes = {shape(q) for q in prompts}

    def matches(self, text):
        return super().matches(text) or shape(text) in self.shapes


def screen():
    held, familiar = previous.reserved(Tokenizer())
    from evals import blind16
    new = {normal(c["prompt"]) for c in blind16.cases()}
    if len(new)!=240 or new & (held.exact | familiar):
        raise ValueError("Missing or overlapping evaluation cases")
    return Exclusions(held.exact | new | familiar), familiar
