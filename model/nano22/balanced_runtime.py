"""Research decoder. The installed 2.1 policy owns all routing and output checks."""
import json
from pathlib import Path

from model.nano import __main__ as nano
from model.nano11.sources import digest
from model.nano21 import apple, runtime
from . import phrases

HERE = Path(__file__).parent
PIN = HERE / "balanced_fits.json"
RUN = nano.BASE / "experiment22b"


class Decoder(runtime.Decoder):
    def __init__(self, language, previous, mappings):
        super().__init__(language, previous)
        self.mappings = mappings

    def decide(self, text):
        route, value = super().decide(text)
        if route == "header":
            answer = phrases.predict(self.mappings, text, value)
            if answer is not None:
                return "program", answer
        return route, value


def load(*, raw=False, arm="balanced"):
    if arm not in ("repeat", "balanced") or (not raw and arm != "balanced"):
        raise ValueError("Unknown 2.2 experiment")
    pin = json.loads(PIN.read_text())
    parent = runtime.verify(raw=raw)
    if (parent["weights"] != pin["identity"]["parent"]
            or digest(Path(phrases.__file__)) != pin["identity"]["sources"]["model/nano22/phrases.py"]):
        raise ValueError("Changed parent or clause decoder")
    folder = RUN/arm
    record = pin["arms"][arm]
    net = apple.language(folder/runtime.WEIGHTS, record["sha256"])
    if raw:
        return runtime.Decoder(net, None)
    path = folder/"phrases.json"
    mappings = json.loads(path.read_text())
    if digest(path) != record["phrases"] or pin != json.loads(PIN.read_text()):
        raise ValueError("Changed phrase weights")
    return Decoder(net, apple.previous(), mappings)
