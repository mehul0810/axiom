"""Isolate the learned clause mapping while keeping the actual 2.1 generator."""
import json
from pathlib import Path

from model.nano11.sources import digest
from model.nano21 import runtime
from . import balanced_runtime as trial, phrases


def load():
    parent = runtime.load()
    pin = json.loads(trial.PIN.read_text())
    if (pin["identity"]["parent"] != runtime.verify(raw=True)["weights"]
            or pin["identity"]["sources"]["model/nano22/phrases.py"] != digest(Path(phrases.__file__))):
        raise ValueError("Unexpected base model or phrase decoder")
    path = trial.RUN/"balanced"/"phrases.json"
    weights = json.loads(path.read_text())
    if digest(path) != pin["arms"]["balanced"]["phrases"] or pin != json.loads(trial.PIN.read_text()):
        raise ValueError("Unexpected clause mapping")
    return trial.Decoder(parent.language, parent.previous, weights)
