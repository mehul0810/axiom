"""Frozen Nano 1.5 transfer cases. Adjacent rows form a counterfactual pair."""
from hashlib import sha256
import json
from pathlib import Path

from evals.public_transfer import grade

__all__ = ("PACKET", "SHA256", "SUITES", "cases", "grade")

PACKET = Path(__file__).with_name("blind15.json")
SHA256 = "b84ef14502f7920d76a30ee7e70109954a07f829fd11eecfb6b4775053263f93"
SUITES = (
    "blind15-stories",
    "blind15-expression",
    "blind15-output",
    "blind15-order",
    "blind15-state",
    "blind15-reading",
)


def cases():
    data = PACKET.read_bytes()
    if sha256(data).hexdigest() != SHA256:
        raise ValueError("Nano 1.5 blind packet hash mismatch")
    return json.loads(data)
