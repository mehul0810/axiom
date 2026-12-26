"""Frozen Nano 1.7 transfer cases. Adjacent rows form a counterfactual pair."""
from hashlib import sha256
import json
from pathlib import Path

from evals.public_transfer import grade

__all__ = ("PACKET", "SHA256", "SUITES", "cases", "grade")

PACKET = Path(__file__).with_name("fresh17.json")
SHA256 = "fc54b01e47af35caf228de513bc1d18a63a8b985a791781c6d221c443ddc4281"
SUITES = (
    "fresh17-reading",
    "fresh17-state",
    "fresh17-stories",
    "fresh17-semantic",
)


def cases():
    data = PACKET.read_bytes()
    if sha256(data).hexdigest() != SHA256:
        raise ValueError("Nano 1.7 fresh packet hash mismatch")
    return json.loads(data)
