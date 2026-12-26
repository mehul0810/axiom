"""Frozen Nano 1.7 transfer cases. Adjacent rows form a counterfactual pair."""
from hashlib import sha256
import json
from pathlib import Path

from evals.public_transfer import grade

__all__ = ("PACKET", "SHA256", "SUITES", "cases", "grade")

PACKET = Path(__file__).with_name("blind17.json")
SHA256 = "9024ff410e0b34db5072c7b267f47f33f1ab88644ec1670441a89900853a5f0a"
SUITES = (
    "blind17-reading",
    "blind17-state",
    "blind17-stories",
    "blind17-semantic",
)


def cases():
    data = PACKET.read_bytes()
    if sha256(data).hexdigest() != SHA256:
        raise ValueError("Nano 1.7 blind packet hash mismatch")
    return json.loads(data)
