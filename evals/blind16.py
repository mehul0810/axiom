"""Frozen Nano 1.6 transfer cases. Adjacent rows form a counterfactual pair."""
from hashlib import sha256
import json
from pathlib import Path

from evals.public_transfer import grade

__all__ = ("PACKET", "SHA256", "SUITES", "cases", "grade")

PACKET = Path(__file__).with_name("blind16.json")
SHA256 = "5440b2f270ddcf9236f2eea32bf157e648d1f144e01f6539827e53a1f7df499d"
SUITES = (
    "blind16-stories",
    "blind16-expression",
    "blind16-output",
    "blind16-order",
    "blind16-state",
    "blind16-reading",
)


def cases():
    data = PACKET.read_bytes()
    if sha256(data).hexdigest() != SHA256:
        raise ValueError("Nano 1.6 blind packet hash mismatch")
    return json.loads(data)
