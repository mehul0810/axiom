"""Frozen Nano 1.4 transfer cases. Adjacent rows form a minimal pair."""
from hashlib import sha256
import json
from pathlib import Path

from evals.public_transfer import grade

__all__ = ("PACKET", "SHA256", "SUITES", "cases", "grade")

PACKET = Path(__file__).with_name("blind14.json")
SHA256 = "a4ef0dd094c5582ef1d8bdd63ce745f1207e11f647afc99333428d7128994900"
SUITES = (
    "blind14-copy",
    "blind14-prose",
    "blind14-function",
    "blind14-json",
    "blind14-tools",
    "blind14-math",
    "blind14-reason",
    "blind14-output",
)


def cases():
    data = PACKET.read_bytes()
    if sha256(data).hexdigest() != SHA256:
        raise ValueError("Nano 1.4 blind packet hash mismatch")
    return json.loads(data)
