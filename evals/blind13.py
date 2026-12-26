"""Frozen Nano 1.3 transfer cases. Adjacent rows form a minimal pair."""
from hashlib import sha256
import json
from pathlib import Path

from evals.public_transfer import grade

__all__ = ("PACKET", "SHA256", "SUITES", "cases", "grade")

PACKET = Path(__file__).with_name("blind13.json")
SHA256 = "8f5e1f0364652f2ecb1d85071b7b0f7de7c0ad2ce0a7d6bb174f1d1e32ff8705"
SUITES = (
    "blind13-copy",
    "blind13-prose",
    "blind13-function",
    "blind13-json",
    "blind13-tools",
    "blind13-math",
    "blind13-reason",
    "blind13-output",
)


def cases():
    data = PACKET.read_bytes()
    if sha256(data).hexdigest() != SHA256:
        raise ValueError("Nano 1.3 blind packet hash mismatch")
    return json.loads(data)
