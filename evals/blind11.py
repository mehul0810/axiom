"""Load frozen independent 1.1 tasks as data. Never execute prompts or replies."""
import json
from hashlib import sha256
from pathlib import Path

from .public_transfer import SUITES, grade

PACKET = Path(__file__).with_name("blind11.json")
SHA256 = "4ee908be4495d35c23381413af53017f20d6414f3d559fa04a35486ac6b50e24"

__all__ = ["PACKET", "SHA256", "SUITES", "cases", "grade"]


def cases():
    data = PACKET.read_bytes()
    if sha256(data).hexdigest() != SHA256:
        raise ValueError("Blind 1.1 packet hash mismatch")
    rows = json.loads(data)
    expected = [(suite, f"blind11-{suite[5:]}-{i:02d}")
                for suite in SUITES for i in range(1, 61)]
    if ([(row["suite"], row["id"]) for row in rows] != expected
            or len({row["prompt"] for row in rows}) != len(expected)):
        raise ValueError("Blind 1.1 requires 60 unique tasks per suite in fixed order")
    return rows
