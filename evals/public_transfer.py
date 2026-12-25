"""Frozen independent Nano tasks. No code or tool calls are executed."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

PACKET = Path(__file__).with_name("nano_transfer.json")
SHA256 = "bfcf9913865fceaedc0e4030687e74a0c771ddeee41f873b45d087a8f127f33c"
SUITES = ("nano-python", "nano-php", "nano-js", "nano-math", "nano-reason",
          "nano-json", "nano-tools", "nano-instructions")


def cases():
    data = PACKET.read_bytes()
    if sha256(data).hexdigest() != SHA256:
        raise ValueError("Nano transfer packet hash mismatch")
    rows = json.loads(data)
    if (Counter(row["suite"] for row in rows) != dict.fromkeys(SUITES, 6)
            or len({row["id"] for row in rows}) != len(rows)
            or len({row["prompt"] for row in rows}) != len(rows)):
        raise ValueError("Nano transfer requires six unique cases per suite")
    return rows


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def grade(case, answer):
    if case["grade"] == "exact":
        return answer.strip() == case["expected"]
    if case["grade"] != "json":
        raise ValueError("Unknown transfer rule")
    try:
        decoded = json.loads(answer, object_pairs_hook=_unique)
        # Canonicalize key order while distinguishing true from 1 and 1 from 1.0.
        return (json.dumps(decoded, sort_keys=True, allow_nan=False)
                == json.dumps(case["expected"], sort_keys=True))
    except (ValueError, RecursionError):
        return False
