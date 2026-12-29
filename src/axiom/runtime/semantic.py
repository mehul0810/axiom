"""Optional, transient English embeddings for a bounded project shortlist."""
import math
import re
import struct
import subprocess
import sys

from ..config import LOCAL_DIR

HELPER = LOCAL_DIR / "semantic/embed"
MAX_CANDIDATES = 32
_VECTOR = struct.Struct("<512f")


def _label(text):
    # The native process receives terms, never file bodies or directory trees.
    split = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text[:1024])
    words = re.findall(r"[a-z]{2,}", split.lower())
    return " ".join(dict.fromkeys(words))[:384]


def embeddings(texts):
    """Return unit vectors from the installed NLEmbedding model, or abstain."""
    if sys.platform != "darwin" or not 1 <= len(texts) <= MAX_CANDIDATES + 1:
        return None
    labels = [_label(t) for t in texts]
    if not all(labels):
        return None
    payload = ("\n".join(labels) + "\n").encode("ascii")
    try:
        if HELPER.resolve(strict=True) != HELPER or not HELPER.is_file():
            return None
        raw = subprocess.run([str(HELPER)], input=payload, stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, timeout=2, check=True).stdout
    except (OSError, RuntimeError, subprocess.SubprocessError):
        return None
    if len(raw) != len(labels) * _VECTOR.size:
        return None
    result = []
    for vector in _VECTOR.iter_unpack(raw):
        norm = math.hypot(*vector)
        if not math.isfinite(norm) or norm == 0:
            return None
        result.append([x / norm for x in vector])
    return result


def rank(task, labels, mode, *, allowed=None):
    """Score ambiguous hints only. A failed device request restores lexical order."""
    if mode not in ("semantic", "ane") or not 2 <= len(labels) <= MAX_CANDIDATES:
        return None
    # Indexing and embedding can each outlast a pressure sample. Do not
    # catch a critical stop from the session planner as a device failure.
    if allowed is not None and not allowed():
        return None
    vectors = embeddings([task, *labels])
    if vectors is None:
        return None
    query, *candidates = vectors
    if mode == "ane":
        if allowed is not None and not allowed():
            return None
        try:
            from .ane import context_scores
            scores = context_scores(query, candidates)
        except (ImportError, OSError, RuntimeError, ValueError, subprocess.SubprocessError):
            return None
    else:
        scores = [math.fsum(x * y for x, y in zip(query, row, strict=True)) for row in candidates]
    if (not isinstance(scores, list) or len(scores) != len(labels)
            or any(type(s) not in (float, int) or not -1.01 <= s <= 1.01 for s in scores)):
        return None
    return sorted(range(len(scores)), key=lambda i: -scores[i])
