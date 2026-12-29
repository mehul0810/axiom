"""Bounded Core ML IPC. Never import model conversion libraries inside MLX."""
from contextlib import AbstractContextManager
import math
import os
import select
import struct
import subprocess
import sys

from ..config import LOCAL_DIR

HOME = LOCAL_DIR / "ane59"
WORKER = HOME / "score"
MAX_FOOTPRINT = 48 << 20
_CONTEXT = struct.Struct("<Q32f")
_DRAFT = struct.Struct("<Q16f")


def _ready(kind):
    model = HOME / (kind + ".mlmodelc")
    return (sys.platform == "darwin" and WORKER.is_file() and model.is_dir()
            and WORKER.resolve() == WORKER and model.resolve() == model)


def _pack(rows, channels, width):
    if not 2 <= len(rows) <= width or any(len(r) != channels for r in rows):
        raise ValueError("Invalid scorer dimensions")
    values = [v for col in zip(*rows) for v in (*col, *([0.] * (width - len(rows))))]
    if not all(math.isfinite(v) and -1.0 <= v <= 1.0 for v in values):
        raise ValueError("Invalid scorer inputs")
    return struct.pack(f"<{len(values)}f", *values)


def _scores(packet, raw, count):
    if len(raw) != packet.size:
        return None
    peak, *values = packet.unpack(raw)
    if not 0 < peak <= MAX_FOOTPRINT or not all(map(math.isfinite, values)):
        return None
    return peak, values[:count]


def context_scores(query, candidates):
    try:
        if not _ready("context"):
            return None
        data = _pack(candidates, 512, 32)
        payload = _pack([query] * len(candidates), 512, 32) + data
        raw = subprocess.run([str(WORKER), "context"], input=payload, stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, check=True, timeout=2).stdout
        result = _scores(_CONTEXT, raw, len(candidates))
        return result[1] if result else None
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError, OverflowError):
        return None


class DraftScorer(AbstractContextManager):
    """Start on first ambiguity only. No state or worker survives the turn."""
    child = None
    peak_bytes = 0
    failed = False

    def __call__(self, rows):
        try:
            result = self._request(rows)
        except (OSError, RuntimeError, ValueError, OverflowError, subprocess.SubprocessError):
            result = None
        if result is None:
            self.failed = True
            self.close()
        return result

    def _request(self, rows):
        payload = _pack(rows, 4, 16)
        if self.child is None:
            if not _ready("draft"):
                return None
            self.child = subprocess.Popen([str(WORKER), "draft"], stdin=subprocess.PIPE,
                                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        # At most one 256-byte write in flight, smaller than PIPE_BUF.
        if self.child.stdin.write(payload) != len(payload):
            return None
        reader = self.child.stdout
        if not select.select([reader], [], [], 2 if not self.peak_bytes else 0.1)[0]:
            return None
        raw = os.read(reader.fileno(), _DRAFT.size)
        if len(raw) >= 8:
            self.peak_bytes = max(self.peak_bytes, struct.unpack_from("<Q", raw)[0])
        result = _scores(_DRAFT, raw, len(rows))
        if result is None:
            return None
        return result[1]

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self.child is not None:
            with self.child as child:
                child.stdin.close()
                try:
                    child.wait(timeout=0.2)
                except subprocess.TimeoutExpired:
                    child.kill()
            self.child = None
