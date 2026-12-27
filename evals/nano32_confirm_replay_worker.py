"""Collect Nano 3.2r first answers using the original prompt-only replay protocol."""
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

from evals.nano31_replay_worker import collect, identity

KEY = "nano-3.2r"


if __name__ == "__main__":
    if sys.argv[1:] != [KEY]:
        raise ValueError("Expected Nano 3.2r")
    from model.nano32 import conservative
    json.dump(collect(conservative, json.load(sys.stdin), KEY), sys.stdout, allow_nan=False)
