"""Use the shared greedy, prompt-only historical worker with the Nano 3.2 decoder."""
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

from evals.nano31_replay_worker import collect, identity

KEY = "nano-3.2"


if __name__ == "__main__":
    if sys.argv[1:] != [KEY]:
        raise ValueError("Expected Nano 3.2")
    from model.nano32 import runtime
    json.dump(collect(runtime, json.load(sys.stdin), KEY), sys.stdout, allow_nan=False)
