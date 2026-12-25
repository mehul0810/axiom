"""CPU-only integrity and prompt exclusion checks. Never pass evaluation text to training."""
import hashlib
import json
from pathlib import Path

import numpy as np

from .data import BASE, ROOT, WINDOW, normalized
from .tokenizer import BOS

HERE = Path(__file__).parent
INDEX = "2a5a1b0e7d46550b6cebba03779420a2af0d172c19680505782c881f4ba604dd"


def arrays(folder):
    spec = json.loads((HERE/"corpus.json").read_text())
    if json.loads((folder/"verified.json").read_text()) != spec:
        raise ValueError("Unexpected training manifest")
    result = {}
    for name in ("basic", "mixed", "dev"):
        a = np.load(folder/f"{name}.npy", allow_pickle=False)
        if (a.shape != (spec[name]["windows"], WINDOW+1) or a.dtype != np.uint16
                or hashlib.sha256(a.tobytes()).hexdigest() != spec[name]["sha256"]
                or np.count_nonzero(a != BOS) != spec[name]["targets"]):
            raise ValueError(f"Invalid {name} data")
        result[name] = a
    return result


def check(index, cases):
    if hashlib.sha256(index).hexdigest() != INDEX:
        raise ValueError("Unexpected exclusion index")
    seen = {index[i:i+32] for i in range(0, len(index), 32)}
    if any(bytes.fromhex(normalized(c["prompt"])) in seen for c in cases):
        raise ValueError("Evaluation prompt in corpus")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT/"src"))
    from evals import public_code, public_repoqa, public_tasks, public_transfer
    cases = public_transfer.cases()
    for module in (public_code, public_repoqa, public_tasks):
        cases.extend(module.cases(ROOT/"local/public", expanded=True))
    arrays(BASE/"data")
    check((BASE/"data/prompts.bin").read_bytes(), cases)
    print(f"Verified arrays and excluded {len(cases)} normalized prompts.")
