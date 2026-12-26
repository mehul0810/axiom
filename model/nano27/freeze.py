"""Seal both research paths and register references without copying weights."""
import json

from model.nano_lab import storage
from model.nano26 import runtime as prior
from . import fit, prepare, runtime, train


def main():
    record = train.read()
    rank = json.loads(fit.PIN.read_text())
    if rank["identity"] != fit.identity() or record["identity"]["parent"] != prior.verify()["weights"]:
        raise ValueError("Different training sources")
    prepare.read()
    if not runtime.PIN.exists():
        prepare.save(runtime.PIN,runtime.identity())
    runtime.verify()
    index = storage.inventory()
    cache = storage.NanoCache(prepare.BASE.parent)
    paths = (prior.weights(prior.verify()), train.MODEL)
    storage.reference(cache,"2.7",index,[str(path.relative_to(prepare.BASE)) for path in paths])
    print("Verified",prepare.digest(runtime.PIN), cache.info())


if __name__=="__main__":
    main()
