"""Seal trained models and preserve verified dependencies during cache rotation."""
from hashlib import sha256
import json

from model.nano_lab import storage
from model.nano26 import pilot
from model.nano27 import runtime as prior
from . import fit, prepare, runtime, train


def dependencies(cache,manifest):
    items = {}
    for entry in manifest["arrays"].values():
        key = "packed-"+entry["sha256"]+"-0"
        if entry["keys"]!=[key]:
            raise ValueError("Expected a single immutable array")
        data = cache.get("2.6",key)
        if data is None or sha256(data).hexdigest()!=entry["sha256"]:
            raise ValueError("Missing or changed 2.6 dependency")
        items["dep.2.6."+key]=data
    return items


def main():
    record = train.read()
    rank = json.loads(fit.PIN.read_text())
    if rank["identity"]!=fit.identity() or record["identity"]["parent"]!=prior.verify()["weights"]:
        raise ValueError("Different training sources")
    prepare.read()
    index = storage.inventory()
    cache = storage.NanoCache(prepare.BASE.parent)
    manifest,_ = pilot.inputs()
    items = dependencies(cache,manifest)
    if not runtime.PIN.exists():
        prepare.save(runtime.PIN,runtime.identity())
    runtime.verify()
    # Attach both arrays in the very transaction retiring their producer.
    cache.store("2.8",items)
    paths = (prior.MODEL,train.MODEL)
    storage.reference(cache,"2.8",index,[str(p.relative_to(prepare.BASE)) for p in paths])
    if pilot.inputs()[0]!=manifest:
        raise ValueError("Prior dependency changed")
    print("Verified",prepare.digest(runtime.PIN),cache.info())


if __name__=="__main__":
    main()
