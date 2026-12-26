"""Register the new residual in place while preserving all live cache dependencies."""
from model.nano_lab import storage
from model.nano26 import pilot
from model.nano28.freeze import dependencies
from . import prepare,runtime,train,separate


def main():
    record = train.read()
    prepare.read()
    if runtime.identity()["weights"]!=record["weights"]:
        raise ValueError("Changed selection")
    index = storage.inventory()
    cache = storage.NanoCache(prepare.BASE.parent)
    manifest,_ = pilot.inputs()
    items = dependencies(cache,manifest)
    if not runtime.PIN.exists():
        prepare.save(runtime.PIN,runtime.identity())
    runtime.verify()
    paths = (runtime.PARENT,runtime.MODEL)
    if separate.PIN.exists() or separate.MODEL.exists():
        separate.verify()
        paths += (separate.MODEL,)
    cache.store("2.9",items)
    storage.reference(cache,"2.9",index,[str(p.relative_to(prepare.BASE)) for p in paths])
    if pilot.inputs()[0]!=manifest:
        raise ValueError("Prior dependency changed")
    print("Verified",prepare.digest(runtime.PIN),cache.info())


if __name__=="__main__":
    main()
