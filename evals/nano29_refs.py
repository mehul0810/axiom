"""Write-once comparison records for pinned raw peers. Never load weights in training."""
import json
from pathlib import Path
import sys

from evals import nano28_controls as previous,nano29_peers as peers,public,public_worker
from evals.nano12_controls import protocol,save
from model.nano11.sources import digest

HERE = Path(__file__).parent
PLAN = HERE.parent/"model/nano29/PLAN.md"
CACHE = public.CACHE/"nano29"
OLD = previous.previous.old
PEERS = peers.PYTHIA,peers.SMOL
QWEN = previous.QWEN


def reference(key,group,cases,collect=False):
    if key not in PEERS or group not in ("public","independent"):
        raise ValueError("Invalid peer or sample")
    name = group+"-"+key
    pin,path = HERE/("nano29_"+name+".json"),CACHE/(name+".json")
    stamp = dict(tasks=public.digest(cases),protocol=protocol(cases),plan=digest(PLAN),
                 worker=digest(Path(peers.__file__)),model=peers.verify(key),source=digest(Path(__file__)))
    if collect:
        CACHE.mkdir(mode=0o700,exist_ok=True,parents=True)
        if pin.exists() or path.exists():
            raise FileExistsError(name)
        arm = previous.runner.invoke(peers,cases,key)
        previous.validate(cases,arm,key)
        if arm["provenance"]!=stamp["model"]:
            raise ValueError("Different peer")
        save(path,dict(identity=stamp,run=arm))
        save(pin,dict(identity=stamp,sha=digest(path)))
    record = json.loads(pin.read_text())
    data = json.loads(public_worker.verified(path,record["sha"]))
    if stamp!=record["identity"] or data["identity"]!=stamp or data["run"]["provenance"]!=stamp["model"]:
        raise ValueError("Unmatched peer")
    return previous.validate(cases,data["run"],key)


if __name__=="__main__":
    cases = [c for v in OLD.public_set.packets().values() for c in v]
    if len(cases)!=143:
        raise ValueError("Different public comparison")
    for key in sys.argv[1:]:
        print("Collect",key,flush=True)
        reference(key,"public",cases,True)
        print("Sealed",key,flush=True)
