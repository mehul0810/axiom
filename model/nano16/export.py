"""Reproduce the selected local package without touching the original checkpoints."""
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import tempfile

from model.nano11.sources import digest
from . import facts,field_data,prepare,runtime,train


def audit():
    from evals import blind16
    meta = json.loads((train.DEST/"meta.json").read_text())
    if meta["sources"]!=train.sources() or meta["selected"]!="fixed":
        raise ValueError("Unexpected development choice or training dependencies")
    if any(digest(train.DEST/name)!=value for name,value in meta["files"].items()):
        raise ValueError("Learner identity changed")
    screen,familiar = prepare.screen()
    facts_fit = facts.fit(screen,familiar)
    field_fit = field_data.train(field_data.collect(screen))
    for name,data in (("fields",field_fit),("relations",facts_fit)):
        if data!=json.loads((prepare.RUN/(name+".json")).read_text()):
            raise ValueError(f"Unreproducible {name} training")
    return dict(training=meta,fields=field_fit["training"],relations=facts_fit["training"],
                data_sources={p.name:digest(p) for p in prepare.HERE.glob("*.py")},
                exclusion_packet=blind16.SHA256)


def build(folder):
    for name in ("model.safetensors","meta.json"):
        shutil.copyfile(runtime.base.EXPORT/name,folder/name)
    for name in runtime.AUX:
        source = prepare.RUN if name in ("relations.json","fields.json") else train.DEST
        shutil.copyfile(source/name,folder/name)
    return runtime.identity(folder)


def main():
    from evals import nano16_worker,public_worker
    if runtime.EXPORT.exists():
        raise FileExistsError(runtime.EXPORT)
    report = audit()
    with tempfile.TemporaryDirectory(dir=runtime.EXPORT.parent) as tmp:
        folder = Path(tmp)/"package"
        folder.mkdir()
        pin = dict(package=build(folder),selected=report["training"]["selected"],
                   worker=digest(Path(nano16_worker.__file__)),mlx=version("mlx"),
                   context=public_worker.CONTEXT,max_tokens=public_worker.CAP,**report)
        if runtime.PIN.exists():
            if json.loads(runtime.PIN.read_text())!=pin:
                raise ValueError("Export differs from audited candidate")
        else:
            with runtime.PIN.open("x") as f:
                f.write(json.dumps(pin,sort_keys=True,indent=2)+"\n")
        runtime.verify(folder)
        folder.rename(runtime.EXPORT)
    print(pin["package"]["weights"])


if __name__=="__main__":
    main()
