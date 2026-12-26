"""Train twice on CPU, compare exact artifacts, and publish one local export."""
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import tempfile

from model.nano11.sources import digest
from . import prepare,runtime,semantics_data,train


def sources():
    return {p.name:digest(p) for p in prepare.HERE.glob("*.py")}


def fit(folder,screen):
    folder.mkdir()
    events = train.train(screen,folder)
    reader = semantics_data.train(screen,folder)
    return dict(events=events,reader=reader)


def main():
    from evals import blind17,nano17_worker,public_worker
    if runtime.EXPORT.exists():
        raise FileExistsError(runtime.EXPORT)
    source = sources()
    screen,familiar = prepare.screen()
    with tempfile.TemporaryDirectory(dir=runtime.EXPORT.parent) as temp:
        folder,again = Path(temp)/"package",Path(temp)/"reproduction"
        report = fit(folder,screen)
        if (report!=fit(again,screen) or source!=sources()
                or any(digest(folder/k)!=digest(again/k) for k in runtime.AUX)):
            raise ValueError("Unreproducible training")
        for k in runtime.parent.verify()["package"]["files"]:
            shutil.copyfile(runtime.parent.EXPORT/k,folder/k)
        pin = dict(package=runtime.identity(folder),selected=report["events"]["selected"],
                   worker=digest(Path(nano17_worker.__file__)),mlx=version("mlx"),
                   context=public_worker.CONTEXT,max_tokens=public_worker.CAP,
                   data_sources=source,protected=len(screen.exact),familiar=len(familiar),
                   exclusion_packet=blind17.SHA256,**report)
        if runtime.PIN.exists():
            if json.loads(runtime.PIN.read_text())!=pin:
                raise ValueError("Export differs from the frozen experiment")
        else:
            with runtime.PIN.open("x") as f:
                print(json.dumps(pin,sort_keys=True,indent=2),file=f)
        runtime.verify(folder)
        folder.rename(runtime.EXPORT)
    print(pin["package"]["weights"],pin["selected"],pin["events"]["scores"],pin["reader"]["dev"])


if __name__=="__main__":
    main()
