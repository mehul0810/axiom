"""Extract the 1.4 prompt head, without a second language model."""
from importlib.metadata import version
import json
from pathlib import Path
import tempfile

from safetensors import safe_open
from safetensors.numpy import save_file
from model.nano11.sources import digest
from . import runtime


def main():
    from evals import nano14_worker,nano17_bridge_worker
    if runtime.EXPORT.exists():
        raise FileExistsError(runtime.EXPORT)
    original = nano14_worker.checked()
    with tempfile.TemporaryDirectory(dir=runtime.EXPORT.parent) as tmp:
        folder = Path(tmp)/"package"
        folder.mkdir()
        with safe_open(runtime.old.EXPORT/"model.safetensors",framework="numpy") as f:
            head = {k[5:]:f.get_tensor(k) for k in f.keys() if k.startswith("head.")}
        count = sum(a.size for a in head.values())
        if count!=764335 or len(head)!=59 or nano14_worker.checked()!=original:
            raise ValueError("Changed 1.4 extraction")
        save_file(head,str(folder/runtime.HEAD))
        base = runtime.trial.verify()
        pin = dict(package=runtime.identity(folder),selected=base["selected"],
                   mlx=version("mlx"),context=base["context"],max_tokens=base["max_tokens"],
                   worker=digest(Path(nano17_bridge_worker.__file__)),added=count)
        if runtime.PIN.exists():
            if json.loads(runtime.PIN.read_text())!=pin:
                raise ValueError("Changed recovery candidate")
        else:
            with runtime.PIN.open("x") as f:
                print(json.dumps(pin,sort_keys=True,indent=2),file=f)
        runtime.verify(folder)
        folder.rename(runtime.EXPORT)
    print(pin["package"]["weights"])


if __name__=="__main__":
    main()
