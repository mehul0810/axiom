"""Collect one prompt-only comparison before the balanced training run."""
import json
from pathlib import Path

from evals import nano18_controls as runner, nano19, nano21_collect, nano21_worker as parent
from evals import public, public_worker, unseen22, unseen22b
from evals.nano12_controls import prompts, protocol, save
from evals.nano22_controls import QWEN, FILES
from model.nano11.sources import digest, normal

CACHE = public.CACHE / "nano22b"
PINS = Path(__file__).with_suffix(".json")


def packet():
    cases = unseen22b.cases()
    if (len({c["id"] for c in cases}) != 40 or len({normal(c["prompt"]) for c in cases}) != 40
            or [c["suite"] for c in cases] != ["instruction"] * 20 + ["implementation"] * 20):
        raise ValueError("Incomplete comparison")
    return cases


def identity(cases):
    return dict(protocol=protocol(cases), tests=public.digest(cases),
                sources={Path(m.__file__).name: digest(Path(m.__file__))
                         for m in (unseen22, unseen22b, parent, runner, nano21_collect)})


def read():
    cases = packet()
    pins = json.loads(PINS.read_text())
    if pins["identity"] != identity(cases):
        raise ValueError("Control methods or cases changed")
    nano, qwen = [json.loads(public_worker.verified(CACHE/k, pins[k])) for k in FILES]
    rows = nano21_collect.validate("blind", cases, nano, parent.checked())
    return [nano19.unpack(k, rows) for k in (parent.KEY, parent.BASE)] + [runner.validate(QWEN, qwen, cases)]


def main():
    if PINS.exists():
        read()
        return
    cases = packet()
    CACHE.mkdir(mode=0o700, parents=True, exist_ok=True)
    pins = dict(identity=identity(cases))
    for name in FILES:
        path = CACHE / name
        if not path.exists():
            print("Collecting", name, flush=True)
            record = (runner.invoke(parent, cases, "both") if name == FILES[0]
                      else dict(run=public.infer(QWEN, prompts(cases))))
            save(path, dict(packet=protocol(cases), **record))
        pins[name] = digest(path)
    if pins["identity"] != identity(packet()):
        raise ValueError("Comparison changed during collection")
    save(PINS, pins)
    read()


if __name__ == "__main__":
    main()
