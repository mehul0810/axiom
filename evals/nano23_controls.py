"""Freeze preserved 2.2 and raw Qwen controls independently of the 2.3 implementation."""
import json
from pathlib import Path

from evals import nano18_controls as runner, nano23_parent as worker, public, public_worker
from evals import unseen22, unseen23, nano22b_controls as prior
from evals.nano12_controls import prompts, protocol, save
from model.nano11.sources import digest, normal
from model.nano22 import prepare as pilot, balanced_data, preserved

CACHE = public.CACHE/"nano23"
PINS = Path(__file__).with_suffix(".json")
BASE, QWEN = "axiom-nano-2.2", prior.QWEN


def packet():
    cases = unseen23.cases()
    if (len({r["id"] for r in cases}) != 40 or len({normal(r["prompt"]) for r in cases}) != 40
            or [r["suite"] for r in cases] != ["instruction"]*20 + ["implementation"]*20
            or any(a["pair"] != b["pair"] for a,b in zip(cases[::2],cases[1::2],strict=True))):
        raise ValueError("Invalid new packet")
    return cases


def reserve():
    held = pilot.reserve(pilot.parent_data()).exact
    held.update(normal(c["prompt"]) for c in prior.packet())
    for source in (pilot, balanced_data):
        held.update(normal(r[1]) for rows in source.read()[0]["dev"].values() for r in rows)
    screen = pilot.previous.Filter(held)
    fresh = {normal(c["prompt"]) for c in packet()}
    if any(screen.matches(q) for q in fresh):
        raise ValueError("New task overlaps protected material")
    return pilot.previous.Filter(held | fresh)


def identity():
    paths = [Path(m.__file__) for m in (worker, preserved, preserved.trial, unseen22, unseen23, runner)]
    paths += [Path(__file__), preserved.trial.PIN, preserved.trial.runtime.PIN, pilot.HERE.parent/"nano23"/"PLAN.md"]
    cases = packet()
    return dict(method=protocol(cases), tests=public.digest(cases),
                files={p.name:digest(p) for p in paths})


def read():
    checks = json.loads(PINS.read_text())
    if checks["identity"] != identity():
        raise ValueError("Changed baseline or protocol")
    cases = packet()
    results = []
    for model in (BASE, QWEN):
        saved = json.loads(public_worker.verified(CACHE/(model+".json"), checks[model]))
        if saved["identity"] != checks["identity"]:
            raise ValueError("Changed baseline inputs")
        run = runner.validate(model,saved,cases) if model == QWEN else saved["run"]
        if run["model"] != model:
            raise ValueError("Wrong model")
        for c,r in zip(cases,run["cases"],strict=True):
            if (c["id"] != r["id"] or not isinstance(r["answer"],str)
                    or not 0 < r["prompt_tokens"] <= 1664 or not 0 < r["generation_tokens"] <= 384
                    or r["finish_reason"] not in ("stop","length")
                    or r["finish_reason"] == "length" and r["generation_tokens"] != 384):
                raise ValueError("Invalid first response")
        results.append(run)
    return results


def main():
    if PINS.exists():
        read()
        return
    CACHE.mkdir(mode=0o700,parents=True,exist_ok=True)
    cases = packet()
    checks = dict(identity=identity())
    print("Protected strings",len(reserve().exact),flush=True)
    for model in (BASE,QWEN):
        path = CACHE/(model+".json")
        if not path.exists():
            print("Collecting",model,flush=True)
            run = runner.invoke(worker,cases) if model==BASE else public.infer(model,prompts(cases))
            save(path,dict(packet=protocol(cases),identity=checks["identity"],run=run))
        checks[model] = digest(path)
    if checks["identity"] != identity():
        raise ValueError("Methods changed during collection")
    save(PINS,checks)
    read()


if __name__ == "__main__":
    main()
