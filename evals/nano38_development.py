"""Compare all 1,088 archived development prompts. Only --collect can generate answers."""
import argparse
import json
from pathlib import Path

from evals import nano37_development as archive, nano38_controls as controls
from evals.nano37_code_dev import required
from evals.nano37_development import previous as scorer
from evals.nano38_controls import BASE, KEY, digest, files, public, public_worker, save
from model.nano.data import ROOT

REPORT = Path(__file__).with_suffix(".json")
FIRST = REPORT.with_name("nano38_development_first.json")
PRIOR = "583c1dc2414b061436161164446be333b3c23b53bd0ea2894ff957a229f1ac7e"


def sealed(report, sha, first):
    record = json.loads(public_worker.verified(report, sha))
    pin = json.loads(public_worker.verified(first, record["first"]))
    if any(digest(ROOT / p) != expected for p, expected in pin["identity"]["files"].items()):
        raise ValueError("Changed development input")
    return record, pin


def candidate(pin, baseline):
    if pin["baseline"] != baseline["weights"] or pin["parent"] != pin["baseline"] or pin["base"] != baseline["parent"]:
        raise ValueError("Different 3.7 baseline or language model")
    return controls.worker.identity(KEY, pin)


def previous():
    record, pin = sealed(archive.REPORT, PRIOR, archive.FIRST)
    required(pin["answers"])
    if set(record["scores"]) != {archive.BASE, BASE}:
        raise ValueError("Changed development baseline")
    return record, pin


def responses(module, key, prompts, model, sha):
    seal, values = module.arm("development-" + key, key, [dict(prompt=p) for p in prompts], model, sha)
    if sha is not None and seal != sha:
        raise ValueError("Changed response digest")
    rows = [[r["answer"], r["stopped"], r["generation_tokens"]] for r in values]
    return required(seal), scorer.validate(rows, 1088)


def baseline():
    record, first = previous()
    rows, articles, prompts, prior, reference, _ = archive.baseline()
    stamp = first["identity"]
    if len(prompts) != 1088 or stamp["inputs"] != public.digest(prompts):
        raise ValueError("Changed development prompts")
    _, before = responses(archive.controls, BASE, prompts, stamp["model"], first["answers"])
    if record != dict(first=digest(archive.FIRST), **archive.compare(rows, articles, prior, before, reference)):
        raise ValueError("Changed 3.7 development results")
    return rows, articles, prompts, before, record["scores"][BASE], stamp["model"]


def compare(rows, articles, before, after, reference):
    result = archive.compare(rows, articles, before, after, reference)
    result["scores"] = {BASE: result["scores"][archive.BASE], KEY: result["scores"][archive.KEY]}
    left, right = (scorer.flags(rows, articles, values) for values in (before, after))
    for name, change in result["changes"].items():
        # Indices are one-based and local to each reported group.
        change["lost_indices"] = [i for i, (a, b) in enumerate(zip(left[name], right[name], strict=True), 1)
                                  if a and not b]
        if len(change["lost_indices"]) != change["losses"]:
            raise ValueError("Mismatched development losses")
    return result


def run(collect=False):
    from model.nano38 import runtime
    if collect and REPORT.exists():
        raise FileExistsError(REPORT)
    first = None if collect and not FIRST.exists() else json.loads(FIRST.read_text())
    sha = None if first is None else required(first["answers"])
    rows, articles, prompts, before, reference, parent = baseline()
    pin = runtime.verify()
    model = candidate(pin, parent)
    paths = [Path(__file__), archive.REPORT, archive.FIRST, Path(archive.__file__), Path(scorer.__file__),
             Path(controls.__file__), Path(controls.worker.__file__), runtime.PIN, Path(runtime.__file__)]
    stamp = dict(files=files(paths), model=model, inputs=public.digest(prompts), cases=public.digest((rows, articles)),
                 baseline=parent, cap=scorer.LIMIT, decoding="greedy")
    if first is not None and first["identity"] != stamp:
        raise ValueError("Changed development inputs")
    seal, after = responses(controls, KEY, prompts, model, sha)
    if pin != runtime.verify() or stamp["files"] != files(paths):
        raise ValueError("Changed candidate or sources")
    if first is None:
        save(FIRST, dict(identity=stamp, answers=seal))
    result = dict(first=digest(FIRST), baseline=BASE, candidate=KEY,
                  **compare(rows, articles, before, after, reference))
    if json.loads(FIRST.read_text()) != dict(identity=stamp, answers=seal):
        raise ValueError("Changed first responses")
    if collect:
        save(REPORT, result)
    if json.loads(REPORT.read_text()) != result:
        raise ValueError("Different development recount")
    print(result["scores"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    run(parser.parse_args().collect)
