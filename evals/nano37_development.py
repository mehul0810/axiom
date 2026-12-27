"""Measure changes on all 3.5 development questions and the missing-evidence pairs."""
import argparse
import json
from model.nano.data import ROOT
from pathlib import Path

from evals import nano35_development as previous, nano36_development as archive, nano37_controls as controls
from evals.nano37_controls import BASE, KEY, digest, files, public, public_worker, save

REPORT = Path(__file__).with_suffix(".json")
FIRST = REPORT.with_name("nano37_development_first.json")
PRIOR = "4de4774c183290b077c0094e3d3362981a68e970ba63ecad6745d78035a4c084"


def baseline():
    sealed = json.loads(public_worker.verified(archive.REPORT,PRIOR))
    first = json.loads(public_worker.verified(archive.FIRST,sealed["first"]))
    rows,articles,prompts,old,reference,_ = archive.baseline()
    stamp = first["identity"]
    model = stamp["model"]
    if (stamp["inputs"] != public.digest(prompts) or not first["answers"] or
            any(digest(ROOT/p)!=sha for p,sha in stamp["files"].items())):
        raise ValueError("Development inputs changed")
    _,raw = archive.controls.arm("development-"+BASE,BASE,[dict(prompt=q) for q in prompts],
                                 model,first["answers"])
    before = [[v["answer"],v["stopped"],v["generation_tokens"]] for v in raw]
    if sealed != dict(first=digest(archive.FIRST),**archive.compare(rows,articles,old,before,reference)):
        raise ValueError("Incorrect 3.6 baseline")
    return rows,articles,prompts,before,sealed["scores"][BASE],model["weights"]


def compare(rows, articles, before, after, reference):
    result = previous.compare(rows,articles,{previous.BASE:before,previous.KEY:after})
    result["scores"] = {BASE:result["scores"][previous.BASE],KEY:result["scores"][previous.KEY]}
    if result["scores"][BASE] != reference:
        raise ValueError("Changed baseline scores")
    return result


def run(collect=False):
    from model.nano37 import runtime
    if collect and REPORT.exists():
        raise FileExistsError(REPORT)
    rows,articles,prompts,before,reference,parent = baseline()
    record = runtime.verify()
    model = {k:record[k] for k in ("weights","parent")}
    paths = [Path(__file__),Path(archive.__file__),archive.REPORT,archive.FIRST, Path(previous.__file__),
             Path(controls.__file__),Path(controls.worker.__file__),runtime.PIN]
    stamp = dict(files=files(paths),model=model,inputs=public.digest(prompts))
    if record["baseline"] != parent or len(prompts)!=1088:
        raise ValueError("Unmatched comparison")
    first = None if collect and not FIRST.exists() else json.loads(FIRST.read_text())
    if first is not None and (first["identity"] != stamp or not first["answers"]):
        raise ValueError("Changed development comparison")
    sha, values = controls.arm("development-"+KEY,KEY,[dict(prompt=q) for q in prompts],model,
                                None if first is None else first["answers"])
    if first is None:
        save(FIRST,dict(identity=stamp,answers=sha))
    after = [[v["answer"],v["stopped"],v["generation_tokens"]] for v in values]
    result = dict(first=digest(FIRST),**compare(rows,articles,before,after,reference))
    if (stamp["files"] != files(paths) or record != runtime.verify() or
            json.loads(FIRST.read_text()) != dict(identity=stamp,answers=sha)):
        raise ValueError("Changed inputs or first responses")
    if collect:
        save(REPORT,result)
    if json.loads(REPORT.read_text()) != result:
        raise ValueError("Development recount differed")
    print(result["scores"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect",action="store_true")
    run(parser.parse_args().collect)
