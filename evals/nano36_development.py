"""Measure changes on all 3.5 development questions and the missing-evidence pairs."""
import argparse
import json
from pathlib import Path

from evals import nano35_development as previous, nano36_controls as controls
from evals.nano36_controls import BASE, KEY, digest, files, public, public_worker, save

REPORT = Path(__file__).with_suffix(".json")
FIRST = REPORT.with_name("nano36_development_first.json")
PRIOR = "41ef07542652cb990fdc4f5dfcb0de11e3d6ba0229714e16cdec1f35347c7e9d"


def baseline():
    sealed = json.loads(public_worker.verified(previous.REPORT,PRIOR))
    rows, articles = previous.prior.packet(), previous.article_rows()
    first = json.loads(public_worker.verified(previous.FIRST,sealed["first"]))
    stamp = previous.identity(rows,articles,previous.article_stamp(articles)["model"])
    if stamp != first["identity"]:
        raise ValueError("Development inputs changed")
    prompts = [q for _,q,_ in articles]+[r[f] for r in rows for f in previous.FIELDS if f in r]
    before = previous.responses(BASE,prompts,stamp,previous.FIRST,False)
    return rows,articles,prompts,before,sealed["scores"][BASE],stamp["model"]


def compare(rows, articles, before, after, reference):
    result = previous.compare(rows,articles,{previous.BASE:before,previous.KEY:after})
    result["scores"] = {BASE:result["scores"][previous.BASE],KEY:result["scores"][previous.KEY]}
    if result["scores"][BASE] != reference:
        raise ValueError("Changed baseline scores")
    return result


def run(collect=False):
    from model.nano36 import runtime
    if collect and REPORT.exists():
        raise FileExistsError(REPORT)
    rows,articles,prompts,before,reference,parent = baseline()
    record = runtime.verify()
    model = {k:record[k] for k in ("weights","parent")}
    paths = [Path(__file__),Path(previous.__file__),previous.REPORT,previous.FIRST,
             Path(controls.__file__),Path(controls.worker.__file__),runtime.PIN]
    stamp = dict(files=files(paths),model=model,inputs=public.digest(prompts))
    if model["parent"] != parent or len(prompts)!=1088:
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
