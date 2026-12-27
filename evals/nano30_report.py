"""Summarize a sealed Nano 3.0 study, independently of the installed model."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path

from evals import nano30_reading as reading, nano30_replay as replay, nano30_tasks as tasks
from evals.nano12_controls import save
from evals.nano30_tasks import BASE, KEY, MODELS
from model.nano11.sources import digest
from model.nano30 import prepare, runtime, train

PIN = Path(__file__).with_name("nano30_results.json")
REPEATED = ("public", "fresh", "confirm", "old_fresh", "old_confirm", "old_transfer", "transfer")


def hashes():
    paths = [Path(__file__), prepare.PLAN, prepare.PIN, train.PIN, runtime.PIN, reading.REPORT,
             replay.PIN, replay.REPORT, tasks.PIN, tasks.REPORT]
    return {str(p.relative_to(prepare.ROOT)):digest(p) for p in paths}


def summary(fit, words, past, general):
    fresh, retained = words["fresh"], words["retention"]
    a, b = (fresh["results"][key] for key in (BASE, KEY))
    scripts, reasoning = (general["scores"][k] for k in ("code", "reason"))
    public = past["scores"]["public"]
    rows = [past["scores"][k] for k in REPEATED]
    totals = {key:sum(r["counts"][key] for r in rows) for key in (BASE, KEY)}
    totals.update({k:sum(r["raw"][k] for r in rows) for k in ("gains", "losses")})
    h = past["retention"]
    if (sum(r["total"] for r in rows) != 743 or h["total"] != 2176 or public["total"] != 143
            or scripts["total"] != 24 or reasoning["total"] != 24 or general["positive_controls"] != 24
            or totals[KEY] - totals[BASE] != totals["gains"]-totals["losses"]
            or any(fresh["results"][k]["total"] != 80 for k in MODELS)
            or any(retained["results"][k]["total"] != 120 for k in (BASE, KEY))):
        raise ValueError("Invalid comparison sizes or gains")
    matrix = {}
    for k in MODELS:
        r = fresh["results"][k]
        matrix[k] = [public["counts"][k], r["exact"]["correct"], r["exact"]["both"],
                     r["ranked"]["correct"], scripts["counts"][k], reasoning["counts"][k]]
    gain = b["exact"]["correct"]-a["exact"]["correct"]
    if fit["selected"] != train.select(fit["arms"]):
        raise ValueError("Different development decision")
    checks = dict(
        learning=train.qualifies(fit["arms"][fit["selected"]]),
        fresh_reading=gain*10 >= b["total"] and fresh["changes"]["exact"]["ci95_pp"][0] > 0,
        complete_pairs=b["exact"]["both"] > a["exact"]["both"],
        public_gain=public["counts"][KEY] > public["counts"][BASE],
        executable_gain=scripts["counts"][KEY] > scripts["counts"][BASE],
        reasoning_gain=reasoning["counts"][KEY] > reasoning["counts"][BASE],
        historical=totals["losses"] == 0,
        previous_exact=retained["changes"]["exact"]["losses"] == 0,
        previous_ranked=retained["changes"]["ranked"]["losses"] == 0,
        sequences=h["losses"] == 0, prose=h["prose"]["after"] <= h["prose"]["before"])
    return dict(matrix=matrix, repeated=totals, checks=checks, eligible=all(checks.values()))


def read(recount=False, seal=False):
    if seal and PIN.exists():
        raise FileExistsError(PIN)
    stamp = hashes()
    if recount or seal:
        from evals import nano30_replay_grades
        with redirect_stdout(StringIO()):
            prepare.training()
            runtime.verify()
            reading.run()
            tasks.assess()
            nano30_replay_grades.assess()
    fit, model, words, past, general = [json.loads(p.read_text()) for p in
                                       (train.PIN, runtime.PIN, reading.REPORT, replay.REPORT, tasks.REPORT)]
    tasks_id, replay_id = (json.loads(p.read_text())["identity"] for p in (tasks.PIN, replay.PIN))
    weight = fit["arms"][fit["selected"]]["weights"]
    if (model["selected"] != fit["selected"] or model["weights"] != weight
            or words["models"][KEY]["weights"] != weight or tasks_id["models"][KEY]["weights"] != weight
            or replay_id["model"]["weights"] != weight or hashes() != stamp):
        raise ValueError("Assessment did not use the selected checkpoint")
    result = dict(files=stamp, selected=fit["selected"], weights=weight, **summary(fit, words, past, general))
    if seal:
        save(PIN, result)
    if json.loads(PIN.read_text()) != result:
        raise ValueError("Mismatched result or changed sources")
    print("Local recount verified" if recount or seal else "Saved aggregate results")
    print("Selected on development", fit["selected"])
    print("Model          Public/143  Reading/80  Both/40  Ranked/80  Code/24  Reasoning/24")
    for key, values in result["matrix"].items():
        print(f"{key:<14}"+ "".join(f"{v:>{w}}" for v,w in zip(values,[11,12,9,11,9,14],strict=True)))
    print("Both requires two exact answers. Ranked uses four alternatives and the same word boundary for both Nanos.")
    print("Repeated including public /743", result["repeated"])
    hist = past["retention"]
    print("Teacher-forced /2176", {k:hist[k] for k in ("before","after","gains","losses")})
    print("Candidate eligible" if result["eligible"] else "Keep existing models. Failed checks",
          ", ".join(k for k, passed in result["checks"].items() if not passed))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--seal", action="store_true", help="recount and write the aggregate record once")
    action.add_argument("--recount", action="store_true", help="verify private local evidence without inference")
    read(**vars(parser.parse_args()))
