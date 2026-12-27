"""Print the standalone reading results. Optionally recount private evidence on the training Mac."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
import json

from evals import reading_audit, reading_collect as study, reading_grades as grades, reading_signal
from model.nano11.sources import digest


def report(recount=False):
    if recount:
        with redirect_stdout(StringIO()):
            reading_audit.audit()
            reading_signal.assess()  # Also recounts the blind comparison and both development rounds.
            grades.assess()
    blind = json.loads(study.PINS["comparison"].read_text())
    training = json.loads(study.PINS["training"].read_text())
    regression = json.loads(grades.REPORT.read_text())
    old = json.loads(grades.prior.REPORT.read_text())
    selected = study.select(training["results"])
    if (any(d["selected"] != selected for d in (training, blind, regression))
            or blind["files"]["evals/reading_training.json"] != digest(study.PINS["training"])
            or digest(grades.prior.REPORT) != grades.prior.FIRST_SHA):
        raise ValueError("Mismatched selection or historical scores")
    public = old["scores"]["public"]
    counts = public["counts"].copy()
    for key, alias in ((study.BASE, grades.trial.BASE), (study.KEY, grades.prior.KEY)):
        counts[key] = counts.pop(alias)
    current = regression["scores"]["public"]
    if public["total"] != current["total"] or counts[study.KEY] != current["counts"][study.KEY]:
        raise ValueError("Unmatched public tasks")
    counts[selected] = current["counts"][selected]
    n = blind["results"][study.KEY]["total"]
    print("Private recount passed" if recount else "Saved aggregate scores only")
    print(f"Development selection = {selected}. Blind responses are separate from the public subsets.")
    print(f"{'Model':<16} Exact/{n}  Ranked/{n}  No text/{n}  Both/{n//2}  Same pick/{n//2}  Public/{public['total']}")
    for key, row in blind["results"].items():
        print(f"{key:<16} {row['exact']['correct']:>9}  {row['ranked']['correct']:>10}"
              f"  {row['no_passage']['correct']:>11}  {row['ranked']['both']:>7}"
              f"  {row['ranked']['unchanged']:>12}  {counts.get(key, '-'):>10}")
    print("No text removes the passage and retains the question. Both requires two correct rankings.")
    print("Same pick counts pairs where the preferred word stayed the same after the answer changed.")
    print("A dash means that configuration was outside the public comparison.")
    print(f"\n{'Replayed set':<18} {'Total':>7} {study.KEY:>10} {selected:>8}   Gains  Losses")
    for name, row in regression["scores"].items():
        print(f"{name:<18} {row['total']:>7} {row['counts'][study.KEY]:>10} {row['counts'][selected]:>8}"
              f" {row['raw']['gains']:>7} {row['raw']['losses']:>7}")
    h = regression["history"]
    print(f"{'Teacher-forced':<18} {h['total']:>7} {h['before']:>10} {h['after']:>8}"
          f" {h['gains']:>7} {h['losses']:>7}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recount", action="store_true", help="verify local first responses and training masks on CPU")
    report(parser.parse_args().recount)
