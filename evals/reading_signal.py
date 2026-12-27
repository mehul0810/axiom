"""Exploratory sign test on already sealed pairs. Never used for model selection."""
import argparse
import json
import math
from pathlib import Path

from evals import reading_collect as study
from evals.nano12_controls import save
from model.nano11.sources import digest

REPORT = Path(__file__).with_name("reading_signal.json")


def direction(a, b, left, right):
    """Compare the correct assignment with the reversed one, canceling fixed word biases."""
    if a["choices"] != b["choices"] or a["expected"] == b["expected"] or a["change"] != b["change"]:
        raise ValueError("Mismatched pair")
    i, j = (a["choices"].index(row["expected"]) for row in (a, b))
    difference = math.fsum([left[i], right[j], -left[j], -right[i]])
    if not math.isfinite(difference):
        raise ValueError("Invalid contrast")
    return (difference > 0) - (difference < 0)


def sign_test(signs):
    wins, losses = signs.count(1), signs.count(-1)
    n = wins + losses
    tail = sum(math.comb(n, k) for k in range(min(wins, losses)+1)) / 2**n
    return dict(positive=wins, negative=losses, tied=signs.count(0),
                p_two_sided=min(1., 2*tail))


def analyze(rows, responses):
    if len(rows) != len(responses) or not rows or len(rows) % 2:
        raise ValueError("Expected complete pairs")
    groups = {"facts": [], "question": []}
    for i in range(0, len(rows), 2):
        a, b = rows[i:i+2]
        groups[a["change"]].append(direction(a, b, responses[i]["scores"], responses[i+1]["scores"]))
    groups["total"] = groups["facts"] + groups["question"]
    return {k: sign_test(v) for k, v in groups.items()}


def assess(record=False):
    if record and REPORT.exists():
        raise FileExistsError(REPORT)
    pin = study.run("comparison", quiet=True)
    rows = study.data.read()["blind"]
    results = {}
    for key in pin["runs"]:
        _, arm = study.once("comparison", key, rows, pin["files"], pin)
        results[key] = analyze(rows, arm["rows"])
    result = dict(comparison=digest(study.PINS["comparison"]), code=digest(Path(__file__)), results=results)
    if record:
        save(REPORT, result)
    if json.loads(REPORT.read_text()) != result:
        raise ValueError("Changed paired contrasts")
    for key, group in results.items():
        print(key, group["total"], "positive on swapped facts", group["facts"]["positive"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    assess(parser.parse_args().record)
