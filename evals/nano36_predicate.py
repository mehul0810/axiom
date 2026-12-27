"""Inspect the prior held-out filter without modifying or executing the recorded programs."""
from collections import Counter
import json
from pathlib import Path
from evals import nano35_code_analysis as analysis, nano36_code_dev as dev
from evals.nano36_controls import BASE, KEY, files, save

REPORT = Path(__file__).with_suffix(".json")


def run():
    paths = [Path(__file__),Path(analysis.__file__),Path(dev.__file__),analysis.REPORT,dev.REPORT,dev.PIN]
    stamp = files(paths)
    grades = json.loads(dev.REPORT.read_text())
    if grades["first"] != dev.digest(dev.PIN):
        raise ValueError("Changed coding answers")
    cases,arms,_,_ = dev.read()
    expected = cases["predicate"]
    if any(analysis.predicate(row["expected"]) != "excludes_multiples" for row in expected):
        raise ValueError("Incorrect predicate family")
    result = {}
    for key in (BASE, KEY):
        grouped = {}
        for style in dev.STYLES:
            counts = Counter(analysis.predicate(out["answer"]) for row,out in
                             zip(expected,arms["predicate"][key],strict=True) if row["style"] == style)
            if sum(counts.values()) != 24:
                raise ValueError("Missing programs")
            grouped[style] = dict(counts)
        result[key] = grouped
    if (result[BASE] != json.loads(analysis.REPORT.read_text())["conditions"][BASE]
            or stamp != files(paths)):
        raise ValueError("Changed historical evidence")
    value = dict(files=stamp,conditions=result)
    if not REPORT.exists():
        save(REPORT,value)
    if json.loads(REPORT.read_text()) != value:
        raise ValueError("Different predicate counts")
    print(result)


if __name__ == "__main__":
    run()
