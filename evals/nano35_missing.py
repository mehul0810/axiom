"""Check what replaced correct 'unknown' responses without exposing generated text."""
from collections import Counter
import json
from pathlib import Path
import re

from evals import nano35_development as dev

REPORT = Path(__file__).with_suffix(".json")


def count(rows, before, after):
    fields = [(row, field) for row in rows for field in dev.FIELDS if field in row]
    counts = Counter(lost=0, stopped=0, empty=0, alphabetic=0, prompt_word=0)
    for (row, field), original, current in zip(fields, before, after, strict=True):
        value = current[0].strip()
        if field != "missing" or original[0].strip() != "unknown" or value == "unknown":
            continue
        counts.update(lost=1, stopped=int(current[1]), empty=int(not value),
                      alphabetic=int(value.isalpha()),
                      prompt_word=int(value in re.findall("[A-Za-z]+", row[field])))
    return dict(counts)


def run():
    paths = [Path(__file__), Path(dev.__file__), dev.prior.FIRST, dev.FIRST, dev.REPORT]
    stamp = dev.prepare.files(paths)
    expected = dev.run()["changes"]["missing"]
    old = dev.public_worker.verified(dev.prior.PRIVATE, json.loads(dev.prior.FIRST.read_text())["answers"])
    new = dev.public_worker.verified(dev.RUN/(dev.KEY+".json"), json.loads(dev.FIRST.read_text())["answers"])
    before = json.loads(old)["answers"][dev.BASE]
    after = json.loads(new)["answers"][len(dev.article_rows()):]
    counts = count(dev.prior.packet(), before, after)
    if counts["lost"] != expected["losses"] or stamp != dev.prepare.files(paths):
        raise ValueError("Changed development inputs or outcomes")
    result = dict(files=stamp, counts=counts)
    if not REPORT.exists():
        dev.save(REPORT, result)
    if json.loads(REPORT.read_text()) != result:
        raise ValueError("Changed missing-evidence diagnostic")
    print(counts)


if __name__ == "__main__":
    run()
