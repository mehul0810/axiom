"""Inspect filters in sealed development code without executing or correcting them."""
import ast
from collections import Counter
import json
from pathlib import Path

from evals import nano35_code_dev as dev
from evals.nano12_controls import save
from model.nano35.prepare import files

REPORT = Path(__file__).with_suffix(".json")


def predicate(text):
    source = dev.grader.admissible(text)
    if source is None:
        return "rejected"
    # Limit attribution to straightforward integer-list filters on their loop
    # variable. Conditional expressions and outer transformations can differ.
    body = ast.parse(source).body[0].body
    if len(body) != 1 or not isinstance(body[0], ast.Return):
        return "other"
    loops = [node for node in ast.walk(body[0]) if isinstance(node,ast.comprehension)]
    if len(loops) != 1 or len(loops[0].ifs) != 1 or not isinstance(loops[0].target,ast.Name):
        return "other"
    name = loops[0].target.id
    test = loops[0].ifs[0]
    for op, result in (("==","includes_multiples"),("!=","excludes_multiples")):
        expr = ast.parse(f"{name} % 6 {op} 0",mode="eval").body
        if ast.dump(test) == ast.dump(expr):
            return result
    return "other"


def run():
    paths = [Path(__file__), Path(dev.__file__), dev.REPORT, dev.PIN]
    stamp = files(paths)
    cases = dev.packet()
    rows = dev.responses(cases, dev.identity(cases), False)
    prior = json.loads(dev.REPORT.read_text())
    if prior["first"] != dev.digest(dev.PIN):
        raise ValueError("Changed programming controls")
    if any(predicate(case["expected"]) != "excludes_multiples" for case in cases):
        raise ValueError("Different programming family")
    results = {}
    for key, outputs in rows.items():
        groups = {}
        for style in ("specification", "email"):
            counts = Counter(predicate(out["answer"]) for case, out in zip(cases,outputs,strict=True)
                             if case["style"] == style)
            if sum(counts.values()) != 24:
                raise ValueError("Incomplete style")
            groups[style] = dict(counts)
        if sum(g.get("rejected",0) for g in groups.values()) != prior["code_status"][key].get("rejected",0):
            raise ValueError("Changed code admission")
        results[key] = groups
    result = dict(files=stamp, conditions=results)
    if stamp != files(paths):
        raise ValueError("Changed diagnostic inputs")
    if not REPORT.exists():
        save(REPORT,result)
    if result != json.loads(REPORT.read_text()):
        raise ValueError("Different diagnostic")
    print(results)


if __name__ == "__main__":
    run()
