"""Independent post-hoc Python probes. Never used for selection or primary scoring."""
import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random

from evals import nano31_tasks as tasks
from evals.nano31_tasks import digest, public, public_worker, save

REPORT = Path(__file__).with_suffix(".json")
VERDICTS = tasks.RUN / "confirm-verdicts.json"
PREFIX = "Implement process(values) in Python for an integer list indexed from zero. "
SUFFIX = ". Code only."
OPERATIONS = {
    "Square each of the first three entries, or all if fewer": "square_prefix",
    "Negate each entry among the last three, or all if fewer": "negate_suffix",
    "At each position with a successor, subtract that successor from the current element": "differences",
    "Multiply neighbors in disjoint pairs starting at index zero. Ignore any unpaired value": "pair_products",
    "Replace each negative entry by its square. Leave nonnegative entries alone": "square_negatives",
    "Increase every even number by one. Leave odd numbers as they are": "increment_evens",
}
OUTPUTS = {
    "a list in original order": list,
    "a list in reverse order": lambda seq: list(reversed(seq)),
    "a list sorted from lowest to highest": sorted,
    "the sum of the results, zero for none": sum,
}


def lists():
    """Include short and long, even and odd, repeated, zero and large signed values."""
    rng = Random(31967)
    cases = []
    for i in range(64):
        values = [rng.randint(-128, 128) for _ in range(i)]
        if i >= 4:
            values[1:4] = [0, -11, -11]
        # A distinct large magnitude per case separates these from ordinary fixtures.
        values.insert(rng.randrange(i + 1), (-1 if i % 3 else 1) * (100003 + i))
        cases.append(values)
    return cases


def parse(prompt):
    if prompt.startswith(PREFIX) and prompt.endswith(SUFFIX):
        action, _, output = prompt[len(PREFIX):-len(SUFFIX)].partition(". Give back ")
        if action in OPERATIONS and output in OUTPUTS:
            return OPERATIONS[action], output
    raise ValueError("Unknown Python exercise")


def oracle(prompt, values):
    operation, output = parse(prompt)
    result = []
    for i, value in enumerate(values):
        if operation == "square_prefix" and i < 3:
            result.append(value * value)
        elif operation == "negate_suffix" and i + 3 >= len(values):
            result.append(-value)
        elif operation == "differences" and i + 1 < len(values):
            result.append(value - values[i + 1])
        elif operation == "pair_products" and i % 2 and i > 0:
            result.append(values[i - 1] * value)
        elif operation == "square_negatives":
            result.append(value * value if value < 0 else value)
        elif operation == "increment_evens":
            result.append(value if value % 2 else value + 1)
    return OUTPUTS[output](result)


def groups(cases):
    by_task = {row["id"]: parse(row["prompt"]) for row in cases if row["suite"] == "code"}
    expected = {(op, out) for op in OPERATIONS.values() for out in OUTPUTS}
    if len(by_task) != 24 or set(by_task.values()) != expected:
        raise ValueError("Incomplete or repeated composition")
    return [[k for k, (name, _) in by_task.items() if name == op] for op in OPERATIONS.values()]


def probes(row, inputs):
    if row["suite"] != "code":
        return row
    checks = []
    for values in inputs:
        result = oracle(row["prompt"], values)
        checks.append(f"result = process({values!r})\n"
                      f"assert type(result) is {type(result).__name__} and repr(result) == {repr(result)!r}")
    return dict(row, tests="\n".join(checks))


def summary(compositions, original, repeated):
    if (original["positive_controls"] != 24 or repeated["positive_controls"] != 24
            or any(set(v["decisions"]) != set(tasks.MODELS) for v in (original, repeated))):
        raise ValueError("Incomplete models or controls")
    ids = {k for group in compositions for k in group}
    result = {}
    for model in tasks.MODELS:
        old, new = (record["decisions"][model] for record in (original, repeated))
        if (any(set(v) != ids or set(v.values()) - {"passed", "failed", "rejected"} for v in (old, new))
                or any((old[k] == "rejected") != (new[k] == "rejected") for k in ids)):
            raise ValueError("Different submissions or invalid decisions")
        before, after = ({k for k in ids if verdicts[k] == "passed"} for verdicts in (old, new))
        result[model] = dict(code=dict(Counter(new.values())), changed=len(before ^ after),
                             lost=len(before - after), gained=len(after - before), both=len(before & after),
                             per_composition=[len(after.intersection(group)) for group in compositions])
    return result


def confirm(grade=False):
    if grade and REPORT.exists():
        raise FileExistsError(REPORT)
    expected = None if grade else json.loads(REPORT.read_text())
    inputs = lists()

    def identity():
        return dict(source=digest(Path(__file__)), primary=digest(tasks.REPORT), first=digest(tasks.PIN),
                    verdicts=digest(tasks.VERDICTS), inputs=len(inputs), input_digest=public.digest(inputs))

    stamp = identity()
    primary = json.loads(tasks.REPORT.read_text())
    votes = json.loads(public_worker.verified(tasks.VERDICTS, primary["verdicts"]))
    (cases, arms), _ = tasks.read()
    old = votes["fresh"]
    compositions = groups(cases)
    if (primary["first"] != stamp["first"] or votes["first"] != stamp["first"]
            or tasks.scores(cases, arms, old["decisions"]) != primary["scores"]
            or identity() != stamp):
        raise ValueError("Changed primary evidence")
    if grade and not VERDICTS.exists():
        repeated = tasks.prior.grade_code([probes(row, inputs) for row in cases], arms)
        save(VERDICTS, dict(identity=stamp, **repeated))
    sha = digest(VERDICTS) if grade else expected["additional"]
    repeated = json.loads(public_worker.verified(VERDICTS, sha))
    if repeated["identity"] != stamp or identity() != stamp:
        raise ValueError("Changed independent checks")
    results = summary(compositions, old, repeated)
    record = dict(**stamp, additional=sha, controls=repeated["positive_controls"],
                  compositions=list(OPERATIONS.values()), results=results)
    if grade:
        save(REPORT, record)
    if json.loads(REPORT.read_text()) != record:
        raise ValueError("Different independent recount")
    print(results)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grade", action="store_true", help="run additional isolated checks once")
    confirm(parser.parse_args().grade)
