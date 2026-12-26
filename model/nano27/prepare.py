"""Rebuild original lessons from reviewed sources and whole-family split indices."""
from collections import defaultdict
import json
from pathlib import Path
from random import Random

from evals import nano27_controls as controls, public
from evals.nano12_controls import save
from model.nano.data import BASE
from model.nano11.sources import digest, normal
from model.nano21.prepare import Filter
from model.nano26 import prepare as old
from . import arithmetic

HERE = Path(__file__).parent
RUN = BASE / "experiment27"
PIN = HERE / "data.json"
REVIEW = HERE / "review.json"
DIGITS = ("Give only the number in digits.", "Answer with just the integer.",
          "Respond with digits only.", "Return the answer as a number, nothing else.")
LITERAL = ("Copy the answer exactly. Write unknown for a missing fact.",
           "Use only words from the passage. If absent, reply unknown.",
           "Copy the exact answer. If unstated, say unknown.",
           "Reply verbatim. For omitted details, return unknown.")


def combine(passage, question, cue, index):
    return ((cue+"\n\n"+passage+"\n\n"+question), (passage+"\n"+question+" "+cue),
            (question+"\n"+passage+"\n"+cue), (passage+" "+question+"\n"+cue))[index%4]


def numeric(e):
    facts, index = tuple(e["facts"]), e["index"]
    if (facts != arithmetic.numbers(e["passage"]) or len(set(facts)) != len(facts)
            or type(index) is not int or not 0 <= index < len(facts)
            or any(not e[k].strip() for k in ("family","passage","extract","compute","explanation"))
            or e["extract"] == e["compute"]):
        raise ValueError("Invalid source quantities or questions")
    value = arithmetic.execute(facts,e["expression"])
    if value in facts or value < 1:
        raise ValueError("Calculation must differ from every copy")
    return str(facts[index]), str(value)


def language(e):
    answers = e["answers"]
    if (len(answers) != 2 or len(set(answers)) != 2 or len(e["questions"]) != 2
            or len(set(e["questions"])) != 2 or not e["family"] or not e["passage"]
            or any(not q.strip() for q in e["questions"])):
        raise ValueError("Invalid text pair")
    for answer in answers:
        if not answer.strip() or (answer != "unknown" and e["passage"].count(answer) != 1):
            raise ValueError("Ambiguous literal span")
    return answers


def render(e, i, kind, explain=False):
    body = e["passage"]
    if kind == "numbers":
        a, b = numeric(e)
        questions, answers, tasks = (e["extract"], e["compute"]), (a,b), ("extract","compute")
        cue = DIGITS[(i//4)%4]
    else:
        answers = language(e)
        questions, tasks = e["questions"], ("language","language")
        cue = LITERAL[(i//4)%4]
    turns = [(task, combine(body, q, cue, i), value)
             for task,q,value in zip(tasks,questions,answers,strict=True)]
    if explain and kind == "numbers":
        turns.append(("explain", body+"\n"+questions[1]+" Explain how to get the result.",
                      e["explanation"]+" The answer is "+answers[1]+"."))
    return turns


def sources():
    from . import prose, quantities
    return {"numbers":quantities, "language":prose}


def identity():
    controls.verify()
    paths = [Path(m.__file__) for m in (*sources().values(), arithmetic, old, old.prior, controls)]
    paths.extend(old.ROOT / ("test_nano27_"+s+".py") for s in ("quantities","prose"))
    return old.files(paths + [Path(__file__), REVIEW, controls.PLAN, controls.PINS, old.DATA])


def reviewed():
    review = json.loads(REVIEW.read_text())
    result = {}
    for name, module in sources().items():
        rows = module.examples()
        entry = review[name]
        if (entry["accepted"] is not True or entry["source"] != digest(Path(module.__file__))
                or entry["rendered"] != public.digest(rows)):
            raise ValueError("Unreviewed lessons")
        result[name] = rows
    return result


def split(rows, kind):
    """Never split a narrative template, even across its counterfactual variants."""
    groups = defaultdict(list)
    for i, e in enumerate(rows):
        groups[e["family"]].append(i)
    rng = Random(27011)
    families = sorted(groups)
    rng.shuffle(families)
    if len(families) < (48 if kind == "numbers" else 60):
        raise ValueError("Insufficient independent training scenes")
    n = 8 if kind == "numbers" else 12
    dev, train = [], []
    for j, family in enumerate(families):
        members = groups[family]
        rng.shuffle(members)
        if j < n:
            dev.extend(members[:8 if kind == "numbers" else 4])
        else:
            train.extend(members[:48 if kind == "numbers" else 12])
    return dev, train


def rebuild(rows, spec):
    previous = old.read()
    groups = dict(train=[], dev=[], replay=previous["replay"], guard=previous["guard"])
    selected = defaultdict(list)
    for kind in ("numbers","language"):
        for part in ("train","dev"):
            for index, variant, explain in spec[kind][part]:
                e = rows[kind][index]
                groups[part].extend(render(e, variant, kind, explain))
                if part == "train":
                    selected[kind].append(e)
    return groups, selected


def build():
    stamp = identity()
    rows = reviewed()
    prior = old.read()
    reserved = controls.reserve() | {normal(c["prompt"]) for c in controls.cases()}
    base = Filter(reserved)
    if any(base.matches(text) for _,q,a in prior["replay"] for text in (q,a)):
        raise ValueError("Earlier rehearsal crosses reserve")
    blocked = reserved | {normal(q) for k in ("replay","control","diverse") for _,q,a in prior[k]}
    spec = {name: {"train":[],"dev":[]} for name in rows}
    choices = {kind:split(group,kind) for kind, group in rows.items()}
    seen = set()
    rng = Random(27099)
    for ix, part in enumerate(("dev","train")):
        screen = Filter(blocked)
        for kind, group in rows.items():
            for count, index in enumerate(choices[kind][ix]):
                e = group[index]
                variant = rng.randrange(16)
                explain = part == "train" and kind == "numbers" and count%6 == 0
                turns = render(e, variant, kind, explain)
                key = normal(e["passage"])
                if key in seen or screen.matches(key) or any(screen.matches(s) for _,q,a in turns for s in (q,a)):
                    continue
                seen.add(key)
                spec[kind][part].append([index, variant, explain])
                if part == "dev":
                    blocked.add(key)
                    blocked.update(normal(q) for _,q,a in turns)
            if len(spec[kind][part]) < .85*len(choices[kind][ix]):
                raise ValueError(f"High exclusion rate in {part} {kind}")
    pool, selected = rebuild(rows, spec)
    inventory = old.prior.inventory(pool)
    if (len(pool["dev"]) < 160 or len(pool["train"]) < 3000
            or inventory["train"]["unknown"] < 25
            or len({tuple(e["expression"]) for e in selected["numbers"]}) < 6):
        raise ValueError("Not enough diversity for this experiment")
    if stamp != identity():
        raise ValueError("Sources changed during screening")
    path = RUN / "indices.json"
    if not path.exists():
        save(path, spec)
    if spec != json.loads(path.read_text()):
        raise ValueError("Could not reproduce the split indices")
    return dict(identity=stamp, inventory=inventory, indexes=public.digest(spec),
                split={k:{t:len(v) for t,v in info.items()} for k,info in spec.items()},
                turns=public.digest(pool), examples=public.digest(dict(selected)))


def read():
    spec = json.loads(PIN.read_text())
    if spec["identity"] != identity():
        raise ValueError("Training inputs changed")
    indexes = json.loads((RUN / "indices.json").read_text())
    if public.digest(indexes) != spec["indexes"]:
        raise ValueError("Changed split indices")
    pool, selected = rebuild(reviewed(), indexes)
    if public.digest(pool) != spec["turns"] or public.digest(dict(selected)) != spec["examples"]:
        raise ValueError("Training split changed")
    return pool, selected


if __name__ == "__main__":
    RUN.mkdir(exist_ok=True, mode=0o700)
    record = build()
    if not PIN.exists():
        save(PIN, record)
    if json.loads(PIN.read_text()) != record:
        raise ValueError("Could not reproduce the split")
    print(record["split"], record["inventory"]["train"])
