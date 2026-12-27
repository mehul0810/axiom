"""Describe the frozen recovery proposals. No alternative generation or scoring."""
from collections import Counter
import json
from pathlib import Path

from evals import nano34_development as dev, nano34_recovery_development as second
from evals import nano34_recovery_reading as reading, nano34_recovery_tasks as tasks
from evals.nano12_controls import save
from evals.nano34_code_dev import packet
from evals.nano34_recovery_report import PIN, load, read
from model.nano.tokenizer import EOS
from model.nano34 import evidence, prepare, recovery

REPORT = Path(__file__).with_suffix(".json")


def abstentions():
    rows = dev.packet()
    fields = [(row["kind"], field) for row in rows
              for field in ("prompt", "control", "missing") if field in row]
    arms = {}
    for module in (dev, second):
        raw = json.loads(dev.public_worker.verified(module.PRIVATE, load(module.FIRST)["answers"]))
        if module is dev:
            arms.update(raw["answers"])
        else:
            arms[module.KEY] = raw["answers"]
    result = {}
    for name, outputs in arms.items():
        counts = Counter()
        for (kind, field), (answer, _, _) in zip(fields, outputs, strict=True):
            if field == "prompt":
                counts[kind] += int(answer.strip() == "unknown")
        result[name] = dict(counts)
    return result


def words(net, rows, answers):
    counts = Counter()
    for row, output in zip(rows, answers, strict=True):
        prompt, expected = row["prompt"], row["expected"]
        ids = tuple(net.tok.encode(prompt))
        proposal = net.predict(ids)
        word, confidence = evidence.propose(prompt, net.meta["idf"], net.weights)
        names, _ = evidence.candidates(prompt, net.meta["idf"])
        correct = output["answer"].strip() == expected
        if proposal:
            if len(ids)+2+len(proposal) > recovery.LIMIT or proposal[-1] != EOS:
                raise ValueError("Partial update requires separate attribution")
            if output["answer"].strip() != net.tok.decode(proposal[:-1]).strip():
                raise ValueError("Proposal differs from the saved first response")
        counts.update(total=1, available=int(expected in names), proposed_correct=int(word == expected),
                      confident_correct=int(word == expected and confidence >= net.floor),
                      active=int(bool(proposal)), active_correct=int(bool(proposal) and correct),
                      correct=int(correct))
    return dict(counts)


def programs(net, rows):
    """Exact reference support is descriptive. Only execution determines correctness."""
    counts = Counter()
    for row in rows:
        seq = [*net.tok.encode(row["expected"]), EOS]
        columns = net.meta["layout"].get(str(len(seq)), [])
        possible = len(columns) == len(seq) and all(
            token in options for token, options in zip(seq, columns, strict=True))
        proposal = net.predict(tuple(net.tok.encode(row["prompt"])))
        counts.update(total=1, reference_in_layout=int(possible),
                      proposed_program=int(net.tok.decode(proposal).startswith("def ")),
                      proposed_reference=int(tuple(seq) == proposal))
    return dict(counts)


def run():
    report = read()
    paths = [Path(__file__), PIN, recovery.PIN, reading.REPORT, tasks.REPORT, second.REPORT,
             dev.FIRST, second.FIRST, reading.FIRST, tasks.PIN]
    stamp = prepare.files(paths)
    net = recovery.Decoder(None, *recovery.tensors(), recovery.verify()["calibration"]["floor"])
    fresh, groups, prompts, identity, _ = reading.inputs()
    first = load(reading.FIRST)
    _, arm = reading.collect_arm(reading.KEY, fresh + reading.historical_rows(groups), prompts, identity, first)
    result = dict(false_abstentions=abstentions(), development=programs(net, packet()))
    for i, name in enumerate(("fresh", "crossover")):
        subset = slice(i*80, (i+1)*80)
        result[name] = words(net, fresh[subset], arm["rows"][subset])
        column = "reading" if i == 0 else "crossover"
        if result[name]["correct"] != report["matrix"][reading.KEY][column]:
            raise ValueError("Wrong reading totals")
    cases, _ = tasks.read()["fresh"]
    for style in tasks.STYLES:
        result[style] = programs(net, [r for r in cases if r["style"] == style])
    record = dict(files=stamp, results=result)
    if stamp != prepare.files(paths):
        raise ValueError("Changed inputs during diagnosis")
    if not REPORT.exists():
        save(REPORT, record)
    if record != load(REPORT):
        raise ValueError("Changed diagnosis")
    print(result)


if __name__ == "__main__":
    run()
