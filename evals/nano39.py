"""Diagnostic replay of existing panels only. No adoption or new test selection."""
from collections import Counter
import json
from pathlib import Path
import sys
from evals import nano38_history as h, nano38_controls, nano38_report
from model.nano39.train import REPORT, Decoder, runtime, prepare, digest, train

ROOT = prepare.BASE/"experiment39"
WEIGHTS = ROOT/"pilot.safetensors"
OUTPUT = Path(__file__).with_suffix(".json")


def verify():
    record = json.loads(REPORT.read_text())
    if digest(WEIGHTS)!=record["weights"] or runtime.verify()["weights"]!=record["parent"]:
        raise ValueError("Pilot changed")
    return dict(weights=record["weights"],parent=record["parent"])


def load():
    from model.nano38.network import Language
    net = runtime.load()
    return Decoder(Language("full",net.base).restore(WEIGHTS),net.update,net.spec)


def collect(label, cases, cap):
    worker = h.worker.generator
    rows = [dict(id=str(i),prompt=c["prompt"]) for i,c in enumerate(cases)]
    stamp = dict(model=verify(),packet=h.public.digest(rows),cap=cap,
                 files=prepare.files([Path(__file__), REPORT, REPORT.with_name("__init__.py"),
                                      REPORT.with_name("train.py")]))
    path = ROOT/(label+".json")
    if not path.exists():
        if cap == worker.CAP:
            replies = worker.collect(sys.modules[__name__],rows,"nano-3.9")["cases"]
        else:
            import mlx.core as mx
            planner = worker.Planner("eco")
            with worker.model_session("benchmark",planner=planner):
                mx.set_default_device(mx.gpu)
                net = load()
                replies = []
                for row in rows:
                    if planner(cap).check().max_tokens < cap:
                        raise ValueError("Insufficient budget")
                    ids = worker.nano.prompt_ids(net.tok,row["prompt"],cap)
                    answer,_,_ = worker.nano.generate_counted(mx,net,net.tok,ids,cap)
                    replies.append(dict(id=row["id"],answer=answer))
        train.save(path,dict(stamp=stamp,replies=replies))
    obj = json.loads(path.read_text())
    if obj["stamp"]!=stamp or [r["id"] for r in obj["replies"]]!=[r["id"] for r in rows]:
        raise ValueError("Different responses")
    return [x["answer"] for x in obj["replies"]],digest(path)


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    ref = nano38_report.verified()
    groups,_ = h.prior.repeat.original.packets()
    cases = [(name,c) for name in h.refs.OLD.PUBLIC for c in groups[name]]
    answers,public = collect("public",[c for _,c in cases],384)
    reading = nano38_controls.questions()[0][:80]
    words,reading_sha = collect("reading",reading,32)
    scores = Counter()
    for (name,c),a in zip(cases,answers,strict=True):
        suite = c["suite"]
        if suite in h.shared.trial.grades.nano19.CODE:
            ok = h.shared.trial.grades.grade(name,c,a)
        else:
            grader = h.shared.trial.grades.holdout18 if name=="holdout" else h.public.SUITES[suite]
            ok = grader.grade(c,a)
        scores[suite] += int(ok)
    correct = Counter()
    for c,a in zip(reading,words,strict=True):
        correct[c["skill"]] += int(a.strip()==c["expected"])
    result = dict(identity=verify(),public=public,reading=reading_sha,scores=dict(scores),
                  skills=dict(correct),controls=ref["matrix"],pilot=digest(REPORT))
    train.save(OUTPUT,result)
    print(scores,correct)


if __name__=="__main__":
    main()
