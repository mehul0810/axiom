"""Matched first-response replay. Execute code only through the original isolated graders."""
from collections import Counter
import json
from pathlib import Path

from evals import nano32_code_cases, nano32_tasks, nano39_code
from model.nano40.train import ROOT, HERE, SIZES, prior, prepare, train, stamp, build, digest

h = prior.h
worker = h.worker.generator
read = prior.runtime.read


class Arm:
    def __init__(self,size):
        self.size = size
        self.folder = ROOT/size
        self.fit = HERE/(size+".json")
        self.weights = self.folder/"model.safetensors"

    def verify(self):
        fit = read(self.fit)
        if (fit["identity"]!=stamp() or digest(self.weights)!=fit["weights"]
                or fit["targets"]!=5000382 or fit["parameters"]!=SIZES[self.size]):
            raise ValueError("Unmatched fit")
        return dict(parent=fit["identity"]["parent"],weights=fit["weights"])

    def load(self):
        self.verify()
        model,net = build(self.size)
        net.base = model.restore(self.weights)
        return net

    def collect(self,label,cases,cap):
        rows = [dict(id=str(i),prompt=c["prompt"]) for i,c in enumerate(cases)]
        identity = dict(model=self.verify(),packet=h.public.digest(rows),cap=cap,
                        source=digest(Path(__file__)),report=digest(self.fit))
        path = self.folder/(label+".json")
        if not path.exists():
            if cap==worker.CAP:
                replies = worker.collect(self,rows,"axiom-4.0-"+self.size)["cases"]
            else:
                import mlx.core as mx
                planner = worker.Planner("eco")
                with worker.model_session("benchmark",planner=planner):
                    mx.set_default_device(mx.gpu)
                    mx.set_memory_limit(7*1024**3)
                    mx.set_cache_limit(512*1024**2)
                    net = self.load()
                    replies = []
                    for row in rows:
                        if planner(cap).check().max_tokens<cap:
                            raise ValueError("Insufficient budget")
                        ids = worker.nano.prompt_ids(net.tok,row["prompt"],cap)
                        answer,_,_ = worker.nano.generate_counted(mx,net,net.tok,ids,cap)
                        replies.append(dict(id=row["id"],answer=answer))
            if self.verify()!=identity["model"]:
                raise ValueError("Checkpoint changed")
            train.save(path,dict(stamp=identity,replies=replies))
        obj = read(path)
        if obj["stamp"]!=identity or [r["id"] for r in obj["replies"]]!=[r["id"] for r in rows]:
            raise ValueError("Changed responses")
        return obj["replies"],digest(path)


def compare(old,new):
    pairs = list(zip(old,new,strict=True))
    return dict(total=len(pairs),before=sum(old),after=sum(new),
                gains=sum(b and not a for a,b in pairs),
                lost=[i for i,(a,b) in enumerate(pairs) if a and not b])


def grades(cases,answers):
    passed = []
    for (name,c),row in zip(cases,answers,strict=True):
        suite = c["suite"]
        if suite in h.shared.trial.grades.nano19.CODE:
            ok = h.shared.trial.grades.grade(name,c,row["answer"])
        else:
            grader = h.shared.trial.grades.holdout18 if name=="holdout" else h.public.SUITES[suite]
            ok = grader.grade(c,row["answer"])
        passed.append(bool(ok))
    return passed


def categories(labels,flags):
    counts = Counter()
    for label,flag in zip(labels,flags,strict=True):
        counts[label] += int(flag)
    return dict(counts)


def benchmark(size):
    output = Path(__file__).with_name("nano40_"+size+".json")
    if output.exists():
        raise FileExistsError(output)
    arm = Arm(size)
    ref = prior.nano38_report.verified()["matrix"]
    old,python = read(prior.OUTPUT),read(Path(nano39_code.__file__).with_suffix(".json"))
    if old["controls"]!=ref or old["identity"]!=python["identity"] or old["identity"]!=prior.verify():
        raise ValueError("Control changed")
    groups,_ = h.prior.repeat.original.packets()
    cases = [(name,c) for name in h.refs.OLD.PUBLIC for c in groups[name]]
    panel = prior.nano38_controls.questions()[0][:80]
    code = nano32_code_cases.held()
    nano32_tasks.check_pairs(code)
    if h.public.digest(code)!=python["packet"]:
        raise ValueError("Different programs")
    record = dict(identity=arm.verify(),fit=digest(arm.fit),responses={},changes={})
    pairs = {}
    for label,rows,cap,sha in (("public",[c for _,c in cases],384,old["public"]),
                               ("reading",panel,32,old["reading"]),("code",code,h.CAP,python["answers"])):
        orig = h.verified(prior.ROOT/(label+".json"),sha)
        first,record["responses"][label] = arm.collect(label,rows,cap)
        meta = read(arm.folder/(label+".json"))["stamp"]
        if any(orig["stamp"][k]!=meta[k] for k in ("packet","cap")):
            raise ValueError("Changed comparison packet")
        pairs[label] = orig["replies"],first
        print(size,label,"collected",flush=True)
    public = [grades(cases,a) for a in pairs["public"]]
    reading = [[r["answer"].strip()==q["expected"] for r,q in zip(a,panel,strict=True)]
               for a in pairs["reading"]]
    for key,flags,labels in (("scores",public,[c["suite"] for _,c in cases]),
                             ("skills",reading,[c["skill"] for c in panel])):
        if categories(labels,flags[0])!=old[key]:
            raise ValueError("3.9 recount changed")
        record[key] = categories(labels,flags[1])
    programs = [[],[]]
    for start in (0,24):
        tasks = code[start:start+24]
        outcomes = h.old.grade_code(tasks,{i:a[start:start+24] for i,a in enumerate(pairs["code"])})["decisions"]
        for i,flags in enumerate(programs):
            flags.extend(outcomes[i][c["id"]]=="passed" for c in tasks)
    for i,flags in enumerate(programs):
        counts = dict(specification=sum(flags[:24]),email=sum(flags[24:]),
                      both=sum(a and b for a,b in zip(flags[:24],flags[24:],strict=True)))
        if not i and any(python[k]!=v for k,v in counts.items()):
            raise ValueError("3.9 programming recount changed")
    record["programs"] = counts
    for key,flags in (("public",public),("reading",reading),("code",programs)):
        record["changes"][key] = compare(*flags)
    train.save(output,record)
    print(record["changes"])


if __name__=="__main__":
    import sys
    benchmark(sys.argv[1])
