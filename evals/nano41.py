"""Replay first answers with frozen 4.0 controls. Only --grade executes submissions."""
import argparse
import ast
from collections import Counter
from pathlib import Path
from evals import nano40 as replay, nano40_report
from model.nano41.train import (BASE, REPORT, ROOT, PIN, LIMITS, FRACTIONS, digest,
                                read, stamp, build, train, acceptable)
from model.nano41.data import p

OUTPUT = Path(__file__).with_suffix(".json")
CONTROL = OUTPUT.with_name("nano40_75.json")
CODE = OUTPUT.with_name("nano39_code.json")
FIRST = OUTPUT.with_name("nano41_first.json")
h = replay.h


def validate(fit):
    spec = read(PIN)
    stages = fit["stages"]
    if (fit["identity"]["data"]!=digest(PIN) or fit["identity"]["parent"]!=read(BASE.fit)["weights"]
            or len(stages)!=len(LIMITS) or fit["targets"]!=spec["targets"]):
        raise ValueError("Incomplete continuation")
    weight = fit["identity"]["parent"]
    seen = 0
    for limit,stage in zip(LIMITS,stages,strict=True):
        seen += stage["targets"]
        attempts = stage["checks"]
        if (not limit<=seen<limit+2048 or not attempts
                or tuple(v["fraction"] for v in attempts)!=FRACTIONS[:len(attempts)]
                or any(acceptable(v["losses"]) for v in attempts[:-1])):
            raise ValueError("Invalid backtracking sequence")
        if acceptable(attempts[-1]["losses"]):
            if stage["fraction"]!=attempts[-1]["fraction"]:
                raise ValueError("Different accepted fraction")
            weight = stage["weights"]
        elif (len(attempts)!=len(FRACTIONS) or stage["fraction"] or weight!=stage["weights"]):
            raise ValueError("Rejected stage modified weights")
    if not stages[0]["fraction"] or weight!=fit["weights"] or seen!=fit["targets"]:
        raise ValueError("Invalid checkpoint")
    previous = read(OUTPUT.with_name("nano40_retention_75.json"))["changes"]
    for mode in ("base","integrated"):
        for k,total in dict(article=128,tasks=282,guard=864).items():
            row = fit["changes"][mode][k]
            if nano40_report.validate(row,total) or row["before"]!=previous[mode][k]["after"]:
                raise ValueError("Development regression")


class Pilot(replay.Arm):
    def __init__(self):
        self.folder = ROOT
        self.fit = REPORT
        self.size = "75"
        records = read(REPORT)["stages"]
        idx = max(i for i,s in enumerate(records) if s["fraction"])
        self.weights = ROOT/f"stage-{idx}.safetensors"

    def verify(self):
        fit = read(REPORT)
        validate(fit)
        if stamp()!=fit["identity"] or digest(self.weights)!=fit["weights"]:
            raise ValueError("Changed model")
        return dict(parent=fit["identity"]["parent"],weights=fit["weights"])

    def collect(self,label,cases,cap):
        if cap!=replay.worker.CAP:
            return super().collect(label,cases,cap)
        rows = [dict(id=str(i),prompt=c["prompt"]) for i,c in enumerate(cases)]
        meta = dict(model=self.verify(),packet=h.public.digest(rows),cap=cap,
                    source=digest(Path(__file__)),report=digest(REPORT))
        path = ROOT/(label+".json")
        if not path.exists():
            replies = replay.worker.collect(self,rows,"axiom-4.1")["cases"]
            train.save(path,dict(stamp=meta,replies=replies))
        obj = read(path)
        if obj["stamp"]!=meta or [r["id"] for r in obj["replies"]]!=[r["id"] for r in rows]:
            raise ValueError("Different packet")
        return obj["replies"],digest(path)


def shape(answer):
    try:
        body = ast.parse(answer.strip()).body
    except (SyntaxError,ValueError,RecursionError):
        return "invalid"
    if len(body)==1 and isinstance(body[0],ast.Expr) and isinstance(body[0].value,ast.Call):
        return "call"
    if any(isinstance(n,ast.FunctionDef) for n in body):
        return "definition"
    return "other"


def benchmark(grade):
    pilot = Pilot()
    control = read(CONTROL)
    if control["identity"]!=BASE.verify():
        raise ValueError("Wrong comparison")
    groups,_ = h.prior.repeat.original.packets()
    cases = [(name,c) for name in h.refs.OLD.PUBLIC for c in groups[name]]
    panel = replay.prior.nano38_controls.questions()[0][:80]
    code = replay.nano32_code_cases.held()
    replay.nano32_tasks.check_pairs(code)
    if h.public.digest(code)!=read(CODE)["packet"]:
        raise ValueError("Changed coding tests")
    meta = dict(model=pilot.verify(),files=p.files([REPORT,CONTROL,CODE,Path(__file__),
                Path(replay.__file__),Path(nano40_report.__file__),PIN]),answers={})
    pairs = {}
    for name,rows,cap in (("public",[c for _,c in cases],384),("reading",panel,32),("code",code,h.CAP)):
        old = h.verified(BASE.folder/(name+".json"),control["responses"][name])
        answers,meta["answers"][name] = pilot.collect(name,rows,cap)
        info = read(ROOT/(name+".json"))["stamp"]
        if any(info[k]!=old["stamp"][k] for k in ("packet","cap")):
            raise ValueError("Mismatched prompts")
        pairs[name] = old["replies"],answers
        print(name,len(answers),flush=True)
    if not FIRST.exists():
        train.save(FIRST,meta)
    if read(FIRST)!=meta:
        raise ValueError("Different first responses")
    if not grade:
        return
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    public = [replay.grades(cases,a) for a in pairs["public"]]
    reading = [[r["answer"].strip()==q["expected"] for q,r in zip(panel,a,strict=True)]
               for a in pairs["reading"]]
    result = dict(first=digest(FIRST),changes={},formats=[])
    for name,rows,labels in (("scores",public,[c["suite"] for _,c in cases]),
                             ("skills",reading,[q["skill"] for q in panel])):
        if replay.categories(labels,rows[0])!=control[name]:
            raise ValueError("4.0 recount changed")
        result[name] = replay.categories(labels,rows[1])
    for answers in pairs["public"]:
        result["formats"].append(dict(Counter(shape(a["answer"]) for (_,q),a in
                                  zip(cases,answers,strict=True) if q["suite"]=="bfcl")))
    programs = [[],[]]
    for start in (0,24):
        tasks = code[start:start+24]
        arms = {i:a[start:start+24] for i,a in enumerate(pairs["code"])}
        outcomes = h.old.grade_code(tasks,arms)["decisions"]
        for i,flags in enumerate(programs):
            flags.extend(outcomes[i][c["id"]]=="passed" for c in tasks)
    for i,flags in enumerate(programs):
        counts = dict(specification=sum(flags[:24]),email=sum(flags[24:]),
                      both=sum(a and b for a,b in zip(flags[:24],flags[24:],strict=True)))
        if not i and counts!=control["programs"]:
            raise ValueError("4.0 program scores changed")
    result["programs"] = counts
    for label,flags in (("public",public),("reading",reading),("code",programs)):
        result["changes"][label] = replay.compare(*flags)
    train.save(OUTPUT,result)
    print(result)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grade",action="store_true")
    benchmark(parser.parse_args().grade)
