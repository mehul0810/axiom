"""Post-fit attribution. Never decode alternatives or choose weights using these results."""
from collections import Counter
import json
from pathlib import Path

from axiom_resources import Planner,model_session
from evals import nano34_reading as reading,nano34_tasks as tasks,nano34_replay as replay
from evals.nano12_controls import save
from evals.nano33_diagnostic import answer_start
from evals.nano34_reading import BASE,KEY
from model.nano import __main__ as nano
from model.nano34 import prepare,runtime

REPORT = Path(__file__).with_suffix(".json")


def evidence(mx,net,tok,planner,rows,answers):
    """Measure selection by the encoder apart from the final blend."""
    counts = Counter()
    for row,before,after in zip(rows,answers[BASE],answers[KEY],strict=True):
        planner.before_load()
        q,a = row["prompt"],row["expected"]
        x = mx.array([nano.prompt_ids(tok,q,32)])
        _,_,intent,logits = net.update.encode(x,net.embeddings)
        mode = int(intent.argmax(-1).item())
        proposed = int(logits.argmax(-1).item())
        if not mx.isfinite(intent).all().item() or not mx.isfinite(logits).all().item():
            raise ValueError("Nonfinite encoder output")
        hit = proposed==answer_start(tok,q,a)
        old,new = before["answer"].strip()==a,after["answer"].strip()==a
        counts[("preserve","read","write","missing")[mode]] += 1
        counts.update(total=1,prior=int(old),candidate=int(new),correct_position=int(hit),
                      correct_position_and_answer=int(hit and new),
                      correct_position_wrong_answer=int(hit and not new),
                      previous_correct_lost=int(old and not new),
                      changed=int(before["answer"]!=after["answer"]))
    return dict(counts)


def code_patterns():
    rows,arms = tasks.read()["fresh"]
    result = {}
    for name in tasks.STYLES:
        pairs = [(a["answer"],b["answer"]) for row,a,b in zip(rows,arms[BASE],arms[KEY],strict=True)
                 if row["style"]==name]
        if len(pairs)!=24:
            raise ValueError("Incomplete exercise comparison")
        result[name] = dict(changed=sum(a!=b for a,b in pairs),unique=len({b for a,b in pairs}),
                            admitted=sum(tasks.old.admissible(b) is not None for a,b in pairs))
    status = json.loads(tasks.REPORT.read_text())["code_status"][KEY]
    if sum(row["admitted"] for row in result.values())!=48-status.get("rejected",0):
        raise ValueError("Inconsistent number of runnable answers")
    return result


def losses():
    totals = json.loads(replay.REPORT.read_text())["retention"]
    counts = Counter()
    for name,rows in replay.archive.refs.OLD.raw_rows().items():
        ids = set(totals["groups"][name]["lost_ids"])
        counts.update(label for i,label,_,_ in rows if i in ids)
    if sum(counts.values())!=totals["losses"]:
        raise ValueError("Inconsistent loss count")
    return dict(counts)


def run():
    paths = [Path(__file__),runtime.PIN,prepare.PIN,reading.FIRST,reading.REPORT,
             tasks.PIN,tasks.REPORT,replay.REPORT]
    stamp = prepare.files(paths)
    fresh,groups,prompts,identity,_ = reading.inputs()
    report = json.loads(reading.REPORT.read_text())
    first = json.loads(reading.public_worker.verified(reading.FIRST,report["first"]))
    outputs = {}
    for key in (BASE,KEY):
        rows = fresh+reading.historical_rows(groups) if key==KEY else fresh
        _,arm = reading.collect_arm(key,rows,prompts if key==KEY else [],identity,first)
        outputs[key] = arm["rows"][:160]
    result = dict(programs=code_patterns(),sequence_losses=losses())
    planner = Planner("eco")
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7*1024**3)
        mx.set_cache_limit(512*1024**2)
        net,tok = runtime.load(),nano.Tokenizer()
        for i,name in enumerate(("fresh","crossover")):
            cut = slice(i*80,(i+1)*80)
            info = evidence(mx,net,tok,planner,fresh[cut],{k:r[cut] for k,r in outputs.items()})
            if any(info[f]!=report[name]["results"][k]["exact"]["correct"]
                   for f,k in (("prior",BASE),("candidate",KEY))):
                raise ValueError("Mismatched reading diagnostic")
            result[name] = info
    record = dict(files=stamp,results=result)
    if stamp!=prepare.files(paths):
        raise ValueError("Changed diagnostic inputs")
    if not REPORT.exists():
        save(REPORT,record)
    if json.loads(REPORT.read_text())!=record:
        raise ValueError("Changed diagnostic")
    print(result)


if __name__=="__main__":
    run()
