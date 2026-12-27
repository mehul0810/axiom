"""Measure the reader's source selection separately from the final decoder's free answers."""
from collections import Counter
import json
from pathlib import Path

from axiom_resources import Planner,model_session
from evals import nano33_reading as study,nano33_replay as replay,nano33_tasks as tasks,public
from evals.nano12_controls import save
from model.nano import __main__ as nano
from model.nano33 import prepare,runtime

REPORT = Path(__file__).with_suffix(".json")


def inspect_source(mx,net,tok,prompt):
    """No label or choices are passed to the model. Decode the proposed source token."""
    from model.nano33.network import eligible
    x = mx.array([nano.prompt_ids(tok,prompt,32)])
    h,boundary,score = net.update.features(x,net.embeddings)
    pos = boundary[:,None]
    probs = mx.softmax(net.update.logits(h,boundary,pos),axis=-1)
    top = net.base(x,only_last=True)[0].argmax(-1)
    allowed = eligible(mx,x,boundary,pos,top,net.update._surface)
    proposed = int(probs.argmax(-1).item())-1
    if not mx.isfinite(probs).all().item() or not mx.isfinite(score).all().item():
        raise ValueError("Nonfinite reader output")
    return proposed,bool(allowed.item()),score.item()>6.,int(top.item())


def answer_start(tok,prompt,answer):
    tokens = nano.prompt_ids(tok,prompt,32)
    word = tok.encode(" "+answer)
    return prepare.span(tokens,len(tokens)-1,word)


def measure(mx,net,tok,planner,rows,outputs=None):
    counts = Counter()
    for i,row in enumerate(rows):
        if planner(32).check().max_tokens<32:
            raise ValueError("Incomplete generation budget")
        q,a = row["prompt"],row["expected"]
        index,allowed,intent,original = inspect_source(mx,net,tok,q)
        hit = index==answer_start(tok,q,a)
        if outputs is None:
            texts = [nano.generate_counted(mx,model,tok,nano.prompt_ids(tok,q,32),32)[0]
                     for model in (net.base,net)]
        else:
            texts = [outputs[k][i]["answer"] for k in (study.BASE,study.KEY)]
        before,after = [t.strip()==a for t in texts]
        blocked = hit and not allowed and original!=tok.encode(" "+a)[0]
        counts.update(total=1,correct_source=int(hit),intent=int(intent),
                      eligible_start=int(allowed),correct_source_blocked=int(hit and not allowed),
                      correct_source_different_token_protected=int(blocked),
                      correct_source_failed_answer=int(hit and not after),
                      correct_source_and_answer=int(hit and after),
                      different_source_correct_answer=int(not hit and after),
                      prior=int(before),candidate=int(after),gains=int(after and not before),
                      losses=int(before and not after),changed=int(texts[0]!=texts[1]))
    return dict(counts)


def sequence_losses(mx,net,planner):
    """Locate regressions from a sealed replay without exposing its text."""
    evidence = json.loads(replay.REPORT.read_text())["retention"]
    kinds,offsets = Counter(),Counter()
    for name,rows in replay.refs.OLD.raw_rows().items():
        lost = set(evidence["groups"][name]["lost_ids"])
        for i,kind,start,seq in rows:
            if i not in lost:
                continue
            planner.before_load()
            expected = list(seq[start:])
            x = mx.array([seq[:-1]])
            first,second = [m(x)[0][0,start-1:].argmax(-1).tolist() for m in (net.base,net)]
            if first!=expected or second==expected:
                raise ValueError("Changed sequence outcome")
            offset = next(j for j,(a,b) in enumerate(zip(first,second,strict=True)) if a!=b)
            offsets[str(offset)] += 1
            kinds[kind] += 1
    if sum(kinds.values())!=evidence["losses"]:
        raise ValueError("Missing lost sequence")
    return dict(by_task=dict(kinds),first_error_zero_based=dict(offsets))


def exercise_patterns():
    """Compare strings, including rejected ones. Never repair or run them here."""
    packets = tasks.read()
    changes = {}
    for name,(_,arms) in packets.items():
        changes[name] = sum(a["answer"]!=b["answer"]
                            for a,b in zip(arms[tasks.BASE],arms[tasks.KEY],strict=True))
    styles = {}
    rows,arms = packets["fresh"]
    for style in tasks.STYLES:
        texts = [item["answer"] for row,item in zip(rows,arms[tasks.KEY],strict=True)
                 if row["style"]==style]
        if len(texts)!=24:
            raise ValueError("Incomplete instruction group")
        styles[style] = dict(unique=len(set(texts)),admitted=sum(
            tasks.old.admissible(t) is not None for t in texts))
    status = json.loads(tasks.REPORT.read_text())["code_status"][tasks.KEY]
    if sum(v["admitted"] for v in styles.values())!=48-status.get("rejected",0):
        raise ValueError("Code diagnostic differs from sealed grades")
    return dict(changes=changes,styles=styles)


def label_overlap(groups,rows,outputs):
    """Post-hoc breakdown only. Word exposure in the parent is unknown."""
    labels = {a.casefold() for group in groups for _,_,a,_ in group if a}
    counts = {k:Counter() for k in ("seen","new")}
    for row,prior,current in zip(rows,outputs[study.BASE],outputs[study.KEY],strict=True):
        word = row["expected"]
        before,after = [item["answer"].strip()==word for item in (prior,current)]
        bucket = "seen" if word.casefold() in labels else "new"
        counts[bucket].update(total=1,prior=int(before),candidate=int(after),
                              gains=int(after and not before),losses=int(before and not after))
    return dict(unique_labels=len(labels),**{k:dict(v) for k,v in counts.items()})


def run():
    paths = [Path(__file__),runtime.PIN,prepare.PIN,study.FIRST,study.REPORT,replay.REPORT,
             tasks.PIN,tasks.REPORT]
    stamp = prepare.files(paths)
    dev = [dict(prompt=q,expected=a) for group in prepare.load(True) for _,q,a,_ in group]
    fresh,groups,prompts,identity,_,_ = study.inputs()
    report = json.loads(study.REPORT.read_text())
    first = json.loads(study.public_worker.verified(study.FIRST,report["first"]))
    outputs = {}
    for k in (study.BASE,study.KEY):
        rows = fresh+groups["confirm32"]+study.prior.historical_rows(groups) if k==study.KEY else fresh
        _,arm = study.collect_arm(k,rows,prompts if k==study.KEY else [],identity,first)
        outputs[k] = arm["rows"][:160]
    if len(dev)!=384 or len(fresh)!=160:
        raise ValueError("Incomplete development controls")
    planner = Planner("eco")
    result = dict(exercises=exercise_patterns())
    result["primary_labels"] = label_overlap(prepare.load(),fresh[:80],{k:v[:80] for k,v in outputs.items()})
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7*1024**3)
        mx.set_cache_limit(512*1024**2)
        net,tok = runtime.load(),nano.Tokenizer()
        result["sequence_losses"] = sequence_losses(mx,net,planner)
        result["development"] = measure(mx,net,tok,planner,dev)
        for i,key in enumerate(("fresh","crossover")):
            block = slice(80*i,80*(i+1))
            measurement = measure(mx,net,tok,planner,fresh[block],{k:r[block] for k,r in outputs.items()})
            if any(measurement[f]!=report[key]["results"][k]["exact"]["correct"]
                   for f,k in (("prior",study.BASE),("candidate",study.KEY))):
                raise ValueError("Mismatched diagnostic")
            result[key] = measurement
    record = dict(files=stamp,inputs=public.digest((dev,fresh)),results=result)
    if stamp!=prepare.files(paths):
        raise ValueError("Changed diagnostic")
    if not REPORT.exists():
        save(REPORT,record)
    if json.loads(REPORT.read_text())!=record:
        raise ValueError("Inconsistent source selection")
    print(result)


if __name__=="__main__":
    run()
