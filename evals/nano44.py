"""Paired first-answer evaluation, with a positional rendering control."""
from itertools import islice
from pathlib import Path
from evals import nano42 as old, nano42_probe as manual
from model.nano42.data import correct,examples
from model.nano42.runtime import requested,Decoder
from model.nano44.train import Candidate,ROOT,HERE,read,digest,train,FIT,PIN,identity,dataset,p
from model.nano44.binding import resolve

h,worker = old.h,old.replay.worker
PREV = p.BASE/"experiment43"
OUT = HERE/"results.json"


def compare(prompts,baseline,grade,weights):
    result = {}
    before = grade(baseline)
    for label,w in (("order",None),("learned",weights)):
        answers = [resolve(q,a,w) for q,a in zip(prompts,baseline,strict=True)]
        result[label] = old.replay.compare(before,grade(answers))
        result[label]["digest"] = train.public.digest(answers)
    return result


def prior_packet(label,rows,cap):
    sha = (read(old.FIRST)["answers"][label] if label!="nano42_manual" else
           read(Path(manual.__file__).with_suffix(".json"))["answers"][1])
    packet = h.verified(old.ROOT/(label+".json"),sha)
    stamp = packet["stamp"]
    ids = [dict(id=str(i),prompt=q) for i,q in enumerate(rows)]
    if (stamp["model"]!=Candidate().verify() or stamp["cap"]!=cap
            or stamp["packet"]!=h.public.digest(ids)):
        raise ValueError(label)
    return [r["answer"] for r in packet["replies"]]


def retention(weights):
    groups,_ = h.prior.repeat.original.packets()
    public = [(g,c) for g in h.refs.OLD.PUBLIC for c in groups[g]]
    prompts = [c["prompt"] for g,c in public]
    raw = prior_packet("public",prompts,384)
    if any(requested(q)!=(c["suite"]=="bfcl") for q,(_,c) in zip(prompts,public,strict=True)):
        raise ValueError("New public path")
    calls = [(g,c) for g,c in public if c["suite"]=="bfcl"]
    def grade(answers):
        return old.replay.grades(calls,[dict(answer=a) for a in answers])
    result = dict(bfcl=compare([c["prompt"] for _,c in calls],
                  [a for a,q in zip(raw,prompts,strict=True) if requested(q)],grade,weights))
    for label,cases,cap in (("reading",old.replay.prior.nano38_controls.questions()[0][:80],32),
                            ("code",old.replay.nano32_code_cases.held(),h.CAP)):
        texts = [q["prompt"] for q in cases]
        prior_packet(label,texts,cap)
        if any(map(requested,texts)):
            raise ValueError(label)
    if any(row["adapted"] for row in old.routing().values()):
        raise ValueError("Development routing")
    for label,cases in (("transfer",list(islice(examples(True),64))),("nano42_manual",manual.CASES)):
        def exact(answers):
            return [correct(a,t[-2],t[-1]) for t,a in zip(cases,answers,strict=True)]
        texts = [t[0] for t in cases]
        result[label] = compare(texts,prior_packet(label,texts,96),exact,weights)
    return result


def responses(label,net,texts,pin):
    import mlx.core as mx
    path = ROOT/(label+".json")
    stamp = dict(model=pin,label=label,cap=96,packet=train.public.digest(texts))
    if not path.exists():
        if OUT.exists():
            raise ValueError("Missing first answers")
        answers = []
        for q in texts:
            tokens = worker.nano.prompt_ids(net.tok,q,96)
            answers.append(worker.nano.generate_counted(mx,net,net.tok,tokens,96)[0].strip())
        train.save(path,dict(stamp=stamp,answers=answers))
    obj = read(path)
    if obj["stamp"]!=stamp:
        raise ValueError("Stale answers")
    return obj["answers"]


def blind(rows,parents,weights):
    texts = [r["prompt"] for r in rows]
    def grade(answers):
        return [a=="NO_CALL" if q["values"] is None else correct(a,q["name"],q["values"])
                for q,a in zip(rows,answers,strict=True)]
    arms = dict(parents)
    for label,w in (("order",None),("learned",weights)):
        arms[label] = [resolve(q,a,w) for q,a in zip(texts,parents["42"],strict=True)]
    result = {}
    for label,answers in arms.items():
        flags = grade(answers)
        result[label] = dict(**old.replay.compare(grade(parents["42"]),flags),
            calls=sum(ok and q["values"] is not None for ok,q in zip(flags,rows,strict=True)),
            pairs=sum(a and b for a,b in zip(flags[::2],flags[1::2],strict=True)),
            digest=train.public.digest(answers))
    result["from43"] = old.replay.compare(grade(parents["43"]),grade(arms["learned"]))
    return result


def run():
    seal,fit = read(PIN),read(FIT)
    if (fit["seal"]!=digest(PIN) or identity(dataset())!=seal["identity"]
            or any(digest(folder/"blind.json")!=seal[k] for folder,k in ((PREV,"prior"),(ROOT,"blind")))
            or digest(PREV/"binding.safetensors")!=seal["43"]):
        raise ValueError("Seal mismatch")
    weights = fit["weights"]
    result = dict(fit=digest(FIT),retention=retention(weights))
    panels = [read(f/"blind.json") for f in (PREV,ROOT)]
    texts = [q["prompt"] for panel in panels for q in panel]
    if len(set(texts))!=48 or any(len(panel)!=24 for panel in panels):
        raise ValueError("Check panels")
    with worker.model_session("benchmark",planner=worker.Planner("eco")):
        from model.nano42.network import attach,mx
        from evals.nano41 import Pilot
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(8*1024**3)
        mx.set_cache_limit(512*1024**2)
        net = Candidate().load()
        prev = Decoder(net.net,attach(Pilot().load()).restore(PREV/"binding.safetensors"))
        parents = {k:responses(k,n,texts,pin) for k,n,pin in
                   (("42",net,Candidate().verify()),("43",prev,seal["43"]))}
    for i,label in enumerate(("prior","blind")):
        result[label] = blind(panels[i],{k:a[24*i:24*i+24] for k,a in parents.items()},weights)
    if not OUT.exists():
        train.save(OUT,result)
    if read(OUT)!=result:
        raise ValueError("Replay changed")
    print("4.2 retention losses",sum(len(row["learned"]["lost"]) for row in
          [*result["retention"].values(),result["prior"],result["blind"]]))


if __name__=="__main__":
    run()
