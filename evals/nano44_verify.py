"""CPU recount of the post-fit safety boundary against immutable first answers."""
from pathlib import Path
from itertools import islice
from evals import nano44 as run
from model.nano44 import runtime
from model.nano44.train import fit,identity,dataset,read,digest,train,FIT,PIN,ROOT,HERE
from model.nano42.data import correct,examples

OUT = HERE/"guarded.json"


def verify():
    data = dataset()
    pin = read(PIN)
    weights = read(FIT)["weights"]
    if (identity(data)!=pin["identity"] or digest(PIN)!=read(FIT)["seal"]
            or fit(data)!=weights or read(run.OUT)["fit"]!=digest(FIT)):
        raise ValueError("Training reproduction failed")
    result = dict(source=digest(Path(__file__)),runtime=digest(Path(runtime.__file__)),
                  first=digest(run.OUT),packets={})

    def compare(prompts,original,grade):
        guarded = [runtime.guarded(q,a,weights) for q,a in zip(prompts,original,strict=True)]
        return run.old.replay.compare(grade(original),grade(guarded))

    groups,_ = run.h.prior.repeat.original.packets()
    public = [(g,c) for g in run.h.refs.OLD.PUBLIC for c in groups[g]]
    prompts = [q["prompt"] for _,q in public]
    raw = run.prior_packet("public",prompts,384)
    calls = [(g,c) for g,c in public if c["suite"]=="bfcl"]
    result["bfcl"] = compare([c["prompt"] for _,c in calls],
        [a for a,(_,c) in zip(raw,public,strict=True) if c["suite"]=="bfcl"],
        lambda arm:run.old.replay.grades(calls,[dict(answer=a) for a in arm]))
    for key,tests in (("transfer",list(islice(examples(True),64))),("nano42_manual",run.manual.CASES)):
        texts = [t[0] for t in tests]
        result[key] = compare(texts,run.prior_packet(key,texts,96),
            lambda arm:[correct(a,t[-2],t[-1]) for t,a in zip(tests,arm,strict=True)])
    panels = []
    for key,folder in (("prior",run.PREV),("blind",ROOT)):
        path = folder/"blind.json"
        if digest(path)!=pin[key]:
            raise ValueError(key)
        rows = read(path)
        panels.extend(rows)
        if {r["prompt"] for r in rows}.intersection(q for q,_,_ in data):
            raise ValueError("Training overlap")
    texts = [q["prompt"] for q in panels]
    for label in ("42","43"):
        path = ROOT/(label+".json")
        packet = read(path)
        answers = packet["answers"]
        if (len(answers)!=48 or not all(isinstance(a,str) for a in answers)
                or packet["stamp"]!=dict(label=label,cap=96,packet=train.public.digest(texts),
                    model=pin["43"] if label=="43" else pin["identity"]["parent"])
                or read(run.PREV/(label+".json"))["replies"][:24]!=answers[:24]):
            raise ValueError("Parent replay mismatch")
        result["packets"][label] = digest(path)
        for i,key in enumerate(("prior","blind")):
            rows = panels[i*24:i*24+24]
            base = answers[i*24:i*24+24]
            if train.public.digest(base)!=read(run.OUT)[key][label]["digest"]:
                raise ValueError(label)
            if label=="42":
                result[key] = compare([q["prompt"] for q in rows],base,lambda arm:[
                    a=="NO_CALL" if q["values"] is None else correct(a,q["name"],q["values"])
                    for a,q in zip(arm,rows,strict=True)])
    if not OUT.exists():
        train.save(OUT,result)
    if read(OUT)!=result:
        raise ValueError("Recount mismatch")
    print(result)


if __name__=="__main__":
    verify()
