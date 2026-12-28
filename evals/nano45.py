"""Compare direct neural answers with unchanged and selectively routed 4.4."""
from evals import nano44 as prior
from model.nano44.runtime import guarded
from model.nano45.fit import (ROOT,HERE,read,digest,worker,train,FIT,SEAL,
                              Candidate,identity,lessons)
from model.nano45.runtime import load,numeric

BLIND = ROOT/"blind.json"
OUT = HERE/"results.json"
h = prior.h
replay = prior.old.replay


def collect(label,net,texts,cap):
    import mlx.core as mx
    path = ROOT/(label+".json")
    pin = dict(arm=label,cap=cap,packet=train.public.digest(texts),fit=digest(FIT))
    if not path.exists():
        if OUT.exists():
            raise ValueError("Missing first responses")
        answers = []
        for text in texts:
            ids = worker.nano.prompt_ids(net.tok,text,cap)
            answers.append(worker.nano.generate_counted(mx,net,net.tok,ids,cap)[0])
        train.save(path,dict(pin=pin,answers=answers))
    obj = read(path)
    if obj["pin"]!=pin or len(obj["answers"])!=len(texts):
        raise ValueError("Changed packet")
    return obj["answers"]


def summarize(rows,answers):
    hits = [a.strip()==q["expected"] for q,a in zip(rows,answers,strict=True)]
    return dict(correct=sum(hits),paired=sum(a and b for a,b in zip(hits[::2],hits[1::2])),
                abstentions=sum(v and q["expected"]=="UNKNOWN" for q,v in zip(rows,hits)),hits=hits)


def run():
    seal = read(SEAL)
    pairs = lessons()
    if digest(BLIND)!=seal["blind"] or identity(pairs)!=seal["identity"]:
        raise ValueError("Seal mismatch")
    rows = read(BLIND)
    texts = [r["prompt"] for r in rows]
    if len(set(texts))!=32 or set(texts).intersection(q for q,_ in pairs):
        raise ValueError("Blind overlap")
    weights = read(prior.FIT)["weights"]
    groups,_ = h.prior.repeat.original.packets()
    public = [(g,q) for g in h.refs.OLD.PUBLIC for q in groups[g]]
    prompts = [q["prompt"] for _,q in public]
    base = prior.prior_packet("public",prompts,384)
    assisted = [guarded(q,a,weights) for q,a in zip(prompts,base,strict=True)]
    result = dict(fit=digest(FIT),blind={},public={},changes={},packets={})
    with worker.model_session("benchmark",planner=worker.Planner("eco")):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(8*1024**3)
        mx.set_cache_limit(512*1024**2)
        parent = Candidate().load()
        net = load()
        a = collect("blind42",parent,texts,32)
        b = collect("blind45",net,texts,32)
        old = [guarded(q,v,weights) for q,v in zip(texts,a,strict=True)]
        routed = [v if numeric(q) else u for q,u,v in zip(texts,old,b,strict=True)]
        for k,arm in (("42",a),("44",old),("direct",b),("routed",routed)):
            result["blind"][k] = summarize(rows,arm)
        print("blind",[(k,v["correct"]) for k,v in result["blind"].items()])
        direct = collect("public45",net,prompts,384)
        combined = [v if numeric(q) else u for q,u,v in zip(prompts,assisted,direct,strict=True)]
    # Only the existing isolated public harness executes programming submissions.
    flags = {}
    for k,answers in (("44",assisted),("direct",direct),("routed",combined)):
        flags[k] = replay.grades(public,[dict(answer=a) for a in answers])
        result["public"][k] = replay.categories([q["suite"] for _,q in public],flags[k])
    if sum(flags["44"])!=8:
        raise ValueError("Changed public control")
    for k in ("direct","routed"):
        result["changes"][k] = replay.compare(flags["44"],flags[k])
        result["changes"][k+"_blind"] = replay.compare(result["blind"]["44"]["hits"],
                                                       result["blind"][k]["hits"])
    for k in ("blind42","blind45","public45"):
        result["packets"][k] = digest(ROOT/(k+".json"))
    if not OUT.exists():
        train.save(OUT,result)
    if read(OUT)!=result:
        raise ValueError("First-response mismatch")
    print(result["changes"])


if __name__=="__main__":
    run()
