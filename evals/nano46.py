"""Matched neural and explicit-routing controls. No selection from blind scores."""
from evals import nano45 as old
from model.nano45.select import explicit
from model.nano45.runtime import load as previous
from model.nano46.fit import (HERE,ROOT,PIN,ARMS,read,digest,train,worker,Pilot,
                              identity,encode,examples,p)

BLIND = ROOT/"blind.json"
OUT = HERE/"results.json"


def load(label):
    from model.nano42.network import attach
    fit = read(HERE/(label+".json"))
    path = ROOT/(label+".safetensors")
    if fit["seal"]!=digest(PIN) or fit["weights"]!=digest(path) or fit["coefficient"]!=ARMS[label]:
        raise ValueError("Fit mismatch")
    model = Pilot().load()
    net = attach(model).restore(path)
    net.tok = model.tok
    return net


def collect(net,label,texts,cap):
    import mlx.core as mx
    path = ROOT/(label+".json")
    stamp = dict(label=label,packet=train.public.digest(texts),cap=cap,seal=digest(PIN),
                 fits={k:digest(HERE/(k+".json")) for k in ARMS})
    if not path.exists():
        if OUT.exists():
            raise ValueError("Missing first answers")
        replies = []
        for q in texts:
            ids = worker.nano.prompt_ids(net.tok,q,cap)
            replies.append(worker.nano.generate_counted(mx,net,net.tok,ids,cap)[0])
        train.save(path,dict(stamp=stamp,answers=replies))
    obj = read(path)
    if stamp!=obj["stamp"] or len(obj["answers"])!=len(texts):
        raise ValueError("Changed packet")
    return obj["answers"]


def run():
    pairs = examples()
    _,order = encode(pairs)
    pin = read(PIN)
    if pin["identity"]!=identity(pairs,order) or pin["blind"]!=digest(BLIND):
        raise ValueError("Seal mismatch")
    rows = read(BLIND)
    texts = [r["prompt"] for r in rows]
    if len(set(texts))!=32 or set(texts).intersection(q for q,a in pairs):
        raise ValueError("Invalid blind packet")
    groups,_ = old.h.prior.repeat.original.packets()
    public = [(g,c) for g in old.h.refs.OLD.PUBLIC for c in groups[g]]
    prompts = [c["prompt"] for _,c in public]
    base = old.prior.prior_packet("public",prompts,384)
    weights = read(old.prior.FIT)["weights"]
    def assist(qs,answers):
        return [old.guarded(q,a,weights) for q,a in zip(qs,answers,strict=True)]
    assisted = assist(prompts,base)
    def grade(a):
        return old.replay.grades(public,[dict(answer=s) for s in a])
    def route(qs,a,b):
        return [v if explicit(q) else u for q,u,v in zip(qs,a,b,strict=True)]
    result = dict(pin=digest(PIN),blind={},public={},packets={})
    arms = {"44":assisted}
    with worker.model_session("benchmark",planner=worker.Planner("eco")):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(8*1024**3)
        mx.set_cache_limit(512*1024**2)
        parent = old.Candidate().load()
        parent.net.base.tok = parent.tok
        for key in ("44","bare","45","plain","contrast"):
            net = (parent if key=="44" else parent.net.base if key=="bare" else
                   previous() if key=="45" else load(key))
            replies = collect(net,"blind_"+key,texts,32)
            if key=="44":
                control = assist(texts,replies)
                replies = control
            result["blind"][key] = old.summarize(rows,replies)
            print(key,result["blind"][key]["correct"])
            if key in ARMS:
                result["blind"][key+"_route"] = old.summarize(rows,route(texts,control,replies))
                arms[key] = collect(net,"public_"+key,prompts,384)
                arms[key+"_route"] = route(prompts,assisted,arms[key])
            del net
    flags = {key:grade(answers) for key,answers in arms.items()}
    if sum(flags["44"])!=8:
        raise ValueError("Incorrect baseline")
    for key,v in flags.items():
        result["public"][key] = dict(changes=old.replay.compare(flags["44"],v),
            scores=old.replay.categories([q["suite"] for _,q in public],v))
    for name in ("blind_44","blind_bare","blind_45","blind_plain","blind_contrast","public_plain","public_contrast"):
        result["packets"][name] = digest(ROOT/(name+".json"))
    if not OUT.exists():
        train.save(OUT,result)
    if read(OUT)!=result:
        raise ValueError("Different first responses")


if __name__=="__main__":
    run()
