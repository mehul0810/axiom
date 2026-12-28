"""Local lineage, budget, routing and first-answer checks."""
from pathlib import Path
from evals import nano46 as r,nano46_retention as checks
from evals.nano40_report import validate
from model.nano44 import runtime
from model.nano45 import fit as before,select
from model.nano46.fit import learning

read,digest = r.read,r.digest


def controls():
    prior = r.old.prior
    guard = read(prior.HERE/"guarded.json")
    if (guard["runtime"]!=digest(Path(runtime.__file__)) or guard["first"]!=digest(prior.OUT)
            or read(prior.OUT)["fit"]!=digest(prior.FIT) or read(prior.FIT)["seal"]!=digest(prior.PIN)
            or any(digest(r.p.ROOT/k)!=v for k,v in read(prior.PIN)["identity"]["files"].items())):
        raise ValueError("4.4 baseline drift")
    retention = read(before.HERE/"retention.json")
    if (retention["route"]!=digest(Path(select.__file__)) or retention["first"]!=digest(r.old.OUT)
            or read(r.old.OUT)["fit"]!=digest(before.FIT) or digest(before.WEIGHTS)!=read(before.FIT)["weights"]
            or digest(before.SEAL)!=read(before.FIT)["seal"]
            or any(digest(r.p.ROOT/k)!=v for k,v in read(before.SEAL)["identity"]["files"].items())):
        raise ValueError("4.5 baseline drift")
    questions,_ = r.old.h.prior.repeat.original.packets()
    public = [(g,c) for g in r.old.h.refs.OLD.PUBLIC for c in questions[g]]
    texts = [c["prompt"] for _,c in public]
    raw = prior.prior_packet("public",texts,384)
    weights = read(prior.FIT)["weights"]
    if digest(before.ROOT/"public45.json")!=read(r.old.OUT)["packets"]["public45"]:
        raise ValueError("4.5 answers")
    calls = [(g,c) for g,c in public if c["suite"]=="bfcl"]
    def grade(answers):
        return r.old.replay.grades(calls,[dict(answer=a) for a in answers])
    original = [a for a,(_,c) in zip(raw,public,strict=True) if c["suite"]=="bfcl"]
    current = [runtime.guarded(c["prompt"],a,weights) for (_,c),a in zip(calls,original,strict=True)]
    if r.old.replay.compare(grade(original),grade(current))!=guard["bfcl"]:
        raise ValueError("Guard changes")
    return public,raw


def report():
    public,raw = controls()
    pin = read(r.PIN)
    result = read(r.OUT)
    retention = read(checks.OUT)
    pairs = r.examples()
    rows,order = r.encode(pairs)
    if (r.identity(pairs,order)!=pin["identity"] or digest(r.BLIND)!=pin["blind"]
            or digest(r.PIN)!=result["pin"] or retention["first"]!=digest(r.OUT)
            or retention["source"]!=digest(Path(checks.__file__))):
        raise ValueError("Study changed")
    for name,sha in result["packets"].items():
        if digest(r.ROOT/(name+".json"))!=sha:
            raise ValueError(name)
    total = targets = 0
    for width,ix in order:
        _,weights,n,_ = learning.batch(rows,width,[j for i in ix for j in (2*i,2*i+1)])
        total += n
        targets += int((weights[::2]>1).sum())
    blind = read(r.BLIND)
    for k in ("bare","45",*r.ARMS):
        answers = read(r.ROOT/("blind_"+k+".json"))["answers"]
        if r.old.summarize(blind,answers)!=result["blind"][k]:
            raise ValueError("Blind score drift")
        print(k,"blind",result["blind"][k]["correct"],"pairs",result["blind"][k]["paired"])
    route = [i for i,(_,q) in enumerate(public) if select.explicit(q["prompt"])]
    if len(route)!=24 or any(public[i][1]["suite"]!="gsm8k" for i in route):
        raise ValueError("Routing drift")
    def math_hits(answers):
        return r.old.replay.grades([public[i] for i in route],
                                   [dict(answer=answers[i]) for i in route])
    if any(math_hits(raw)):
        raise ValueError("Historical math control changed")
    for label,beta in r.ARMS.items():
        answers = read(r.ROOT/("public_"+label+".json"))["answers"]
        delta = result["public"][label+"_route"]["changes"]
        if len(answers)!=143 or delta["lost"] or delta["gains"]!=sum(math_hits(answers)):
            raise ValueError("Routed public outcomes changed")
        fit = read(r.HERE/(label+".json"))
        if (fit["seal"]!=digest(r.PIN) or fit["weights"]!=digest(r.ROOT/(label+".safetensors"))
                or (fit["steps"],fit["processed"],fit["targets"],fit["coefficient"])!=(len(order),total,targets,beta)):
            raise ValueError("Unmatched budget")
        arm = retention["arms"][label]
        for key in ("reading","code","previous"):
            if digest(r.ROOT/(key+label+".json"))!=arm[key+"_sha"]:
                raise ValueError(key)
        for mode in ("direct","routed"):
            pub = result["public"][label if mode=="direct" else label+"_route"]["changes"]
            losses = validate(pub,143)
            for key,n in dict(article=128,tasks=282,guard=864,reading=80,code=48).items():
                losses += validate(arm[key][mode],n)
            print(label,mode,"public",pub["after"],"losses",losses)


if __name__=="__main__":
    report()
