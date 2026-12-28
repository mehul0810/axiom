"""Regrade prior skills and distinguish direct, broad and explicit routing."""
from evals import nano45 as run
from evals.nano40_retention import scores
from model.nano45.data import p
from model.nano45.select import explicit
from model.nano45.fit import Pilot
from pathlib import Path

OUT = run.HERE/"retention.json"
worker,h = run.worker,run.h


def arms(texts,base,direct):
    def select(fn):
        return [b if fn(t) else a for t,a,b in zip(texts,base,direct,strict=True)]
    return [base,direct,select(run.numeric),select(explicit)]


def changes(flags):
    return {key:run.replay.compare(flags[0],arm) for key,arm in
            zip(("direct","routed","explicit"),flags[1:],strict=True)}


def collect(label,net,texts,cap):
    import mlx.core as mx
    path = run.ROOT/(label+".json")
    stamp = dict(label=label,cap=cap,packet=run.train.public.digest(texts),first=run.digest(run.OUT))
    if not path.exists():
        if OUT.exists():
            raise ValueError("Missing retention responses")
        replies = []
        for q in texts:
            ids = worker.nano.prompt_ids(net.tok,q,cap)
            replies.append(worker.nano.generate_counted(mx,net,net.tok,ids,cap)[0])
        run.train.save(path,dict(pin=stamp,answers=replies))
    packet = run.read(path)
    if packet["pin"]!=stamp or len(packet["answers"])!=len(texts):
        raise ValueError("Different retention packet")
    return packet["answers"]


def run_checks():
    from model.nano44 import runtime
    guard = run.read(run.prior.HERE/"guarded.json")
    if (guard["runtime"]!=run.digest(Path(runtime.__file__)) or
            guard["first"]!=run.digest(run.prior.OUT) or
            run.read(run.prior.OUT)["fit"]!=run.digest(run.prior.FIT) or
            any(run.digest(p.ROOT/k)!=sha for k,sha in run.read(run.prior.PIN)["identity"]["files"].items())):
        raise ValueError("4.4 control changed")
    initial = run.read(run.OUT)
    for key,sha in initial["packets"].items():
        if run.digest(run.ROOT/(key+".json"))!=sha:
            raise ValueError("Changed first responses")
    if run.digest(run.BLIND)!=run.read(run.SEAL)["blind"]:
        raise ValueError("Changed panel")
    result = dict(source=run.digest(Path(__file__)),route=run.digest(Path(explicit.__code__.co_filename)),
                  first=run.digest(run.OUT),dev={})
    data = p.load()
    reading = run.replay.prior.nano38_controls.questions()[0][:80]
    code = run.replay.nano32_code_cases.held()
    run.replay.nano32_tasks.check_pairs(code)
    with worker.model_session("benchmark",planner=worker.Planner("eco")):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(8*1024**3)
        mx.set_cache_limit(512*1024**2)
        net = run.load()
        tok = net.tok
        if any(row["adapted"] for row in run.prior.old.routing().values()):
            raise ValueError("Prior call path active")
        parent = Pilot().load()
        parent.base.tok = tok
        panel = run.read(run.BLIND)
        bare = collect("bare",parent.base,[q["prompt"] for q in panel],32)
        result["bare"] = run.summarize(panel,bare)
        result["bare_sha"] = run.digest(run.ROOT/"bare.json")
        result["learning"] = run.replay.compare(result["bare"]["hits"],initial["blind"]["direct"]["hits"])
        old,new = scores(parent,data),scores(net,data)
        for key in old:
            prompts = [tok.decode(row[2:list(row).index(p.ASSISTANT)]) for row in data[key]]
            result["dev"][key] = changes(arms(prompts,old[key],new[key]))
        for label,cases,cap in (("reading",reading,32),("code",code,h.CAP)):
            texts = [q["prompt"] for q in cases]
            before = run.prior.prior_packet(label,texts,cap)
            after = collect(label+"45",net,texts,cap)
            result[label+"_sha"] = run.digest(run.ROOT/(label+"45.json"))
            variants = arms(texts,before,after)
            if label=="reading":
                result[label] = changes([[a.strip()==q["expected"] for a,q in zip(arm,cases,strict=True)]
                                         for arm in variants])
            else:
                programs = variants
    flags = [[] for _ in programs]
    for i in (0,24):
        tasks = code[i:i+24]
        packets = {k:[dict(answer=a,id=str(i+j)) for j,a in enumerate(arm[i:i+24])]
                   for k,arm in enumerate(programs)}
        verdicts = h.old.grade_code(tasks,packets)["decisions"]
        for k,row in enumerate(flags):
            row.extend(verdicts[k][c["id"]]=="passed" for c in tasks)
    result["code"] = changes(flags)
    if sum(flags[0])!=35 or result["reading"]["direct"]["before"]!=16:
        raise ValueError("Different baseline")
    groups,_ = h.prior.repeat.original.packets()
    cases = [(g,c) for g in h.refs.OLD.PUBLIC for c in groups[g]]
    texts = [c["prompt"] for _,c in cases]
    weights = run.read(run.prior.FIT)["weights"]
    def evaluate(label,texts,before):
        parent = [run.guarded(q,a,weights) for q,a in zip(texts,before,strict=True)]
        direct = run.read(run.ROOT/(label+"45.json"))["answers"]
        return arms(texts,parent,direct)
    variants = evaluate("public",texts,run.prior.prior_packet("public",texts,384))
    result["public"] = changes([run.replay.grades(cases,[dict(answer=a) for a in arm]) for arm in variants])
    blind = run.read(run.BLIND)
    variants = evaluate("blind",[r["prompt"] for r in blind],run.read(run.ROOT/"blind42.json")["answers"])
    result["blind"] = changes([run.summarize(blind,arm)["hits"] for arm in variants])
    for key in ("direct","routed"):
        if result["public"][key]!=initial["changes"][key]:
            raise ValueError("Grade drift")
    if not OUT.exists():
        run.train.save(OUT,result)
    if run.read(OUT)!=result:
        raise ValueError("Changed results")
    for key in ("reading","code","public","blind"):
        print(key,{k:(r["after"],len(r["lost"])) for k,r in result[key].items()})


if __name__=="__main__":
    run_checks()
