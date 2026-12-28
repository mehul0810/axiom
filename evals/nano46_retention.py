"""Individual retention and prior-panel replay. Keep all frozen candidates."""
from pathlib import Path
from model.nano46.diagnose import measure
from model.nano45.fit import WEIGHTS as PREVIOUS_WEIGHTS
from evals import nano46 as run
from evals.nano40_retention import scores
from model.nano45.fit import ROOT as PRIOR,SEAL as PREVIOUS_SEAL

OUT = run.HERE/"retention.json"
worker = run.worker
compare = run.old.replay.compare


def collect(net,name,prompts,cap):
    import mlx.core as mx
    path = run.ROOT/(name+".json")
    stamp = dict(label=name,packet=run.train.public.digest(prompts),cap=cap,first=run.digest(run.OUT))
    if not path.exists():
        if OUT.exists():
            raise ValueError("Missing retention packet")
        answers = []
        for text in prompts:
            ids = worker.nano.prompt_ids(net.tok,text,cap)
            answers.append(worker.nano.generate_counted(mx,net,net.tok,ids,cap)[0])
        run.train.save(path,dict(stamp=stamp,answers=answers))
    packet = run.read(path)
    if packet["stamp"]!=stamp or len(packet["answers"])!=len(prompts):
        raise ValueError("Stale retention responses")
    return packet["answers"]


def transitions(texts,base,direct):
    routed = [n if run.explicit(q) else b for q,b,n in zip(texts,base,direct,strict=True)]
    return dict(direct=compare(base,direct),routed=compare(base,routed))


def audit():
    first = run.read(run.OUT)
    for label,sha in first["packets"].items():
        if run.digest(run.ROOT/(label+".json"))!=sha:
            raise ValueError(label)
    if (run.digest(PRIOR/"blind.json")!=run.read(PREVIOUS_SEAL)["blind"]
            or any(v["adapted"] for v in run.old.prior.old.routing().values())):
        raise ValueError("Baseline drift")
    data = run.p.load()
    previous = run.read(PRIOR/"blind.json")
    reading = run.old.replay.prior.nano38_controls.questions()[0][:80]
    code = run.old.replay.nano32_code_cases.held()
    run.old.replay.nano32_tasks.check_pairs(code)
    result = dict(source=run.digest(Path(__file__)),first=run.digest(run.OUT),arms={})
    with worker.model_session("benchmark",planner=worker.Planner("eco")):
        from model.nano42.network import mx,attach
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(8*1024**3)
        mx.set_cache_limit(512*1024**2)
        base = scores(run.Pilot().load(),data)
        packed = list(run.p.encoding.encode_pairs(run.p.Tokenizer(),[(q["prompt"]," "+q["expected"]) for q in previous]))
        result["diagnostic"] = {}
        for label in ("45",*run.ARMS):
            model = attach(run.Pilot().load())
            model.restore(PREVIOUS_WEIGHTS if label=="45" else run.ROOT/(label+".safetensors"))
            result["diagnostic"][label] = measure(model,packed)
            del model
        for label in run.ARMS:
            net = run.load(label)
            arm = result["arms"][label] = {}
            new = scores(net,data)
            for key in base:
                prompts = [net.tok.decode(r[2:list(r).index(run.p.ASSISTANT)]) for r in data[key]]
                arm[key] = transitions(prompts,base[key],new[key])
            for key,cases,cap in (("previous",previous,32),("reading",reading,32),("code",code,run.old.h.CAP)):
                texts = [r["prompt"] for r in cases]
                responses = collect(net,key+label,texts,cap)
                arm[key+"_sha"] = run.digest(run.ROOT/(key+label+".json"))
                if key=="previous":
                    arm[key] = run.old.summarize(previous,responses)
                    continue
                parent = run.old.prior.prior_packet(key,texts,cap)
                if key=="reading":
                    def hits(a):
                        return [v.strip()==r["expected"] for v,r in zip(a,cases,strict=True)]
                    arm[key] = transitions(texts,hits(parent),hits(responses))
                else:
                    flags = [[],[]]
                    for start in (0,24):
                        group = code[start:start+24]
                        packets = {i:[dict(answer=v) for v in a[start:start+24]]
                                   for i,a in enumerate((parent,responses))}
                        checks = run.old.h.old.grade_code(group,packets)["decisions"]
                        for i,row in enumerate(flags):
                            row.extend(checks[i][r["id"]]=="passed" for r in group)
                    arm[key] = transitions(texts,*flags)
            print(label,{k:(arm[k]["direct"]["after"],len(arm[k]["routed"]["lost"])) for k in
                         ("article","tasks","guard","code","reading")})
    if not OUT.exists():
        run.train.save(OUT,result)
    if run.read(OUT)!=result:
        raise ValueError("Changed results")


if __name__=="__main__":
    audit()
