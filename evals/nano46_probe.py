"""Post-fit sensitivity test of both newly correct items. Never for selection."""
from pathlib import Path
from evals.nano46_report import controls
from evals.nano46_retention import run,worker

OUT = run.HERE/"probe.json"


def probes():
    cases,_ = controls()
    wage,feed = [cases[i][1]["prompt"] for i in (46,140)]
    if wage.count("$1.00")!=1 or feed.count("15 cups")!=1:
        raise ValueError("Changed packet")
    # Keep the salient 20 fixed while varying the required answer.
    for cents in (25,50,75,125,150):
        change = f"${cents//100}.{cents%100:02d}"
        yield wage.replace("$1.00",change),str(20*cents//100)
    for morning in (10,12,18,19,21):
        yield feed.replace("15 cups",f"{morning} cups"),str(3*20-25-morning)


if __name__=="__main__":
    prompts,targets = zip(*probes())
    report = dict(source=run.digest(Path(__file__)),parent=run.digest(run.OUT))
    with worker.model_session("benchmark",planner=worker.Planner("eco")):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(8*1024**3)
        mx.set_cache_limit(512*1024**2)
        for k in run.ARMS:
            path = run.ROOT/("probe_"+k+".json")
            stamp = dict(arm=k,fit=run.digest(run.HERE/(k+".json")),source=report["source"],
                         packet=run.train.public.digest(prompts))
            if not path.exists():
                if OUT.exists():
                    raise ValueError("Missing probe answers")
                net = run.load(k)
                replies = []
                for q in prompts:
                    ids = worker.nano.prompt_ids(net.tok,q,384)
                    replies.append(worker.nano.generate_counted(mx,net,net.tok,ids,384)[0])
                run.train.save(path,dict(stamp=stamp,answers=replies))
            saved = run.read(path)
            if saved["stamp"]!=stamp:
                raise ValueError("Changed questions")
            replies = saved["answers"]
            hits = [a.strip()==b for a,b in zip(replies,targets,strict=True)]
            report[k] = dict(wage=sum(hits[:5]),feed=sum(hits[5:]),
                             repeated=sum(a.strip()=="20" for a in replies),
                             digest=run.digest(run.ROOT/("probe_"+k+".json")))
    if not OUT.exists():
        run.train.save(OUT,report)
    if run.read(OUT)!=report:
        raise ValueError("Probe changed")
    print(report)
