"""Audit individual complete answers with and without the encoder."""
from pathlib import Path
from evals.nano40 import Arm, prior, prepare, train, read, digest, compare, worker
from model.nano39.train import integrated


def scores(net,data):
    # The existing helper handles two groups. Reuse it for task rows too.
    out = integrated(net,data)
    out["tasks"] = integrated(net,dict(article=data["tasks"],guard=data["guard"][:1]))["article"]
    return {k:[i in ids for i in range(len(data[k]))] for k,ids in out.items()}


def audit(size):
    import mlx.core as mx
    path = Path(__file__).with_name("nano40_retention_"+size+".json")
    if path.exists():
        raise FileExistsError(path)
    data = prepare.load()
    arm = Arm(size)
    fit = read(arm.fit)
    results = []
    with worker.model_session("benchmark",planner=worker.Planner("eco")):
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7*1024**3)
        mx.set_cache_limit(512*1024**2)
        for source in (prior,arm):
            net = source.load()
            results.append(dict(base=scores(net.base,data),integrated=scores(net,data)))
            del net
    old,new = results
    changes = {mode:{k:compare(old[mode][k],new[mode][k]) for k in old[mode]} for mode in old}
    if (any(row["before"]!=fit["before"][k] or row["after"]!=fit["after"][k]
            for k,row in changes["base"].items()) or changes["base"]["guard"]["lost"]!=fit["lost"]):
        raise ValueError("Base retention differs")
    for k,row in read(prior.REPORT)["integrated"].items():
        if changes["integrated"][k]["before"]!=row["after"]:
            raise ValueError("Different integrated baseline")
    train.save(path,dict(identity=arm.verify(),fit=digest(arm.fit),changes=changes))
    print(size,{m:{k:len(r["lost"]) for k,r in v.items()} for m,v in changes.items()})


if __name__=="__main__":
    import sys
    audit(sys.argv[1])
