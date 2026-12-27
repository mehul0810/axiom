"""Post-fit diagnostic of the actual residual activation. No labels, decoding or reselection."""
import json
import math
from pathlib import Path

from axiom_resources import Planner, model_session
from evals import nano31_reading as reading, nano31_tasks as tasks, nano31_replay as history, public
from evals.nano12_controls import save
from model.nano import __main__ as nano
from model.nano31 import train, runtime, prepare

REPORT = Path(__file__).with_suffix(".json")


def prompts():
    groups, _, _ = reading.inputs()
    grouped = {name:[r["prompt"] for r in rows] for name,rows in groups.items()}
    for prefix, rows in (("fresh",tasks.packet()),("old",tasks.prior.packet())):
        for row in rows:
            grouped.setdefault(prefix+"_"+row["suite"],[]).append(row["prompt"])
    grouped["historical_passages"] = [r["prompt"] for r in history.prior.transfer.cases()]
    return grouped


def sequence_support(mx, model, planner):
    """Count where the update was active among earlier successes and losses."""
    import numpy as np
    report = json.loads(history.REPORT.read_text())
    groups = history.refs.OLD.raw_rows()
    result = {}
    for name,rows in groups.items():
        lost = set(report["retention"]["groups"][name]["lost_ids"])
        active = set()
        for start in range(0,len(rows),16):
            planner.before_load()
            batch = rows[start:start+16]
            width = max(n for _,_,n,_ in batch)
            x = np.full((len(batch),width),nano.BOS,dtype=np.int32)
            for i,(_,_,n,seq) in enumerate(batch):
                x[i,:n] = seq[:n]
            ids = mx.array(x)
            z,_ = model.base.hidden(ids)
            _,scores,_ = model.update.features(z,ids,model.base.embed.weight)
            values = scores[:,-1,0].tolist()
            for (index,_,_,_),value in zip(batch,values,strict=True):
                if value>4.:
                    active.add(index)
        result[name] = dict(total=len(rows),active=len(active),losses=len(lost),
                            active_losses=len(active & lost))
    return result


def run():
    packet = prompts()
    paths = [Path(__file__),runtime.PIN,reading.FIRST,tasks.PIN,history.REPORT]
    stamp = prepare.files(paths)
    results = {}
    planner = Planner("eco")
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7*1024**3)
        mx.set_cache_limit(512*1024**2)
        model = runtime.load()
        tok = nano.Tokenizer()
        smoke = train.check(mx,model)
        for name,rows in packet.items():
            active, strong, changed = 0,0,0
            for i,prompt in enumerate(rows):
                if i%16==0:
                    planner.before_load()
                tokens = mx.array([nano.prompt_ids(tok,prompt,32)])
                out,cache = model(tokens, only_last=True)
                base,_ = model.base(tokens, only_last=True)
                value = cache[1][2].item()
                if not math.isfinite(value):
                    raise ValueError("Invalid residual score")
                active += int(value>4.)
                strong += int(value>=8.)
                changed += int(out.argmax(-1).item()!=base.argmax(-1).item())
                if value<=4. and mx.max(mx.abs(out-base)).item()>1e-6:
                    raise ValueError("A suppressed update changed the first distribution")
            results[name] = dict(total=len(rows),active=active,high=strong,changed_first_token=changed)
            print(name,results[name],flush=True)
        support = sequence_support(mx,model,planner)
    record = dict(files=stamp,prompts=public.digest(packet),smoke=smoke,results=results,sequences=support)
    if prepare.files(paths)!=stamp or prompts()!=packet:
        raise ValueError("Inputs changed during diagnostic")
    if not REPORT.exists():
        save(REPORT,record)
    if json.loads(REPORT.read_text())!=record:
        raise ValueError("Activation check differs from the saved run")


if __name__=="__main__":
    run()
