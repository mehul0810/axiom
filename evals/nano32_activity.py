"""Post-fit coverage only. No threshold fitting, answer replacement or decoding with labels."""
import json
import math
from pathlib import Path

from axiom_resources import Planner, model_session
from evals import nano32_reading as reading, nano32_tasks as tasks, nano32_replay as history, public
from evals.nano12_controls import save
from model.nano import __main__ as nano
from model.nano32 import train, runtime, prepare

REPORT = Path(__file__).with_suffix(".json")


def prompts():
    fresh,old,_,_ = reading.inputs()
    result = {name:[row["prompt"] for row in items] for name,items in old.items()}
    for row in fresh:
        result.setdefault(row["style"],[]).append(row["prompt"])
    for row in tasks.packet():
        result.setdefault(row["style"],[]).append(row["prompt"])
    for key,items in tasks.wording.variants().items():
        result[key] = [row["prompt"] for row in items]
    for name,items in (("31",tasks.prior.packet()),("30",tasks.old.packet())):
        for row in items:
            result.setdefault(row["suite"]+name,[]).append(row["prompt"])
    return result


def profile(mx,net,planner,entries):
    from model.nano32.network import LIMIT
    import numpy as np
    active,strong,long = set(),set(),set()
    for i in range(0,len(entries),16):
        planner.before_load()
        batch = entries[i:i+16]
        width = min(LIMIT,max(len(ids) for _,ids in batch))
        x = np.full((len(batch),width),nano.BOS,np.int32)
        for j,(_,ids) in enumerate(batch):
            if ids[-1]!=nano.ASSISTANT:
                raise ValueError("Missing assistant boundary")
            x[j,:len(ids)] = ids[:width]
        _,_,scores = net.update.features(mx.array(x),net.base.base.embed.weight)
        for (index,ids),score in zip(batch,scores.tolist(),strict=True):
            if not math.isfinite(score):
                raise ValueError("Invalid support")
            if len(ids)>LIMIT:
                long.add(index)
                continue
            if score>6:
                active.add(index)
                if score>=10:
                    strong.add(index)
    return dict(total=len(entries),active=len(active),strong=len(strong),long=len(long)),active


def run():
    packet = prompts()
    paths = [Path(__file__),runtime.PIN,reading.FIRST,tasks.PIN,history.REPORT]
    stamp = prepare.files(paths)
    report = json.loads(history.REPORT.read_text())["retention"]
    planner = Planner("eco")
    results,sequences = {},{}
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7*1024**3)
        mx.set_cache_limit(512*1024**2)
        net,tok = runtime.load(),nano.Tokenizer()
        checked = train.check(mx,net,prepare.training())
        for name,rows in packet.items():
            prompts_only = [(i,nano.prompt_ids(tok,q,32)) for i,q in enumerate(rows)]
            results[name],_ = profile(mx,net,planner,prompts_only)
        for name,rows in history.refs.OLD.raw_rows().items():
            prompts_only = [(i,seq[:n]) for i,_,n,seq in rows]
            info,active = profile(mx,net,planner,prompts_only)
            losses = set(report["groups"][name]["lost_ids"])
            sequences[name] = dict(**info,losses=len(losses),active_losses=len(active & losses))
    record = dict(files=stamp,prompts=public.digest(packet),checked=checked,results=results,sequences=sequences)
    if prepare.files(paths)!=stamp or prompts()!=packet:
        raise ValueError("Changed diagnostics")
    if not REPORT.exists():
        save(REPORT,record)
    if json.loads(REPORT.read_text())!=record:
        raise ValueError("Changed coverage")
    print(results,sequences)


if __name__=="__main__":
    run()
