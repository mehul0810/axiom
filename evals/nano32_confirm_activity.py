"""Compare the learned score and the final training-support rule without changing answers."""
import json
import math
from pathlib import Path

import numpy as np
from axiom_resources import Planner, model_session
from evals import nano32_activity as initial, nano32_confirm_read as reader
from evals import nano32_confirm_tasks as tasks, nano32_confirm_replay as history, public
from evals.nano12_controls import save
from model.nano import __main__ as nano
from model.nano32 import conservative,prepare

REPORT = Path(__file__).with_suffix(".json")


def prompts():
    groups = initial.prompts()
    for key in ("question_first","passage_first",*initial.tasks.STYLES):
        del groups[key]
    for row in reader.inputs()[0]+tasks.packet():
        groups.setdefault(row["style"],[]).append(row["prompt"])
    return groups


def coverage(mx,net,planner,entries):
    from model.nano32.network import LIMIT,Update
    proposed,active = set(),set()
    for i in range(0,len(entries),16):
        planner.before_load()
        batch = entries[i:i+16]
        x = np.full((len(batch),min(LIMIT,max(len(ids) for _,ids in batch))),nano.BOS,np.int32)
        for j,(_,ids) in enumerate(batch):
            if ids[-1]!=nano.ASSISTANT:
                raise ValueError("Missing prompt boundary")
            x[j,:len(ids)] = ids[:LIMIT]
        tokens = mx.array(x)
        _,boundary,scores = Update.features(net.update,tokens,net.base.base.embed.weight)
        accepted = conservative.qualified(mx,tokens,boundary,net.update._support)
        for (index,ids),value,ok in zip(batch,scores.tolist(),accepted.tolist(),strict=True):
            if not math.isfinite(value):
                raise ValueError("Nonfinite support score")
            if len(ids)<=LIMIT and value>6.:
                proposed.add(index)
                if ok:
                    active.add(index)
    return dict(total=len(entries),proposed=len(proposed),active=len(active)),active


def run():
    paths = [Path(__file__),Path(initial.__file__),conservative.PIN,reader.FIRST,tasks.PIN,history.REPORT]
    stamp = prepare.files(paths)
    packet = prompts()
    retention = json.loads(history.REPORT.read_text())["retention"]
    planner = Planner("eco")
    results,sequences = {},{}
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7*1024**3)
        mx.set_cache_limit(512*1024**2)
        net,tok = conservative.load(),nano.Tokenizer()
        for name,items in packet.items():
            entries = [(i,nano.prompt_ids(tok,q,32)) for i,q in enumerate(items)]
            results[name],_ = coverage(mx,net,planner,entries)
        for name,rows in history.refs.OLD.raw_rows().items():
            entries = [(i,seq[:n]) for i,_,n,seq in rows]
            info,active = coverage(mx,net,planner,entries)
            losses = set(retention["groups"][name]["lost_ids"])
            sequences[name] = dict(**info,losses=len(losses),active_losses=len(active & losses))
    record = dict(files=stamp,prompts=public.digest(packet),results=results,sequences=sequences)
    if prepare.files(paths)!=stamp or prompts()!=packet:
        raise ValueError("Changed diagnostics")
    if not REPORT.exists():
        save(REPORT,record)
    if json.loads(REPORT.read_text())!=record:
        raise ValueError("Changed coverage")
    print(results,sequences)


if __name__=="__main__":
    run()
