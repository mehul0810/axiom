"""Isolated prompt-only follow-up. Reuse first responses wherever the policy is unchanged."""
import json
from pathlib import Path
import sys

if __name__=="__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root),str(root/"src")]

from evals.nano28_worker import CAP,Planner,completion,model_session,nano,parent,prior,BASE,OLD,KEY,RAW
from model.nano28 import bounded


def run(requests,mode):
    if mode not in ("midpoint","history","transfer") or any(set(r)!={"id","prompt"} for r in requests):
        raise ValueError("Invalid follow-up input")
    planner,tok = Planner("eco"),nano.Tokenizer()
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        planner.before_load()
        if mode!="history":
            net = bounded.load(mx,raw=True)
        if mode!="midpoint":
            base = parent()
        if mode=="transfer":
            old = prior.load(raw=True)
            reader = bounded.Decoder(base,json.loads(bounded.runtime.PARAMS.read_text()))
        keys = (BASE,OLD,KEY,RAW) if mode=="transfer" else (RAW,)
        arms = {k:dict(model=k,cases=[]) for k in keys}
        archive = []
        for i,item in enumerate(requests):
            if i%32==0:
                planner.before_load()
            cap = 160 if mode=="history" and str(item["id"]).startswith("rephrased-") else CAP
            ids = nano.prompt_ids(tok,item["prompt"],cap)
            if planner(cap).check().max_tokens<cap:
                raise ValueError("Insufficient output budget")

            def row(output):
                return dict(id=item["id"],prompt_tokens=len(ids),**completion(*output))

            if mode=="history":
                archive.append(row(base.generate(mx,tok,ids,cap)))
                continue
            if mode=="transfer":
                first = base.generate(mx,tok,ids,cap)
                choice = reader.propose(tok.decode(ids[2:-1]))
                arms[BASE]["cases"].append(row(first))
                arms[KEY]["cases"].append(row(reader.apply(tok,first,choice,cap)))
                arms[OLD]["cases"].append(row((*nano.generate_counted(mx,old,tok,ids,cap),"language")))
            arms[RAW]["cases"].append(row((*nano.generate_counted(mx,net,tok,ids,cap),"language")))
            if (i+1)%100==0:
                print(mode,i+1,"of",len(requests),file=sys.stderr,flush=True)
        return archive if mode=="history" else arms


if __name__=="__main__":
    json.dump(run(json.load(sys.stdin),sys.argv[1]),sys.stdout)
