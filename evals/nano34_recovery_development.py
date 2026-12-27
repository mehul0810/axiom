"""Replay the observed development controls using the same sealed 3.3 answers."""
import argparse
import json
from pathlib import Path

from axiom_resources import Planner,model_session
from evals import nano34_development as prior,public,public_worker
from evals.nano12_controls import save
from model.nano import __main__ as nano
from model.nano11.sources import digest
from model.nano34 import prepare,recovery

BASE,KEY = "nano-3.3","nano-3.4r"
REPORT = Path(__file__).with_suffix(".json")
FIRST = REPORT.with_name("nano34_recovery_development_first.json")
PRIVATE = prepare.RUN/"recovery_development.json"


def generate(prompts):
    planner = Planner("eco")
    answers = []
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7*1024**3)
        mx.set_cache_limit(512*1024**2)
        net,tok = recovery.load(),nano.Tokenizer()
        for i,q in enumerate(prompts,1):
            if planner(32).check().max_tokens<32:
                raise ValueError("Incomplete generation budget")
            text,stop,n = nano.generate_counted(mx,net,tok,nano.prompt_ids(tok,q,32),32)
            answers.append([text,stop,n])
            if i%200==0:
                print(KEY,i,"of",len(prompts),flush=True)
    return answers


def run(collect=False):
    if collect and REPORT.exists():
        raise FileExistsError(REPORT)
    rows = prior.packet()
    prompts = [r[k] for r in rows for k in ("prompt","control","missing") if k in r]
    model = recovery.verify()
    paths = [Path(__file__),prepare.PIN,recovery.PIN,recovery.PLAN,
             Path(prior.__file__),prior.FIRST,prior.REPORT]
    stamp = dict(files=prepare.files(paths),inputs=public.digest(rows),model=model["weights"],
                 parent=model["parent"],limit=32,decoding="greedy")
    original = prior.run()
    base = json.loads(public_worker.verified(prior.PRIVATE,json.loads(prior.FIRST.read_text())["answers"]))
    if any(base["identity"][k]!=stamp[k] for k in ("inputs","parent","limit","decoding")):
        raise ValueError("Changed development protocol")
    if collect and not PRIVATE.exists():
        save(PRIVATE,dict(identity=stamp,answers=generate(prompts)))
    if collect and not FIRST.exists():
        save(FIRST,dict(identity=stamp,answers=digest(PRIVATE)))
    first = json.loads(FIRST.read_text())
    content = json.loads(public_worker.verified(PRIVATE,first["answers"]))
    if first["identity"]!=stamp or content["identity"]!=stamp or prepare.files(paths)!=stamp["files"]:
        raise ValueError("Changed recovery responses")
    scores = prior.compare(rows,{BASE:base["answers"][BASE],prior.KEY:content["answers"]})
    if scores[BASE]!=original["scores"][BASE]:
        raise ValueError("Inconsistent baseline")
    report = dict(first=digest(FIRST),scores={BASE:scores[BASE],KEY:scores[prior.KEY]})
    if collect:
        save(REPORT,report)
    if json.loads(REPORT.read_text())!=report:
        raise ValueError("Scores changed")
    print(report["scores"])
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect",action="store_true")
    run(**vars(parser.parse_args()))
