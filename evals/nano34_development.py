"""Paired free-answer controls on held-out families before the independent assessment."""
import argparse
import json
from pathlib import Path
import re

from axiom_resources import Planner,model_session
from evals import public,public_worker
from evals.nano12_controls import save
from evals.nano33_reading import scores
from model.nano import __main__ as nano
from model.nano11.sources import digest
from model.nano34 import prepare,runtime

BASE,KEY = "nano-3.3","nano-3.4"
REPORT = Path(__file__).with_suffix(".json")
FIRST = REPORT.with_name("nano34_development_first.json")
PRIVATE = prepare.RUN/"development.json"


def packet():
    result = []
    for group in prepare.load("dev"):
        if len(group)!=2:
            raise ValueError("Incomplete development pair")
        for kind,q,a,b in group:
            lines = q.splitlines()
            passage = [s for s in lines if all(re.search(r"\b"+w+r"\b",s) for w in (a,b))]
            if len(passage)!=1:
                raise ValueError("Missing unique evidence")
            passage = passage[0]
            control = q.replace(passage,"").strip()
            if any(re.search(r"\b"+w+r"\b",control,re.I) for w in (a,b)):
                raise ValueError("Exposed answer in control")
            item = {"prompt":q,"control":control,"expected":a,"kind":kind}
            if kind=="join":
                statements = passage.split(". ")
                remaining = [s for s in statements if not re.search(r"\b"+a+r"\b",s)]
                if len(statements)!=8 or len(remaining)!=7:
                    raise ValueError("Ambiguous missing-fact intervention")
                short = ". ".join(remaining).rstrip(".")+"."
                item["missing"] = q.replace(passage,short)+"\nIf you cannot tell, say unknown."
            result.append(item)
    if len(result)!=384 or sum("missing" in item for item in result)!=192:
        raise ValueError("Incomplete development controls")
    return result


def generate(prompts):
    planner = Planner("eco")
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7*1024**3)
        mx.set_cache_limit(512*1024**2)
        net,tok = runtime.load(),nano.Tokenizer()
        out = {}
        for name,model in ((BASE,net.base),(KEY,net)):
            answers = []
            for i,q in enumerate(prompts,1):
                if planner(32).check().max_tokens<32:
                    raise ValueError("Incomplete generation budget")
                text,stop,n = nano.generate_counted(mx,model,tok,nano.prompt_ids(tok,q,32),32)
                answers.append([text,stop,n])
                if i%200==0:
                    print(name,i,"of",len(prompts),flush=True)
            out[name] = answers
    return out


def compare(rows,answers):
    if set(answers)!={BASE,KEY}:
        raise ValueError("Unmatched models")
    result = {}
    for name,outputs in answers.items():
        if any(type(t) is not str or type(s) is not bool or type(n) is not int or
               not 1<=n<=32 or not s and n!=32 for t,s,n in outputs):
            raise ValueError("Invalid development generation")
        fields = ((i,k) for i,r in enumerate(rows) for k in ("prompt","control","missing") if k in r)
        values = {key:a[0].strip() for key,a in zip(fields,outputs,strict=True)}
        def hits(field):
            return [int(values[i,field]==r["expected"]) for i,r in enumerate(rows)]
        exact,without = hits("prompt"),hits("control")
        result[name] = dict(correct=sum(exact),without=sum(without),
            pairs=sum(a*b for a,b in zip(exact[::2],exact[1::2],strict=True)),
            missing=sum(values[i,"missing"]=="unknown" for i,r in enumerate(rows) if "missing" in r),
            advantage_ci95=scores.paired_interval([a-b for a,b in zip(exact,without,strict=True)]),
            **{k:sum(hit for hit,r in zip(exact,rows,strict=True) if r["kind"]==k) for k in ("direct","join")})
    return result


def run(collect=False):
    if collect and REPORT.exists():
        raise FileExistsError(REPORT)
    rows = packet()
    prompts = [r[k] for r in rows for k in ("prompt","control","missing") if k in r]
    model = runtime.verify()
    paths = [Path(__file__),prepare.PIN,runtime.PIN,prepare.PLAN]
    stamp = dict(files=prepare.files(paths),inputs=public.digest(rows),model=model["weights"],
                 parent=model["parent"],limit=32,decoding="greedy")
    if collect and not PRIVATE.exists():
        save(PRIVATE,dict(identity=stamp,answers=generate(prompts)))
    if collect and not FIRST.exists():
        save(FIRST,dict(identity=stamp,answers=digest(PRIVATE)))
    first = json.loads(FIRST.read_text())
    content = json.loads(public_worker.verified(PRIVATE,first["answers"]))
    if first["identity"]!=stamp or content["identity"]!=stamp or prepare.files(paths)!=stamp["files"]:
        raise ValueError("Changed responses")
    report = dict(first=digest(FIRST),scores=compare(rows,content["answers"]))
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
