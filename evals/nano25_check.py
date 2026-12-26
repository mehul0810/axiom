"""An independent reading-only comparison after the primary run was frozen."""
import argparse
import json
from pathlib import Path

from evals import nano18_controls as runner, nano24_grades as grades, nano25_controls as controls
from evals import nano25_check_worker as worker, nano25_confirmation as packet, public,public_worker
from evals.nano12_controls import prompts,protocol,save
from evals.nano25_check_worker import BASE,KEY,DIRECT
from model.nano11.sources import digest,normal
from model.nano21.prepare import Filter
from model.nano25 import extract,prepare,runtime

QWEN = controls.QWEN
PINS = Path(__file__).with_name("nano25_check_first.json")
REPORT = Path(__file__).with_suffix(".json")


def validate(cases):
    if (len(cases)!=40 or len({c["id"] for c in cases})!=40 or
            len({normal(c["prompt"]) for c in cases})!=40 or len({c["pair"] for c in cases})!=20
            or any(a["pair"]!=b["pair"] or a["expected"]==b["expected"]
                   for a,b in zip(cases[::2],cases[1::2],strict=True))
            or any(c["form"]!="literal" or c["suite"]!="instruction" or
                   not c["expected"] or c["expected"] not in c["prompt"] for c in cases)):
        raise ValueError("Invalid confirmation packet")


def screen(cases):
    previous = controls.prior.read()[0]
    current = prepare.read()[0]
    held = Filter(controls.reserve().exact | {normal(r[1]) for group in current.values() for r in group}
                  | {normal(r[2]) for group in previous.values() for r in group})
    if any(held.matches(c["prompt"]) for c in cases):
        raise ValueError("Confirmation overlaps previous prompts")


def identity(cases):
    runtime.verify()
    paths = [Path(m.__file__) for m in (worker,packet,runner,controls,extract,grades,grades.unseen22)]
    paths += [Path(__file__),runtime.PIN,runtime.HERE/"READER_CHECK.md",
              PINS.with_name("nano25_first.json"),controls.PINS]
    return dict(procedure=protocol(cases),tasks=public.digest(cases),
                files={str(p.relative_to(public_worker.ROOT)):digest(p) for p in paths})


def read(collect=False):
    cases = packet.cases()
    validate(cases)
    if collect:
        if PINS.exists():
            raise FileExistsError(PINS)
        screen(cases)
    stamp = identity(cases)
    pins = dict(identity=stamp,runs={})
    result = {}
    for k in ("models",QWEN):
        path = controls.CACHE/("reader-confirm-"+k+".json")
        if collect and not path.exists():
            run = runner.invoke(worker,cases) if k=="models" else public.infer(QWEN,prompts(cases))
            save(path,dict(identity=stamp,packet=stamp["procedure"],run=run))
        pins["runs"][k] = digest(path)
        record = json.loads(public_worker.verified(path,pins["runs"][k]))
        if record["identity"]!=stamp or record["packet"]!=stamp["procedure"]:
            raise ValueError("Different confirmation cases")
        runs = record["run"] if k=="models" else {QWEN:runner.validate(QWEN,record,cases)}
        for model in ((BASE,KEY,DIRECT) if k=="models" else (QWEN,)):
            result[model] = controls.old.validate(cases,runs[model],model)["cases"]
    tok = runtime.nano.Tokenizer()
    params = extract.load()
    for c,b,a,r in zip(cases,result[BASE],result[KEY],result[DIRECT],strict=True):
        value = extract.answer(params,c["prompt"])
        if (r["answer"]!=(value or "") or r["route"]!=("extract" if value else "abstain")
                or r["finish_reason"]!="stop" or r["generation_tokens"]!=len(tok.encode(value or ""))+1
                or not r["prompt_tokens"]==a["prompt_tokens"]==b["prompt_tokens"]
                ==len(runtime.nano.prompt_ids(tok,c["prompt"],384))):
            raise ValueError("Inconsistent extraction or prompt length")
    if identity(cases)!=stamp:
        raise ValueError("Changed data or policy")
    if collect:
        save(PINS,pins)
    if pins!=json.loads(PINS.read_text()):
        raise ValueError("Changed answers")
    return cases,result


def assess():
    cases,result = read()
    counts,complete,pairs,answers = {},{},{},{}
    for k,rows in result.items():
        arm = grades.fresh_score("reader-confirm",cases,k,rows,{})
        grades.gate.recount(cases,arm,regrade=False)
        counts[k] = arm["passed"]
        answers[k] = arm["cases"]
        pairs[k] = grades.nano19.paired_cases(arm["cases"])
        complete[k] = sum(r["passed"] for r in pairs[k])
    relative = {}
    for k in (BASE,KEY):
        lost = [b["id"] for b,a in zip(answers[k],answers[DIRECT],strict=True)
                if b["passed"] and not a["passed"]]
        relative[k] = dict(lost_ids=lost,**grades.delta(answers[k],answers[DIRECT]),
                           pairs=grades.gate.paired(pairs[k],pairs[DIRECT]))
    return dict(first=digest(PINS),counts=counts,complete=complete,vs_integrated=relative,
                abstentions=sum(not r["answer"] for r in result[DIRECT]),
                reader_pass=all(m[DIRECT]>max(m[BASE],m[KEY]) for m in (counts,complete)))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["collect","grade","recount"])
    arg = parser.parse_args().action
    if arg=="collect":
        read(True)
    else:
        result = assess()
        if arg=="grade":
            save(REPORT,result)
        if result!=json.loads(REPORT.read_text()):
            raise ValueError("Changed confirmation")
        print(json.dumps(result,indent=2))
