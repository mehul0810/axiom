"""Matched format correction only. All items have previously been seen by the models."""
import json
from pathlib import Path
import sys

from evals import nano25_check as first
from evals.nano12_controls import prompts,protocol,save
from evals.nano25_check import BASE,KEY,DIRECT,QWEN
from model.nano11.sources import digest

DIRECTION = "Copy only the exact answer from the passage. No explanation or formatting."
PINS = Path(__file__).with_name("nano25_format_first.json")
REPORT = Path(__file__).with_suffix(".json")


def corrected():
    return [dict(c,prompt=c["prompt"]+"\n\n"+DIRECTION) for c in first.packet.cases()]


def read(collect=False):
    cases = corrected()
    first.validate(cases)
    if collect:
        if PINS.exists():
            raise FileExistsError(PINS)
        first.screen(cases)
    original = first.packet.cases()
    old = json.loads(first.PINS.read_text())
    if old["identity"]!=first.identity(original):
        raise ValueError("Original comparison changed")
    stamp = dict(original=digest(first.PINS),previous=digest(first.REPORT),source=digest(Path(__file__)),
                 procedure=protocol(cases),tasks=first.public.digest(cases),direction=DIRECTION)
    pins = dict(identity=stamp,runs={})
    arms = {}
    for name in ("models",QWEN):
        path = first.controls.CACHE/("format-"+name+".json")
        if collect and not path.exists():
            run = (first.runner.invoke(first.worker,cases) if name=="models" else
                   first.public.infer(QWEN,prompts(cases)))
            save(path,dict(identity=stamp,packet=stamp["procedure"],run=run))
        pins["runs"][name] = digest(path)
        record = json.loads(first.public_worker.verified(path,pins["runs"][name]))
        if record["identity"]!=stamp or record["packet"]!=stamp["procedure"]:
            raise ValueError("Changed format control")
        runs = record["run"] if name=="models" else {QWEN:first.runner.validate(QWEN,record,cases)}
        for k in (BASE,KEY,DIRECT) if name=="models" else (QWEN,):
            arms[k] = first.controls.old.validate(cases,runs[k],k)["cases"]
    tok,params = first.runtime.nano.Tokenizer(),first.extract.load()
    for c,b,a,r in zip(cases,arms[BASE],arms[KEY],arms[DIRECT],strict=True):
        value = first.extract.answer(params,c["prompt"])
        if (r["answer"]!=(value or "") or r["route"]!=("extract" if value else "abstain")
                or r["finish_reason"]!="stop" or r["generation_tokens"]!=len(tok.encode(value or ""))+1
                or not r["prompt_tokens"]==a["prompt_tokens"]==b["prompt_tokens"]
                ==len(first.runtime.nano.prompt_ids(tok,c["prompt"],384))):
            raise ValueError("Inconsistent reader or contexts")
    if first.identity(first.packet.cases())!=old["identity"] or stamp["source"]!=digest(Path(__file__)):
        raise ValueError("Models, packet or procedure changed")
    if collect:
        save(PINS,pins)
    if pins!=json.loads(PINS.read_text()):
        raise ValueError("Changed corrected-format replies")
    return cases,arms


def assess():
    cases,results = read()
    initial,previous = first.read()
    if first.assess()!=json.loads(first.REPORT.read_text()):
        raise ValueError("Changed first report")
    pairs,correct,relative = {},{},{}
    for k,rows in results.items():
        arm = first.grades.fresh_score("format",cases,k,rows,{})
        first.grades.gate.recount(cases,arm,regrade=False)
        correct[k] = arm["cases"]
        pairs[k] = first.grades.nano19.paired_cases(arm["cases"])
    for k in (BASE,KEY):
        lost = [a["id"] for a,b in zip(correct[k],correct[DIRECT],strict=True) if a["passed"] and not b["passed"]]
        relative[k] = dict(lost_ids=lost,**first.grades.delta(correct[k],correct[DIRECT]),
                           pairs=first.grades.gate.paired(pairs[k],pairs[DIRECT]))
    # Containment is diagnostic only and can include an incorrect explanation.
    contained = {k:sum(c["expected"] in r["answer"] for c,r in zip(initial,rows,strict=True))
                 for k,rows in previous.items()}
    return dict(first=digest(PINS),original_literal_substrings=contained,
                counts={k:sum(r["passed"] for r in v) for k,v in correct.items()},
                complete={k:sum(r["passed"] for r in v) for k,v in pairs.items()},
                vs_integrated=relative,abstentions=sum(not r["answer"] for r in results[DIRECT]))


if __name__=="__main__":
    if sys.argv[1:]==["collect"]:
        read(True)
    elif sys.argv[1:] in (["grade"],["recount"]):
        result = assess()
        if sys.argv[1:]==["grade"]:
            save(REPORT,result)
        if result!=json.loads(REPORT.read_text()):
            raise ValueError("Changed diagnostic")
        print(json.dumps(result,indent=2))
    else:
        raise SystemExit("Choose collect, grade or recount")
