"""Post-freeze component coverage. Never update a score or train on these questions."""
from collections import Counter
import json
from pathlib import Path

from evals import nano16,public_worker
from model.nano16 import fields,program,runtime,story,train


def inventory(net):
    path = Path(__file__).with_name("nano16_inventory.json")
    rows = json.loads(public_worker.verified(path,"ab5f02f4e047f22cc4937fd7812f1f48c2fd8e5cd4259232f6c4adaaed63192a"))
    if len(rows)!=48 or any(a["expected"]==b["expected"] for a,b in zip(rows[::2],rows[1::2],strict=True)):
        raise ValueError("Incomplete inventory intervention")
    counts = {}
    for mode,weights in net.readers.items():
        result = counts[mode] = Counter()
        for row in rows:
            text = row["prompt"]
            # Secondary sensitivity check only. Never select between answers.
            for label,q in (("original",text),("without_prefix",text.removeprefix("Give just the number. "))):
                prediction = story.predict(weights,q,net.table)
                outcome = "defer" if prediction is None else "correct" if prediction==row["expected"] else "wrong"
                result[f"{label}_{outcome}"]+=1
    return counts


def breakdown(net,name,sha):
    prompts = nano16.PACKETS[name]()
    report = json.loads(public_worker.verified(nano16.output(name),sha))
    prior,fixed,adaptive = [m["cases"] for m in report["models"][-3:]]
    counts = Counter()
    for case,old,a,b in zip(prompts,prior,fixed,adaptive,strict=True):
        text = case["prompt"]
        counts["different_answers"]+=a["answer"]!=b["answer"]
        for mode,row in (("fixed",a),("adaptive",b)):
            action = net.propose(text,mode)
            if (action is not None)!=row["action"] or (action is not None and action!=row["answer"]):
                raise ValueError("Action does not reproduce")
            if action is None:
                continue
            if fields.predict(net.fields,text) is not None:
                kind = "fields"
            elif not any(x.isdecimal() for x in text):
                kind = "relations"
            elif program.predict_program(text,net.rules,net.table) is not None:
                kind = "program"
            else:
                kind = "story"
            counts[f"{mode}_{kind}_actions"]+=1
            counts[f"{mode}_{kind}_correct"]+=row["passed"]
            counts[f"{mode}_{kind}_gains"]+=row["passed"] and not old["passed"]
    return counts


if __name__=="__main__":
    runtime.verify()
    net = runtime.Actions(runtime.EXPORT,train.transitions())
    result = dict(inventory=inventory(net))
    pins = json.loads(nano16.RESULTS.read_text())
    for name in nano16.PACKETS:
        result[name] = breakdown(net,name,pins[name])
    print(json.dumps(result,indent=2,sort_keys=True))
