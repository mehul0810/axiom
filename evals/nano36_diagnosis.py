"""Post-study diagnostics only. Never change a first answer, threshold or grade."""
import ast
from collections import Counter
import json
from pathlib import Path

from axiom_resources import Planner, model_session
from evals import nano36_controls as controls, nano36_history as history, nano36_report as report
from evals.nano36_report import BASE, KEY, files, load, reading, save
from model.nano import __main__ as nano
from model.nano36 import decoder, features, runtime

REPORT = Path(__file__).with_suffix(".json")


def changed(left, right):
    return sum(a["answer"] != b["answer"] for a,b in zip(left,right,strict=True))


def public_changes():
    groups, _ = history.prior.repeat.original.packets()
    ids = [row["id"] for name in history.refs.OLD.PUBLIC for row in groups[name]]
    if len(set(ids)) != 143 or len(ids) != 143:
        raise ValueError("Invalid public packet")
    results = []
    for module, name in ((history.replay, BASE), (history, KEY)):
        pin = load(module.PIN)
        saved = history.verified(module.RUN/"generation.json",pin["runs"]["generation"])
        rows = saved["run"]["cases"]
        if (saved["identity"] != pin["identity"] or saved["run"]["model"] != name
                or [r["id"] for r in rows[:143]] != ids):
            raise ValueError("Changed public order or model")
        results.append(rows[:143])
    return changed(*results)


def operators(code):
    source = history.old.admissible(code)
    return None if source is None else {type(node) for node in ast.walk(ast.parse(source))}


def changes(before, after):
    old, new = operators(before), operators(after)
    if old is None:
        raise ValueError("Unrecognized earlier passing function")
    if new is None:
        return dict(rejected=1)
    return dict(added_modulo=int(ast.Mod in new-old), dropped_multiply=int(ast.Mult in old-new),
                dropped_conditional=int(ast.IfExp in old-new))


def lost_operations():
    pin = load(history.PIN)
    arm = history.verified(history.RUN/"exercises.json",pin["runs"]["exercises"])
    if arm["identity"] != pin["identity"]:
        raise ValueError("Unknown exercises")
    groups = history.split(history.tasks.read(),arm["run"],pin["identity"]["models"][KEY])
    name = "familiar_operations"
    tasks, outputs = groups[name]
    grades = load(history.REPORT)["exercises"]["retention"][name]["raw"]
    lost = set(grades["lost_ids"])
    if len(lost) != grades["losses"] or not lost <= {t["id"] for t in tasks}:
        raise ValueError("Unmatched losses")
    counts = Counter()
    for task, old, new in zip(tasks,outputs[BASE],outputs[KEY],strict=True):
        if task["id"] in lost:
            counts.update(changes(old["answer"],new["answer"]))
    return dict(lost=len(lost),**counts)


def explain(mx, net, prompt, prefix):
    # Observe the word scores separately from the actual proposal. The model
    # still owns its decision and must reproduce the sealed output exactly.
    raw, ids, shape = features.parse(net.tok.decode(prompt),net.spec["vocab"])
    route, word, _ = net.update.scores(mx.array(ids[None]), mx.array(shape[None]))
    choice = mx.softmax(route[0])
    span = mx.softmax(word[0])
    mode = int(choice.argmax().item())
    pos = int(span.argmax().item())
    selected = raw[pos-1] if shape[pos,0] else None
    if not choice[mode].item() >= decoder.MIN_ROUTE:
        return "uncertain_route", selected
    if mode != features.READ:
        return "other_mode", selected
    if decoder.protects_prefix(prefix,raw):
        return "parent_prefix", selected
    if not selected or not span[pos].item() >= decoder.MIN_SPAN:
        return "uncertain_word", selected
    return "proposed", selected


def trace(mx, net, questions, saved):
    reasons = Counter()
    words = []
    original = net.propose

    def observe(prompt,prefix):
        result = original(prompt,prefix)
        reason, word = explain(mx,net,prompt,prefix)
        if bool(result) != (reason == "proposed"):
            raise ValueError("Diagnostic and decoder disagree")
        reasons[reason] += 1
        words.append(word)
        return result

    net.propose = observe
    try:
        for index, (row, first) in enumerate(zip(questions,saved,strict=True),1):
            ids = nano.prompt_ids(net.tok,row["prompt"],32)
            actual = nano.generate_counted(mx,net,net.tok,ids,32)
            if len(words) != index:
                raise ValueError("Expected one proposal decision per question")
            if actual != (first["answer"],first["stopped"],first["generation_tokens"]):
                raise ValueError("Different answer on diagnostic replay")
    finally:
        net.propose = original
    labels = [r["expected"] for r in questions]
    prior = [r["answer"].strip() == t for r,t in zip(saved,labels,strict=True)]
    raw = [w == t for w,t in zip(words,labels,strict=True)]
    return dict(decisions=dict(reasons), recorded=sum(prior), raw_words=sum(raw),
                raw_only=sum(y and not x for x,y in zip(prior,raw,strict=True)),
                recorded_only=sum(x and not y for x,y in zip(prior,raw,strict=True)))


def run():
    paths = [Path(__file__),report.PIN,history.PIN,history.replay.PIN,history.REPORT,
             reading.FIRST,controls.PIN,runtime.PIN,Path(decoder.__file__),Path(features.__file__),
             Path(history.old.__file__)]
    stamp = files(paths)
    scores = report.read()
    first = load(reading.FIRST)
    rows = controls.questions()[0]
    old = history.verified(controls.RUN/("fresh-"+BASE+".json"),first["controls"][BASE])
    new = history.verified(controls.RUN/("reading-"+KEY+".json"),first["runs"]["reading"])
    a,b = old["output"]["rows"],new["output"]["rows"]
    result = dict(files=stamp,public_changed=public_changes(),operators=lost_operations(),
                  primary_changed=changed(a[:80],b[:80]), alternate_changed=changed(a[80:160],b[80:160]))
    with model_session("benchmark",planner=Planner("eco")):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7*1024**3)
        mx.set_cache_limit(512*1024**2)
        result["primary"] = trace(mx,runtime.load(),rows[:80],b[:80])
    if files(paths) != stamp or result["primary"]["recorded"] != scores["matrix"][KEY]["reading"]:
        raise ValueError("Changed study")
    if not REPORT.exists():
        save(REPORT,result)
    if result != load(REPORT):
        raise ValueError("Diagnostic changed")
    print(json.dumps({k:v for k,v in result.items() if k!="files"}))


if __name__ == "__main__":
    run()
