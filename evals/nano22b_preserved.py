"""Post-fit ablation. Drop the entire LM update and verify the retained paths."""
import json
from pathlib import Path

from axiom_resources import Planner, model_session
from evals import nano22b as review, nano22b_collect as collect, nano22b_prior as prior
from evals import nano21_worker as parent, public
from evals.nano12_controls import prompts, save
from model.nano import __main__ as nano
from model.nano11.sources import digest
from model.nano21 import runtime
from model.nano22 import preserved, prepare as pilot

REPORT = Path(__file__).with_suffix(".json")


def evidence():
    paths = [Path(__file__), Path(preserved.__file__), Path(preserved.trial.__file__),
             pilot.HERE/"__main__.py", review.PIN, parent.runtime.PIN]
    return {p.name:digest(p) for p in paths}


def unchanged(net, tok, requests, planner, cap):
    """Check every routing decision where there is no new candidate to grade."""
    for i, q in enumerate(requests):
        if i % 64 == 0:
            planner.before_load()
        ids = nano.prompt_ids(tok, q, cap)
        text = tok.decode(ids[2:-1])
        if net.decide(text) != runtime.Decoder.decide(net, text):
            raise ValueError("New behavior on an earlier request requires independent assessment")
    return len(requests)


def compare(mx, net, tok, requests, originals, trials, planner):
    """Match fixed outputs, including stopping behavior. No reference solutions."""
    changes = 0
    headers = []
    for i,(q, baseline, candidate) in enumerate(zip(requests, originals, trials, strict=True)):
        if i % 64 == 0:
            planner.before_load()
        if q["id"] != baseline["id"] or q["id"] != candidate["id"] or set(q) != {"id","prompt"}:
            raise ValueError("Prompt mismatch")
        ids = nano.prompt_ids(tok, q["prompt"], 384)
        text = tok.decode(ids[2:-1])
        route, value = net.decide(text)
        if baseline["route"] != "header":
            if route != baseline["route"] or (route != "fallback" and
                    tok.decode(tok.encode(value)[:384]) != baseline["answer"]):
                raise ValueError("Changed inherited decision")
            continue
        if planner(384).check().max_tokens < 384:
            raise RuntimeError("Insufficient budget")
        actual = parent.completion(*runtime.generate_counted(mx,net,tok,ids,384))
        learned = route == "program"
        if learned != (candidate["route"] == "phrases") or route not in ("program","header"):
            raise ValueError("Unverified component")
        target = candidate if learned else baseline
        if actual["route"] != route or any(actual[k] != target[k] for k in ("answer","generation_tokens","finish_reason")):
            raise ValueError("Response has no matching frozen grade")
        changes += learned
        headers.append(actual)
    return dict(total=len(requests), specialist=changes, headers=len(headers), digest=public.digest(headers))


def run():
    if REPORT.exists():
        raise FileExistsError(REPORT)
    files = evidence()
    review.verify()
    groups, runs = collect.runs()
    results = json.loads(review.grades.REPORT.read_text())
    pin = parent.checked()
    tok = nano.Tokenizer()
    history = next(c for k,c in collect.previous.packets() if k=="retention")
    _, pairs = prior.packets(tok)
    protected = {
        "retention": [r["prompt"] for r in history],
        "rephrased": [q for a,b,_ in pairs for q in (a,b)],
        "previous_dev": [q for _,q,_ in pilot.parent_data()["dev"]],
        "pilot_dev": [r[1] for rows in pilot.read()[0]["dev"].values() for r in rows],
    }
    planner = Planner("eco")
    comparison = {}
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        net = preserved.load()
        earlier = {k:unchanged(net,tok,qs,planner,160 if k=="rephrased" else 384)
                   for k,qs in protected.items()}
        for name,cases in groups.items():
            arms = {a["model"]:a["cases"] for a in runs[name]}
            if name in ("pilot","blind"):
                previous = (collect.old if name=="pilot" else collect.controls).read()[0]["cases"]
            elif name in collect.DEV:
                previous = arms[collect.PARENT]
            else:
                previous = collect.nano19.unpack(collect.PARENT,collect.previous.read(name,cases,pin))["cases"]
            output = compare(mx,net,tok,prompts(cases),previous,arms[collect.KEY],planner)
            # A group may reuse an earlier score only if the whole group matches
            # that arm. Do not stitch partial scores together from different models.
            if output["specialist"] and output["specialist"] != output["headers"]:
                raise ValueError("Mixed outcomes require a separate evaluation")
            source = collect.KEY if output["specialist"] else collect.PARENT
            result = results[name]
            change = result["versus_parent"][collect.KEY] if source == collect.KEY else dict(gains=0,losses=0)
            comparison[name] = dict(**output, matches=source, passed=result["counts"][source], **change)
    if files != evidence() or pin != parent.checked():
        raise ValueError("Inputs changed")
    review.verify()
    report = dict(files=files, inherited=earlier, groups=comparison,
                  losses=sum(v["losses"] for v in comparison.values()))
    save(REPORT, report)
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    run()
