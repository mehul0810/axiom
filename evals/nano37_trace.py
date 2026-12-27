"""Measure how often a full source word is actually used. Keep first grades unchanged."""
from collections import Counter
import ast
from pathlib import Path

from axiom_resources import Planner, model_session
from evals import nano37_controls as controls, nano37_history as history, nano37_reading as reading
from evals import nano35_code_analysis as syntax, nano37_code_dev as coding
from evals.nano35_report import load
from evals.nano37_controls import BASE, KEY, digest, files, save
from model.nano import __main__ as nano
from model.nano37 import runtime

REPORT = Path(__file__).with_suffix(".json")


def generate(mx,net,prompt,recorded):
    observed = []
    def observe(ids,cache,only_last):
        output,state = net(ids,cache,only_last)
        if cache is None:
            marker,proposal = state[3][0]
            if marker != len(prompt)-1:
                raise ValueError("Wrong assistant boundary")
            observed.append(proposal)
        return output,state

    actual = nano.generate_counted(mx,observe,net.tok,prompt,32)
    if len(observed)!=1 or actual != (recorded["answer"],recorded["stopped"],recorded["generation_tokens"]):
        raise ValueError("Unstable evaluation replay")
    proposal = observed[0]
    if proposal and (len(proposal)!=actual[2] or not actual[1] or net.tok.decode(proposal[:-1])!=actual[0]):
        raise ValueError("Proposal did not match output")
    return bool(proposal)


def public():
    submissions = []
    groups,_ = history.prior.repeat.original.packets()
    ids = [row["id"] for group in history.refs.OLD.PUBLIC for row in groups[group]]
    for source,name in ((history.archive,BASE),(history,KEY)):
        pin = load(source.PIN)
        saved = history.verified(source.RUN/"generation.json",pin["runs"]["generation"])
        first = saved["run"]["cases"][:143]
        if (len(ids)!=143 or saved["identity"]!=pin["identity"] or saved["run"]["model"]!=name
                or [row["id"] for row in first]!=ids):
            raise ValueError("Different public comparison")
        submissions.append(first)
    return sum(a["answer"]!=b["answer"] for a,b in zip(*submissions,strict=True))


def form(text):
    """Distinguish a conditional expression from a filtered comprehension."""
    source = coding.grader.admissible(text)
    if source is None:
        return "rejected"
    tree = ast.parse(source)
    edit = any(isinstance(n,ast.IfExp) for n in ast.walk(tree))
    select = any(isinstance(n,ast.comprehension) and n.ifs for n in ast.walk(tree))
    if edit and select:
        return "mixed"
    return "conditional" if edit else "filter" if select else "other"


def programs():
    scores = load(coding.REPORT)
    if digest(coding.PIN)!=scores["first"]:
        raise ValueError("Unmatched first submissions")
    cases, outputs, _, _ = coding.read()
    result = {}
    for name, models in outputs.items():
        identify = syntax.predicate if name=="predicate" else form
        result[name] = {}
        for model,rows in models.items():
            counts = Counter(identify(row["answer"]) for row in rows)
            if (sum(counts.values())!=len(cases[name])
                    or counts["rejected"]!=scores[name]["code_status"][model].get("rejected",0)):
                raise ValueError("Unmatched rejection count")
            result[name][model] = dict(counts)
    return result


def run():
    sources = [Path(__file__),runtime.PIN,reading.REPORT,reading.FIRST,history.PIN,
               Path(syntax.__file__),Path(coding.__file__),coding.PIN,coding.REPORT,
               history.archive.PIN,history.REPORT,Path(nano.__file__),Path(controls.__file__)]
    stamp = files(sources)
    first = load(reading.FIRST)
    result = load(reading.REPORT)
    if (result["first"]!=digest(reading.FIRST) or load(history.REPORT)["first"]!=digest(history.PIN)
            or first["models"][KEY]["weights"]!=runtime.verify()["weights"]):
        raise ValueError("Different results")
    rows = controls.questions()[0][:80]
    prior = history.verified(controls.RUN/("fresh-"+BASE+".json"),first["controls"][BASE])
    current = history.verified(controls.RUN/("reading-"+KEY+".json"),first["runs"]["reading"])
    older, answers = (item["output"]["rows"][:80] for item in (prior,current))
    counts = {key:Counter() for key in ("encoder","trunk")}
    planner = Planner("eco")
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7*1024**3)
        mx.set_cache_limit(512*1024**2)
        net = runtime.load()
        for question,old,answer in zip(rows,older,answers,strict=True):
            if planner(32).check().max_tokens < 32:
                raise ValueError("Insufficient budget")
            prefix = nano.prompt_ids(net.tok,question["prompt"],32)
            used = generate(mx,net,prefix,answer)
            before,after = (x["answer"].strip()==question["expected"] for x in (old,answer))
            counts["encoder" if used else "trunk"].update(
                total=1,correct=int(after),gains=int(after and not before),losses=int(before and not after))
    totals = {k:sum(row[k] for row in counts.values()) for k in ("correct","total","gains","losses")}
    fresh = result["fresh"]
    if (totals["total"]!=80 or totals["correct"]!=fresh["results"][KEY]["exact"]["correct"]
            or any(totals[k]!=fresh["changes"]["exact"][k] for k in ("gains","losses"))):
        raise ValueError("Diagnostic and primary scores differ")
    record = dict(files=stamp,reading=counts,public_changed=public(),programs=programs())
    if stamp!=files(sources):
        raise ValueError("Changed diagnostic inputs")
    if not REPORT.exists():
        save(REPORT,record)
    if load(REPORT)!=record:
        raise ValueError("Different trace")
    print(counts,record["public_changed"])


if __name__=="__main__":
    run()
