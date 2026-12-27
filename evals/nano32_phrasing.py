"""Post-hoc paired instruction diagnostic. Keep the task, order and weights fixed."""
import argparse
import json
from pathlib import Path

from axiom_resources import Planner, model_session
from evals import nano32_confirm_read as study, nano32_confirm_blind as blind, nano32_confirm_activity as activity
from evals.nano32_confirm_read import BASE, KEY, prepare, public, save, digest, public_worker
from evals.reading_scores import paired_interval
from model.nano import __main__ as nano
from model.nano32 import conservative, recovery_data

REPORT = Path(__file__).with_suffix(".json")
PRIVATE = prepare.RUN/"phrasing.json"


def prompts(rows):
    questions = [entry[i] for entry in blind.pairs() for i in (2,5)]
    result = []
    for row,q in zip(rows,questions,strict=True):
        if q not in row["prompt"] or row["passage"] not in row["prompt"]:
            raise ValueError("Changed question or passage")
        form = recovery_data.STYLES[{"question_first":0,"passage_first":1}[row["style"]]]
        result.append(form.format(q=q,p=row["passage"]))
    if len(set(result))!=80 or set(result) & {r["prompt"] for r in rows}:
        raise ValueError("Repeated diagnostic prompt")
    return result


def changes(rows,original,alternative):
    def hits(texts):
        return [int(text.strip()==r["expected"]) for r,text in zip(rows,texts,strict=True)]
    a,b = hits(original),hits(alternative)
    delta = [y-x for x,y in zip(a,b,strict=True)]
    pairs = lambda v: sum(x*y for x,y in zip(v[::2],v[1::2],strict=True))
    return dict(original=sum(a),familiar=sum(b),gains=delta.count(1),losses=delta.count(-1),
                original_pairs=pairs(a),familiar_pairs=pairs(b),ci95_pp=paired_interval(delta))


def generate(net,prompts,mx,planner):
    tok = nano.Tokenizer()
    outputs = []
    for prompt in prompts:
        if planner(32).check().max_tokens<32:
            raise ValueError("Insufficient generation budget")
        ids = nano.prompt_ids(tok,prompt,32)
        outputs.append(nano.generate_counted(mx,net,tok,ids,32)[0])
    return outputs


def run(collect=False):
    rows,groups,stamp,_ = study.inputs()
    first = json.loads(public_worker.verified(study.FIRST,json.loads(study.REPORT.read_text())["first"]))
    variants = prompts(rows)
    paths = [Path(__file__),Path(activity.__file__),study.FIRST,study.REPORT,conservative.PIN,recovery_data.PIN]
    inputs = dict(files=prepare.files(paths),prompts=public.digest(variants))
    if collect:
        if REPORT.exists() or PRIVATE.exists():
            raise FileExistsError("Already collected phrasing diagnostic")
        planner = Planner("eco")
        with model_session("benchmark",planner=planner):
            import mlx.core as mx
            mx.set_default_device(mx.gpu)
            mx.set_memory_limit(7*1024**3)
            mx.set_cache_limit(512*1024**2)
            net = conservative.load()
            answers = {k:generate(model,variants,mx,planner) for k,model in ((BASE,net.base),(KEY,net))}
            active = []
            tok = nano.Tokenizer()
            for prompts_only in ([r["prompt"] for r in rows],variants):
                entries = [(i,nano.prompt_ids(tok,q,32)) for i,q in enumerate(prompts_only)]
                _,indices = activity.coverage(mx,net,planner,entries)
                active.append(sorted(indices))
        save(PRIVATE,dict(inputs=inputs,answers=answers,active=active))
    sha = digest(PRIVATE) if collect else json.loads(REPORT.read_text())["responses"]
    data = json.loads(public_worker.verified(PRIVATE,sha))
    if data["inputs"]!=inputs or inputs["files"]!=prepare.files(paths):
        raise ValueError("Changed diagnostic")
    scores = {}
    for key in (BASE,KEY):
        packet = rows+study.historical_rows(groups) if key==KEY else rows
        _,arm = study.collect_arm(key,packet,stamp,first)
        original = [r["answer"] for r in arm["rows"][:80]]
        answers = data["answers"][key]
        scores[key] = changes(rows,original,answers)
    # The last arm above is the candidate. Group its outcomes by support transition.
    before,after = map(set,data["active"])
    transitions = {}
    for i,(row,a,b) in enumerate(zip(rows,original,answers,strict=True)):
        key = ("active" if i in before else "inactive")+"_to_"+("active" if i in after else "inactive")
        counts = transitions.setdefault(key,dict(total=0,gains=0,losses=0))
        delta = int(b.strip()==row["expected"])-int(a.strip()==row["expected"])
        counts["total"] += 1
        counts["gains"] += int(delta==1)
        counts["losses"] += int(delta==-1)
    result = dict(**inputs,responses=sha,scores=scores,transitions=transitions)
    if collect:
        save(REPORT,result)
    if result!=json.loads(REPORT.read_text()):
        raise ValueError("Different paired outcomes")
    print(scores)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect",action="store_true")
    run(**vars(parser.parse_args()))
