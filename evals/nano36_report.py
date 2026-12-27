"""Rebuild local decisions or validate the committed five-model report without weights."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from evals import nano35_report as protocol, nano36_controls as controls, nano36_reading as reading
from evals import nano36_history as history, nano36_code_dev as coding, nano36_development as language
from evals.nano35_report import prior, transitions, digest, load, files, save, reasoning, code_counts
from evals.nano36_controls import BASE, KEY, MODELS
from model.nano36 import prepare, runtime, train

PIN = Path(__file__).with_suffix(".json")
PAIR = (BASE, KEY)
ANALYSES = ((reading.FIRST,reading.REPORT), (history.PIN,history.REPORT),
            (language.FIRST,language.REPORT), (coding.PIN,coding.REPORT))


def sources():
    modules = (protocol, prior, protocol.protocol, controls, reading, history, coding, language,
               controls.worker, runtime, train, prepare)
    return files([Path(__file__), *(Path(m.__file__) for m in modules), prepare.PLAN, prepare.PIN,
                  train.PIN, train.PROOF, runtime.PIN, train.nano36_gradients.PIN, controls.PIN,
                  *(p for pair in ANALYSES for p in pair)])


def comparison(block,n,models=PAIR,methods=("exact","ranked")):
    prior.comparison(dict(block,results=reading.slots(block["results"])),n,
                     reading.slots(dict.fromkeys(models)),methods)
    return block["results"]


def program_transitions(scores,total,raw=False):
    def delta(name):
        return scores[name]["raw"] if raw else scores[name]
    for field in ("gains","losses"):
        count = sum(delta(k)[field] for k in history.STYLES)
        if delta(total)[field] != count or delta("both")[field] > count:
            raise ValueError("Inconsistent Python transitions")


def earlier(words,record,dev,programs):
    lost = {}
    total = comparison(words["retained"],888)
    names = {f:n for k,n,a in reading.HISTORY for f in (k,a) if f}
    if set(words["history"]) != set(names):
        raise ValueError("Incomplete history")
    for name,group in [*words["history"].items(),*((k,words[k]) for k,_ in reading.CROSSOVERS)]:
        comparison(group,names.get(name,80))
        for field in ("exact","ranked"):
            lost[name+"_"+field] = group["changes"][field]["losses"]
    comparison(words["phrasing"],80,methods=("exact",))
    lost["phrasing"] = words["phrasing"]["changes"]["exact"]["losses"]
    if words["lost"] != lost:
        raise ValueError("Changed individual reading losses")
    for method in ("exact","ranked"):
        rows = [words["history"][name] for name,_,_ in reading.HISTORY]
        if (any(sum(r["results"][m][method]["correct"] for r in rows) != total[m][method]["correct"]
                for m in PAIR) or any(sum(r["changes"][method][k] for r in rows)
                != words["retained"]["changes"][method][k] for k in ("gains","losses"))):
            raise ValueError("Inconsistent historical totals")
    for name,n in dict(article=128, correct=384, without=384, pairs=192, missing=192, direct=192, join=192).items():
        change = dev["changes"][name]
        transitions(*(dev["scores"][k][name] for k in PAIR),n,change)
        lost["development_"+name] = change["losses"]
    for name in ("predicate","composition"):
        group = programs[name]
        projected = {k:dict(v, counts=project(v["counts"])) for k,v in group["scores"].items()}
        protocol.development_gain(dict(group,scores=projected,code_status=project(group["code_status"])))
        program_transitions(group["scores"],"overall")
        if name == "predicate":
            lost["prior_python"] = group["scores"]["overall"]["losses"]
            lost["prior_python_both"] = group["scores"]["both"]["losses"]

    # Translate the two variable model columns for existing frozen validators only.
    def remap(rows):
        return {k:dict(v,counts=project(v["counts"])) for k,v in rows.items()}
    tasks, past = record["exercises"],record["replay"]
    program_transitions(tasks["scores"],"code",raw=True)
    lost["fixed_python_both"] = tasks["scores"]["both"]["raw"]["losses"]
    scores = remap({k:past["scores"][k] for k in history.SETS})
    scores["categories"] = remap(past["scores"]["categories"])
    if set(scores["categories"]) != set(prior.PUBLIC) or any(
            sum(v["raw"][k] for v in scores["categories"].values()) != scores["public"]["raw"][k]
            for k in ("gains","losses")):
        raise ValueError("Inconsistent public transitions")
    repeated, prose = protocol.repeated_controls(
        dict(tasks,scores=remap(tasks["scores"]),retention=remap(tasks["retention"])),
        dict(past,scores=scores),lost)
    labels = dict(zip(protocol.PAIRED,PAIR,strict=True))
    return {labels.get(k,k):v for k,v in repeated.items()}, prose, lost


def project(values):
    if set(values) not in (set(PAIR),set(MODELS)):
        raise ValueError("Invalid model columns")
    labels = dict(zip(PAIR,protocol.PAIRED,strict=True))
    return {labels.get(k,k):v for k,v in values.items()}


def abstention(group):
    results = group["results"]
    if set(results) != set(MODELS):
        raise ValueError("Incomplete abstention comparison")
    for row in results.values():
        a,b = row["answerable"],row["unknown"]
        if (row["total"] != 40 or any(type(row[k]) != int or not 0<=row[k]<=40
                                     for k in ("answerable","unknown","both"))
                or not max(0,a+b-40) <= row["both"] <= min(a,b)):
            raise ValueError("Impossible abstention pairs")
    for field in ("answerable","unknown","both"):
        transitions(*(results[k][field] for k in PAIR),40,group["changes"][field])
    return results


def summary(words,record,dev,programs):
    repeated, prose, lost = earlier(words,record,dev,programs)
    fresh, other, both = (comparison(words[k],80,MODELS) for k in ("fresh","crossover","both"))
    styles = [comparison(words["styles"][name],80,MODELS) for name in reading.STYLES]
    missing = abstention(words["abstention"])
    matrix = {}
    for k in MODELS:
        r = fresh[k]
        for field in ("exact","ranked"):
            a,b = (s[k][field]["correct"] for s in styles)
            if (a+b != r[field]["correct"]+other[k][field]["correct"]
                    or not max(0,a+b-80) <= both[k][field]["correct"] <= min(a,b)):
                raise ValueError("Inconsistent instruction pairs")
        transitions(r["no_passage"]["correct"],r["ranked"]["correct"],80,r["passage"])
        low, high = r["passage"]["ci95_pp"]
        if not -100 <= low <= high <= 100:
            raise ValueError("Invalid passage interval")
        spec,email,solved = code_counts(record["exercises"]["scores"],k,"code")
        matrix[k] = dict(public=record["replay"]["scores"]["public"]["counts"][k],
                         reading=r["exact"]["correct"], reasoning=reasoning(r), pairs=r["exact"]["both"],
                         alternate=other[k]["exact"]["correct"], both_styles=both[k]["exact"]["correct"],
                         ranked=r["ranked"]["correct"], without=r["no_passage"]["correct"],
                         answerable=missing[k]["answerable"], unknown=missing[k]["unknown"],
                         complete=missing[k]["both"], specification=spec, email=email, coding=solved)
    delta = {f:matrix[KEY][f]-matrix[BASE][f] for f in matrix[KEY]}
    exact, passage = words["fresh"]["changes"]["exact"],fresh[KEY]["passage"]
    scores = programs["composition"]["scores"]["both"]["counts"]
    checks = dict(reading=delta["reading"]>0 and exact["ci95_pp"][0]>0, reasoning=delta["reasoning"]>0,
                  story_pairs=delta["pairs"]>0, crossover=delta["both_styles"]>0,
                  styles=all(s[KEY]["exact"]["correct"]>=s[BASE]["exact"]["correct"] for s in styles),
                  passage=passage["ci95_pp"][0]>0 and matrix[KEY]["ranked"]>matrix[KEY]["without"],
                  abstention=delta["complete"]>0 and delta["unknown"]>0 and delta["answerable"]>=0,
                  code=delta["coding"]>0, compositions=scores[KEY]>scores[BASE],
                  prose=prose["after"]<=prose["before"], no_losses=not any(lost.values()))
    return dict(matrix=matrix, checks=checks, eligible=all(checks.values()), exact=exact, passage=passage,
                repeated=repeated, lost=lost)


def verified():
    fit, proof, model = map(load,(train.PIN,train.PROOF,runtime.PIN))
    runtime.validate(fit,proof,sum(load(prepare.PIN)["counts"].values()))
    if (proof["first"] != digest(train.PIN) or proof["weights"] != model["weights"]
            or model["parent"] != fit["identity"]["parent"] or len(model["replay"]) != 64):
        raise ValueError("Checkpoint changed")
    words,record,dev,programs = [load(report) for _,report in ANALYSES]
    for (pin,_),evidence in zip(ANALYSES,(words,record,dev,programs),strict=True):
        if evidence["first"] != digest(pin):
            raise ValueError("Changed first responses")
    controls_used = load(controls.PIN)
    models = words["models"]
    current = {k:model[k] for k in ("weights","parent")}
    historic = load(history.PIN)["identity"]
    previous = history.previous()[3]["identity"]["models"]
    if (any(obj["candidate"] != KEY or obj["baseline"] != BASE
            for obj in (words, record, programs, historic, record["exercises"], record["replay"]))
            or any(words[k] != v for k,v in load(reading.FIRST).items())
            or set(models) != set(MODELS) or models[KEY] != current or models[BASE]["weights"] != model["parent"]
            or words["controls"] != controls_used["runs"]
            or controls_used["identity"]["models"] != {k:models[k] for k in MODELS if k != KEY}
            or any(models[k] != v for k,v in controls.previous()["models"].items() if k in MODELS)
            or historic["model"] != current or set(historic["models"]) != set(MODELS)
            or historic["models"][KEY] != dict(current,format="roles")
            or any(historic["models"][k] != previous[k] for k in MODELS if k != KEY)
            or any(any(models[k].get(f) != v for f,v in historic["models"][k].items() if f != "format" or k not in PAIR)
                   for k in MODELS)
            or load(language.FIRST)["identity"]["model"] != current
            or load(coding.PIN)["identity"]["models"] != {k:models[k] for k in PAIR}):
        raise ValueError("Changed comparison identity")
    return dict(weights=model["weights"],reproduced=True,**summary(words,record,dev,programs))


def read(seal=False,recount=False):
    if seal and PIN.exists():
        raise FileExistsError(PIN)
    stamp = sources()
    if seal or recount:
        with redirect_stdout(StringIO()):
            runtime.verify()
            language.run()
            reading.run()
            coding.assess()
            history.assess()
    result = dict(files=stamp,**verified())
    if sources() != stamp:
        raise ValueError("Source changed during recount")
    if seal:
        save(PIN,result)
    if result != load(PIN):
        raise ValueError("Report changed")
    print("Model",*result["matrix"][KEY])
    for k,row in result["matrix"].items():
        print(k,*row.values())
    print("Failed checks",[k for k,v in result["checks"].items() if not v])
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--seal",action="store_true")
    action.add_argument("--recount",action="store_true")
    read(**vars(parser.parse_args()))
