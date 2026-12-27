"""Rebuild local decisions or validate the committed five-model report without weights."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from evals import nano35_report as protocol, nano38_controls as controls, nano38_reading as reading
from evals import nano38_history as history, nano38_code_dev as coding, nano38_development as language
from evals.nano35_report import prior, digest, load, files, save
from evals import nano_study, nano37_report, nano38_reference as reference, nano38_trace as trace
from evals.nano38_controls import BASE, KEY, MODELS
from model.nano38 import prepare, runtime, train, audit

PIN = Path(__file__).with_suffix(".json")
PAIR = (BASE, KEY)
study = nano_study.Study(reading,history,coding)
ANALYSES = ((reading.FIRST,reading.REPORT), (history.PIN,history.REPORT),
            (language.FIRST,language.REPORT), (coding.PIN,coding.REPORT))


def sources():
    modules = (protocol, prior, protocol.protocol, controls, reading, history, coding, language,
               controls.worker, runtime, train, prepare, nano_study, nano37_report, reference, trace)
    return files([Path(__file__), *(Path(m.__file__) for m in modules), prepare.PLAN, prepare.PIN,
                  train.PIN, train.PROOF, runtime.PIN, audit.PIN, trace.REPORT, controls.PIN,
                  reference.REPORT, *(p for pair in ANALYSES for p in pair)])


def decision(result,raw,old_missing,programs,fit,cpu):
    # 3.7's last development panel is also historical now. Keep every
    # one of its previous passes subject to the no-loss criterion.
    lost = result["lost"]
    lost.update(old_missing)
    for label in coding.RETAINED:
        for field in ("both","overall"):
            lost[label+"_"+field] = programs[label]["scores"][field]["losses"]
    lost["guard"] = fit["arms"][fit["selected"]]["after"]["lost"]
    current = result["matrix"][KEY]
    first,new = (raw[k] for k in reading.RAW)
    checks = result["checks"]
    result["metal_nonincreasing"] = checks.pop("prose")
    # The last old composition panel is a retention test, with no new
    # development family introduced for the 3.8 base-language study.
    result["development_composition_gain"] = checks.pop("compositions")
    checks.update(
        public=current["public"]>=8,
        comprehension=current["reading"]>=28,
        reasoning_target=current["reasoning"]>=15,
        missing=current["unknown"]>=16,
        executed=current["email"]+current["specification"]>=20,
        paired_code=current["coding"]>=5,
        base_reading=new["reading"]>first["reading"],
        base_reasoning=new["reasoning"]>first["reasoning"],
        prose=cpu["matched"] and cpu["nonincreasing"] and not cpu["unchanged"]
              and cpu["runs"][1]["host"]["loss"]<cpu["runs"][0]["host"]["loss"],
        no_losses=not any(lost.values()))
    result.update(eligible=all(checks.values()),unassisted=raw,selected=fit["selected"])
    return result


def verified():
    audit.read()
    fit, proof, model = map(load,(train.PIN,train.PROOF,runtime.PIN))
    selected = runtime.validate(fit,proof,load(prepare.PIN))
    if (proof["first"] != digest(train.PIN) or proof["weights"] != model["weights"]
            or model["parent"]!=fit["identity"]["baseline"] or model["base"]!=fit["identity"]["base"]
            or model["selected"]!=fit["selected"] or selected["parameters"]!=model["counts"]["trained"]
            or model["counts"]["total"]!=load(train.baseline.PIN)["counts"]["total"] or len(model["replay"]) != 64):
        raise ValueError("Checkpoint changed")
    nano37_report.dependencies([fit["identity"]["files"],model["files"],load(prepare.PIN)["files"]])
    words,record,dev,programs = [load(report) for _,report in ANALYSES]
    for (pin,_),evidence in zip(ANALYSES,(words,record,dev,programs),strict=True):
        if evidence["first"] != digest(pin):
            raise ValueError("Changed first responses")
    controls_used = load(controls.PIN)
    manifests = [load(pin) for pin,_ in ANALYSES]+[controls_used]
    nano37_report.dependencies(m.get("identity",m)["files"] for m in manifests)
    models = words["models"]
    current = {k:model[k] for k in ("weights","parent")}
    historic = load(history.PIN)["identity"]
    previous = history.previous()[3]["identity"]["models"]
    if (any(obj["candidate"] != KEY or obj["baseline"] != BASE
            for obj in (words, record, dev, programs, historic, record["exercises"], record["replay"]))
            or any(words[k] != v for k,v in load(reading.FIRST).items())
            or set(models) != set(MODELS) or models[KEY] != current or models[BASE]["weights"] != model["baseline"]
            or model["parent"]!=model["baseline"] or model["base"]!=load(train.base.PIN)["weights"]
            or model["baseline"]!=load(train.baseline.PIN)["weights"]
            or words["previous_abstention"]["results"][BASE] != load(controls.old.REPORT)["abstention"]["results"][BASE]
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
    history.validate(record["replay"],record["exercises"],record["response_changes"])
    raw,older = reading.validate_extra(words,model,controls_used)
    result = study.summary(words,record,dev,programs)
    cpu = reference.read()
    if not cpu["matched"]:
        raise ValueError("Unstable CPU score")
    locked = trace.read(words)
    decision(result,raw,older,programs,fit,cpu)
    return dict(weights=model["weights"],reproduced=True,
                fixed_answers=locked["fresh"],public_changes=record["response_changes"],**result)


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
    print("Base only",*result["unassisted"][reading.RAW[0]])
    for k,row in result["unassisted"].items():
        print(k,*row.values())
    print("Eligible",result["eligible"])
    print("Failed checks",[k for k,v in result["checks"].items() if not v])
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--seal",action="store_true")
    action.add_argument("--recount",action="store_true")
    read(**vars(parser.parse_args()))
