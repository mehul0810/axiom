"""Rebuild local decisions or validate the committed five-model report without weights."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from evals import nano35_report as protocol, nano37_controls as controls, nano37_reading as reading
from evals import nano37_history as history, nano37_code_dev as coding, nano37_development as language
from evals.nano35_report import prior, digest, load, files, save
from evals import nano_study, nano36_report, nano37_reference as reference
from evals.nano37_controls import BASE, KEY, MODELS
from model.nano37 import prepare, runtime, train

PIN = Path(__file__).with_suffix(".json")
PAIR = (BASE, KEY)
summary = nano_study.Study(reading,history,coding).summary
ANALYSES = ((reading.FIRST,reading.REPORT), (history.PIN,history.REPORT),
            (language.FIRST,language.REPORT), (coding.PIN,coding.REPORT))


def sources():
    modules = (protocol, prior, protocol.protocol, controls, reading, history, coding, language,
               controls.worker, runtime, train, prepare, nano_study, nano36_report, reference)
    return files([Path(__file__), *(Path(m.__file__) for m in modules), prepare.PLAN, prepare.PIN,
                  train.PIN, train.PROOF, runtime.PIN, train.nano36_gradients.PIN, controls.PIN,
                  reference.REPORT, *(p for pair in ANALYSES for p in pair)])


def dependencies(tables):
    for table in tables:
        if not table or any(digest(prepare.ROOT / name) != sha for name,sha in table.items()):
            raise ValueError("Changed study dependency")


def verified():
    fit, proof, model = map(load,(train.PIN,train.PROOF,runtime.PIN))
    runtime.validate(fit,proof,sum(load(prepare.PIN)["counts"].values()))
    if (proof["first"] != digest(train.PIN) or proof["weights"] != model["weights"]
            or model["parent"] != fit["identity"]["parent"] or len(model["replay"]) != 64):
        raise ValueError("Checkpoint changed")
    dependencies([fit["identity"]["files"],model["files"],load(prepare.PIN)["sources"]])
    words,record,dev,programs = [load(report) for _,report in ANALYSES]
    for (pin,_),evidence in zip(ANALYSES,(words,record,dev,programs),strict=True):
        if evidence["first"] != digest(pin):
            raise ValueError("Changed first responses")
    controls_used = load(controls.PIN)
    manifests = [load(pin) for pin,_ in ANALYSES]+[controls_used]
    dependencies(m.get("identity",m)["files"] for m in manifests)
    models = words["models"]
    current = {k:model[k] for k in ("weights","parent")}
    historic = load(history.PIN)["identity"]
    previous = history.previous()[3]["identity"]["models"]
    if (any(obj["candidate"] != KEY or obj["baseline"] != BASE
            for obj in (words, record, programs, historic, record["exercises"], record["replay"]))
            or any(words[k] != v for k,v in load(reading.FIRST).items())
            or set(models) != set(MODELS) or models[KEY] != current or models[BASE]["weights"] != model["baseline"]
            or model["parent"] != load(train.parent.PIN)["weights"]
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
    result = summary(words,record,dev,programs)
    cpu = reference.read()
    checks = result["checks"]
    # Retain both original Metal measurements. The fixed CPU reference
    # resolves the small run-to-run variation in the historical reduction.
    result["metal_prose"] = checks["prose"]
    checks["prose"] = cpu["matched"] and cpu["nonincreasing"]
    result["eligible"] = all(checks.values())
    return dict(weights=model["weights"],reproduced=True,**result)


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
