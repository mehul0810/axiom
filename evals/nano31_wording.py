"""Exploratory wording sensitivity. The 24 tasks and official scores remain unchanged."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from evals import nano31_tasks as tasks, nano31_confirm as extra
from evals.nano31_tasks import MODELS, BASE, KEY, digest, public, public_worker, save
from model.nano31 import coding, prepare

RUN = prepare.RUN/"wording"
PIN = Path(__file__).with_name("nano31_wording_first.json")
REPORT = Path(__file__).with_suffix(".json")
VERDICTS = RUN/"verdicts.json"
MODES = ("familiar_operations", "familiar_prompt")


def variants():
    """Change only phrasing, in the natural enumeration order of the original packet."""
    original = [r for r in tasks.packet() if r["suite"]=="code"]
    result = {name:[] for name in MODES}
    for family, pairs in coding._RESERVED.items():
        for i,j in sorted(pairs):
            action = coding._lesson(family,i,j)[0]
            for k,(output,_,_) in enumerate(coding._OUTPUTS):
                case = original[len(result[MODES[0]])]
                if case["prompt"]!=coding._prompt(True,pairs[i,j][0],output,0):
                    raise ValueError("Changed exercise order")
                for mode,keep in zip(MODES,(True,False),strict=True):
                    text = coding._prompt(keep,action,output,i+j+k)
                    result[mode].append(dict(case,prompt=text))
    known = {q for _,q,_ in coding.training()} | {r["prompt"] for r in original}
    prompts = [r["prompt"] for cases in result.values() for r in cases]
    if len(set(prompts))!=48 or known.intersection(prompts):
        raise ValueError("Missing or repeated wording control")
    return result


def identity(cases):
    before = json.loads(tasks.PIN.read_text())
    stamp = tasks.identity(tasks.packet(),tasks.prior.packet())
    if stamp!=before["identity"]:
        raise ValueError("Different model, sources or controls")
    return dict(primary=digest(tasks.REPORT),first=digest(tasks.PIN),tasks=public.digest(cases),
                files=prepare.files([Path(__file__),Path(extra.__file__),Path(coding.__file__)]))


def read(collect=False):
    if collect:
        if PIN.exists():
            raise FileExistsError(PIN)
        RUN.mkdir(mode=0o700,parents=True,exist_ok=True)
    cases = variants()
    stamp = identity(cases)
    expected = None if collect else json.loads(PIN.read_text())
    messages = json.dumps([r["prompt"] for rows in cases.values() for r in rows])
    models = json.loads(tasks.PIN.read_text())["identity"]["models"]
    arms, hashes = {}, {}
    for key in MODELS:
        path = RUN/(key+".json")
        if collect and not path.exists():
            print("Wording",key,flush=True)
            p = subprocess.run([sys.executable,"-IB",tasks.__file__,"--worker",key],
                               text=True,input=messages,stdout=subprocess.PIPE,timeout=2400,check=True)
            arm = json.loads(p.stdout)
            tasks.prior.validate(arm,key,models[key])
            save(path,dict(identity=stamp,arm=arm))
        hashes[key] = digest(path) if collect else expected["runs"][key]
        saved = json.loads(public_worker.verified(path,hashes[key]))
        if saved["identity"]!=stamp:
            raise ValueError("Changed diagnostic")
        arms[key] = tasks.prior.validate(saved["arm"],key,models[key])
    sealed = dict(identity=stamp,runs=hashes)
    if (identity(variants())!=stamp or any(a["prompt_tokens"]!=b["prompt_tokens"]
            for a,b in zip(arms[BASE],arms[KEY],strict=True))):
        raise ValueError("Mismatched diagnostic prompts")
    if collect:
        save(PIN,sealed)
    if json.loads(PIN.read_text())!=sealed:
        raise ValueError("Different responses")
    return cases,arms


def assess(grade=False):
    if grade and REPORT.exists():
        raise FileExistsError(REPORT)
    stamp = digest(PIN)
    cases,arms = read()
    if grade and not VERDICTS.exists():
        # Use identical primary controls on both variants. Check the same
        # functions again on fresh lists using the original independent oracle.
        original = [r for r in tasks.packet() if r["suite"]=="code"]
        extended = [extra.probes(r,extra.lists()) for r in original]
        votes = {}
        for i,mode in enumerate(MODES):
            group = {key:values[i*24:(i+1)*24] for key,values in arms.items()}
            votes[mode] = [tasks.prior.grade_code(rows,group) for rows in (cases[mode],extended)]
        save(VERDICTS,dict(first=stamp,votes=votes))
    sha = digest(VERDICTS) if grade else json.loads(REPORT.read_text())["verdicts"]
    evidence = json.loads(public_worker.verified(VERDICTS,sha))
    if evidence["first"]!=stamp or digest(PIN)!=stamp:
        raise ValueError("Changed first responses")
    result = {}
    for mode in MODES:
        groups = [list(r["id"] for r in cases[mode][i:i+4]) for i in range(0,24,4)]
        result[mode] = extra.summary(groups,*evidence["votes"][mode])
        print(mode,{k:r["both"] for k,r in result[mode].items()})
    record = dict(first=stamp,verdicts=sha,results=result)
    if grade:
        save(REPORT,record)
    if json.loads(REPORT.read_text())!=record:
        raise ValueError("Different wording recount")
    return record


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--collect",action="store_true")
    action.add_argument("--grade",action="store_true")
    args = parser.parse_args()
    if args.collect:
        read(True)
    else:
        assess(args.grade)
