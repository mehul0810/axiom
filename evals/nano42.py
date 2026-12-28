"""First responses, independent call probes and matched 4.1 replay."""
import argparse
from itertools import islice
from pathlib import Path
from evals import nano41 as prior, nano41_report
from model.nano42.runtime import Candidate,requested,p,ROOT,read,digest,FIT
from model.nano42.data import correct,examples

replay,h,train = prior.replay,prior.h,prior.train
OUTPUT = Path(__file__).with_suffix(".json")
FIRST = OUTPUT.with_name("nano42_first.json")


def routing():
    data = p.load()
    tok = p.Tokenizer()
    counts = {}
    for key in ("tasks","guard","article"):
        group = data[key]
        matched = [i for i,r in enumerate(group) if requested(tok.decode(r[2:list(r).index(p.ASSISTANT)]))]
        counts[key] = dict(total=len(group),adapted=matched)
    return counts


def benchmark(grade):
    pilot = Candidate()
    nano41_report.report(False)
    control = read(prior.OUTPUT)
    groups,_ = h.prior.repeat.original.packets()
    cases = [(name,c) for name in h.refs.OLD.PUBLIC for c in groups[name]]
    panel = replay.prior.nano38_controls.questions()[0][:80]
    code = replay.nano32_code_cases.held()
    replay.nano32_tasks.check_pairs(code)
    if h.public.digest(code)!=read(prior.CODE)["packet"]:
        raise ValueError("Changed coding tests")
    tests = list(islice(examples(True),64))
    meta = dict(model=pilot.verify(),files=p.files([FIT,prior.OUTPUT,prior.FIRST,Path(__file__),
                Path(replay.__file__),Path(prior.__file__)]),answers={},routing=routing())
    pairs = {}
    for name,rows,cap in (("public",[c for _,c in cases],384),("reading",panel,32),
                          ("code",code,h.CAP),("transfer",[dict(prompt=q) for q,*_ in tests],96)):
        if name=="transfer":
            old = prior.Pilot().collect("nano42_transfer",rows,cap)[0]
            meta["baseline_transfer"] = digest(prior.ROOT/"nano42_transfer.json")
        else:
            packet = h.verified(prior.ROOT/(name+".json"),read(prior.FIRST)["answers"][name])
            old = packet["replies"]
        answers,meta["answers"][name] = pilot.collect(name,rows,cap)
        info = read(ROOT/(name+".json"))["stamp"]
        if name!="transfer" and any(info[k]!=packet["stamp"][k] for k in ("packet","cap")):
            raise ValueError("Mismatched prompts")
        pairs[name] = old,answers
        print(name,len(answers),flush=True)
    if not FIRST.exists():
        train.save(FIRST,meta)
    if read(FIRST)!=meta:
        raise ValueError("Different first responses")
    if not grade:
        return
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    transfer = [[correct(r["answer"],name,values) for r,(_,_,name,values) in zip(a,tests,strict=True)]
                for a in pairs["transfer"]]
    public = [replay.grades(cases,a) for a in pairs["public"]]
    reading = [[r["answer"].strip()==q["expected"] for q,r in zip(panel,a,strict=True)]
               for a in pairs["reading"]]
    result = dict(first=digest(FIRST),changes={},formats=[])
    for name,rows,labels in (("scores",public,[c["suite"] for _,c in cases]),
                             ("skills",reading,[q["skill"] for q in panel])):
        if replay.categories(labels,rows[0])!=control[name]:
            raise ValueError("4.1 recount changed")
        result[name] = replay.categories(labels,rows[1])
    for answers in pairs["public"]:
        result["formats"].append(dict(prior.Counter(prior.shape(a["answer"]) for (_,q),a in
                                  zip(cases,answers,strict=True) if q["suite"]=="bfcl")))
    programs = [[],[]]
    for start in (0,24):
        tasks = code[start:start+24]
        arms = {i:a[start:start+24] for i,a in enumerate(pairs["code"])}
        outcomes = h.old.grade_code(tasks,arms)["decisions"]
        for i,flags in enumerate(programs):
            flags.extend(outcomes[i][c["id"]]=="passed" for c in tasks)
    for i,flags in enumerate(programs):
        counts = dict(specification=sum(flags[:24]),email=sum(flags[24:]),
                      both=sum(a and b for a,b in zip(flags[:24],flags[24:],strict=True)))
        if not i and counts!=control["programs"]:
            raise ValueError("4.1 program scores changed")
    result["programs"] = counts
    for label,flags in (("public",public),("reading",reading),("code",programs),("transfer",transfer)):
        result["changes"][label] = replay.compare(*flags)
    train.save(OUTPUT,result)
    print(result)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grade",action="store_true")
    benchmark(parser.parse_args().grade)
