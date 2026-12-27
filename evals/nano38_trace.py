"""Count answers constrained by the unchanged encoder. Never substitute a prediction."""
from collections import Counter
from pathlib import Path
from axiom_resources import Planner, model_session
from evals import nano38_controls as controls, nano38_reading as reading
from evals.nano38_history import BASE, KEY, digest, files, save, verified
from evals.nano35_report import load
from evals.nano37_trace import generate
from model.nano38 import runtime

REPORT = Path(__file__).with_suffix(".json")


def stamp():
    root = runtime.prepare.ROOT
    return files([Path(__file__),reading.FIRST,reading.REPORT,controls.PIN,runtime.PIN,
                  root/"evals/nano37_trace.py",root/"model/nano37/decoder.py",root/"model/nano35/decoder.py"])


def compare(items):
    locked = Counter()
    for used,answer,previous,direct,expected in items:
        if used and answer!=previous:
            raise ValueError("Different frozen encoder output")
        if not used and answer!=direct:
            raise ValueError("Different base output")
        locked["total"] += int(used)
        locked["right"] += int(used and answer.strip()==expected)
        locked["overruled_correct"] += int(used and direct.strip()==expected!=answer.strip())
        locked["rescued"] += int(used and direct.strip()!=expected==answer.strip())
    locked["ceiling"] = len(items)-locked["total"]+locked["right"]
    return dict(locked)


def collect():
    if REPORT.exists():
        raise FileExistsError(REPORT)
    initial = stamp()
    pin = load(reading.FIRST)
    if (digest(reading.FIRST)!=load(reading.REPORT)["first"] or
            pin["models"][KEY]["weights"]!=runtime.verify()["weights"]):
        raise ValueError("Changed answers")
    def first(name,sha):
        return verified(controls.RUN/(name+".json"),sha)["output"]["rows"][:160]
    prior = first("fresh-"+BASE,pin["controls"][BASE])
    current = first("reading-"+KEY,pin["runs"]["reading"])
    raw = first("fresh-"+reading.RAW[1],pin["runs"]["unassisted"])
    planner = Planner("eco")
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        from model.nano import __main__ as nano
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7*1024**3)
        mx.set_cache_limit(512*1024**2)
        net = runtime.load()
        items = []
        for question,old,new,direct in zip(controls.questions()[0],prior,current,raw,strict=True):
            if planner(32).check().max_tokens<32:
                raise ValueError("Insufficient generation budget")
            ids = nano.prompt_ids(net.tok,question["prompt"],32)
            items.append((generate(mx,net,ids,new),new["answer"],old["answer"],direct["answer"],question["expected"]))
    result = dict(files=initial,fresh=compare(items[:80]),crossover=compare(items[80:]))
    if len(items)!=160 or initial!=stamp():
        raise ValueError("Changed trace")
    save(REPORT,result)


def read(words):
    trace = load(REPORT)
    if trace["files"]!=stamp():
        raise ValueError("Changed trace inputs")
    for key in ("fresh","crossover"):
        r = trace[key]
        m = words[key]["results"][KEY]["exact"]["correct"]
        n = words["unassisted"][key]["results"][reading.RAW[1]]["exact"]["correct"]
        if (not 0<=r["rescued"]<=r["right"]<=r["total"]<=80
                or not 0<=r["overruled_correct"]<=r["total"]-r["right"]
                or not r["right"]<=m<=r["ceiling"] or r["ceiling"]!=80-r["total"]+r["right"]
                or m-n != r["rescued"]-r["overruled_correct"]):
            raise ValueError("Inconsistent proposal counts")
    return trace


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect",action="store_true")
    if parser.parse_args().collect:
        collect()
    trace = read(load(reading.REPORT))
    print(trace["fresh"],trace["crossover"])
