"""Measure both fixed fits and the installed 2.0 decoder before public grading."""
from collections import Counter
import ast
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from axiom.tools.checks import run_isolated
from axiom_resources import Planner, model_session
from evals.nano12_controls import save
from model.nano import __main__ as nano
from model.nano11.sources import digest
from model.nano16 import language
from model.nano18.train import validation
from model.nano20 import corpus, pretrain, runtime as prior
from model.nano21 import apple, code_data, prepare, runtime, train

REPORT = Path(__file__).with_name("nano21_language.json")
CHECK = """
import ast, json
from pathlib import Path
name, params, tests = json.loads(Path('input.json').read_text())
tree = ast.parse(Path('solution.py').read_text())
if len(tree.body)!=1 or not isinstance(tree.body[0],ast.FunctionDef):
    raise ValueError("Expected single definition")
fn = tree.body[0]
a = fn.args
if (fn.name!=name or fn.decorator_list or a.vararg or a.kwarg or a.kwonlyargs or a.defaults or
        a.posonlyargs or [item.arg for item in a.args]!=params):
    raise ValueError("Wrong callable")
ns = {}
exec(compile(tree,'solution.py','exec'),ns)
print(json.dumps([ns[name](*args) for args in tests],allow_nan=False))
"""


def executed(source, ref, tests):
    """Run only in the same restricted interpreter as the existing coding tests."""
    fn = ast.parse(ref).body[0]
    inputs = [args for args,_ in tests]
    expected = [answer for _,answer in tests]
    if len(inputs)!=10 or len(source)>8192:
        return False
    with tempfile.TemporaryDirectory(prefix="nano21-diagnostic-") as tmp:
        root = Path(tmp)
        (root/"solution.py").write_text(source)
        (root/"input.json").write_text(json.dumps([fn.name,[a.arg for a in fn.args.args],inputs]))
        try:
            process = run_isolated([sys.executable,"-I","-S","-B","-c",CHECK],root,timeout=3)
        except subprocess.TimeoutExpired:
            return False
        except RuntimeError as exc:
            if "256 KiB of output" in str(exc):
                return False
            raise
        if process.returncode and "sandbox-exec:" in process.stdout:
            raise RuntimeError("Sandbox startup failed")
        return process.returncode==0 and process.stdout==json.dumps(expected)+"\n"


def development(dev):
    held = prepare.Filter(corpus.screen().exact | train.reserve().exact)
    _, pairs, checks = code_data.build(held)
    programs = [r[1:] for r in dev if r[0]=="program"]
    if programs!=[list(r) for r in pairs]:
        raise ValueError("Different Python validation split")
    tests = checks[-len(programs):]
    if [answer for answer,_ in tests]!=[a for _,a in programs]:
        raise ValueError("Misaligned checks")
    return {q:row[1] for (q,_),row in zip(programs,tests,strict=True)}


def earlier(dev,tok):
    records = []
    for k,q,a in dev:
        if k=="earlier":
            ids = nano.prompt_ids(tok,q,384)
            records.append((len(records),k,len(ids),ids+tok.encode(a)+[nano.EOS]))
    return sorted(records,key=lambda r:len(r[-1]))


def assess(mx,nn,net,dev,tok,probes,text,planner):
    from evals.nano20_language import measure
    summary = dict(prose=pretrain.measure(mx,net,text))
    for kind in ("earlier","program","instruction","tool","reasoning"):
        group = [row for row in dev if row[0]==kind]
        summary[kind] = validation(mx,nn,net,group,tok)
        if kind=="earlier":
            continue
        # First eight adjacent pairs, unchanged for each arm. Avoid selecting
        # from these answers. Exact text is deliberately strict for writing.
        hits = []
        for _,q,a in group[:16]:
            if len(hits)%8==0:
                planner.before_load()
            ids = nano.prompt_ids(tok,q,384)
            answer, stop, _ = nano.generate_counted(mx,net,tok,ids,384)
            hits.append(stop and (executed(answer,a,probes[q]) if kind=="program" else answer==a))
        summary[kind]["first"] = dict(correct=sum(hits), total=len(hits),
                                      pairs=sum(a and b for a,b in zip(hits[::2],hits[1::2],strict=True)))
    protected = measure(mx,net,earlier(dev,tok),planner)
    familiar = measure(mx,net,language.familiar(tok),planner)
    return summary, protected, familiar


def integrated(mx,dev,tok,probes,planner):
    """Compare the two installed paths on earlier skills and the same first pairs."""
    net = runtime.load()
    results = {}
    for kind in ("earlier","program","instruction","tool","reasoning"):
        group = [row for row in dev if row[0]==kind]
        if kind!="earlier":
            group = group[:16]
        before,after = set(),set()
        changed = 0
        for i,(_,q,a) in enumerate(group):
            if i%16==0:
                planner.before_load()
            ids = nano.prompt_ids(tok,q,384)
            route = net.decide(tok.decode(ids[2:-1]))[0]
            # A fallback is the previous decoder with identical inputs.
            if route=="fallback" and kind=="earlier":
                continue
            old,stop,*_ = prior.generate_counted(mx,net.previous,tok,ids,384)
            if stop and (executed(old,a,probes[q]) if kind=="program" else old==a):
                before.add(i)
            if route=="fallback":
                if i in before:
                    after.add(i)
                continue
            changed += 1
            new,stop,_,actual = runtime.generate_counted(mx,net,tok,ids,384)
            if actual!=route:
                raise ValueError("Inconsistent development route")
            if stop and (executed(new,a,probes[q]) if kind=="program" else new==a):
                after.add(i)
        metrics = language.delta(before,after)
        if kind=="earlier":
            del metrics["before"],metrics["after"]
        results[kind] = dict(total=len(group),rerouted=changed,**metrics)
    return results


def validation_split(pin):
    data,meta = prepare.read()
    if (meta!=pin["lessons"] or digest(prepare.DATA/"manifest.json")!=pin["arms"]["revised"]["data"]
            or Counter(row[0] for row in data["dev"])!=meta["validation"]):
        raise ValueError("Different held-out development split")
    return data["dev"]


def main():
    if REPORT.exists():
        raise FileExistsError(REPORT)
    pin = runtime.verify()
    dev = validation_split(pin)
    probes = development(dev)
    _,text,_ = corpus.load()
    previous = apple.verify_previous()
    paths = {"installed":(prior.EXPORT/runtime.WEIGHTS,previous["package"]["files"][runtime.WEIGHTS])}
    for arm in train.ARMS:
        paths[arm] = (train.RUN/arm/runtime.WEIGHTS,pin["arms"][arm]["stages"][-1]["sha256"])
    results, familiar, protected = {}, {}, {}
    planner = Planner("eco")
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        import mlx.nn as nn
        mx.set_default_device(mx.gpu)
        tok = nano.Tokenizer()
        for key, (file, sha) in paths.items():
            net = apple.language(file,sha,compact=False)
            results[key],protected[key],familiar[key] = assess(mx,nn,net,dev,tok,probes,text,planner)
            print(key,"familiar",len(familiar[key]),"protected",len(protected[key]),flush=True)
        compact = runtime.load(raw=True)
        from evals.nano20_language import measure
        if (measure(mx,compact.language,language.familiar(tok),planner)!=familiar["revised"]
                or measure(mx,compact.language,earlier(dev,tok),planner)!=protected["revised"]):
            raise ValueError("Precasting changed retention")
        routed = integrated(mx,dev,tok,probes,planner)
    baseline = json.loads(Path(__file__).with_name("nano20_language.json").read_text())
    if baseline["after"]!=len(familiar["installed"]) or runtime.verify()!=pin:
        raise ValueError("Different baseline or package")
    record = dict(weights=pin["weights"],source=digest(Path(__file__)),development=results,integrated=routed,
                  familiar_total=1792,protected_total=len(earlier(dev,tok)))
    for label in ("installed","control"):
        record["vs_"+label] = language.delta(familiar[label],familiar["revised"])
        record["vs_"+label+"_dev"] = language.delta(protected[label],protected["revised"])
    save(REPORT,record)


if __name__ == "__main__":
    main()
