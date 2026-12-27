"""Greedy Nano reading, followed by separate four-way probes under each token boundary."""
import json
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

from evals import nano34_reader as prior
from evals import nano34_reading as archive, nano35_blind as blind
from evals.nano34_reading import digest, public, public_worker, save, study
from model.nano.data import BASE as STORAGE
from model.nano26.prepare import files

worker = prior.worker
BASE, KEY = prior.KEY, "nano-3.5"
FRESH, PREVIOUS, PROMPTS = 160, 728, 80


def check(key, rows):
    ranked = FRESH + (PREVIOUS if key == KEY else 0)
    if (key not in (KEY, BASE) or len(rows) != ranked + (PROMPTS if key == KEY else 0)
            or any(set(row) != {"prompt", "control", "choices"} or len(row["choices"]) != 4
                   or sorted(set(row["choices"])) != row["choices"] for row in rows[:ranked])
            or any(set(row) != {"prompt"} for row in rows[ranked:])):
        raise ValueError("Expected only unlabeled reading prompts for the requested model")


def run(key, rows):
    check(key, rows)
    if key == BASE:
        from model.nano34 import runtime
    else:
        from model.nano35 import runtime
    planner = worker.Planner("eco")
    with worker.model_session("benchmark", planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7 * 1024**3)
        mx.set_cache_limit(512 * 1024**2)
        pin = runtime.verify()
        net = runtime.load()
        tok, cap = worker.nano.Tokenizer(), worker.CAP

        def forward(x):
            return net(x)[0]

        answers = []
        for i, row in enumerate(rows, 1):
            if planner(cap).check().max_tokens < cap:
                raise ValueError("Incomplete generation budget")
            prompt = worker.nano.prompt_ids(tok, row["prompt"], cap)
            answer, stopped, count = worker.nano.generate_counted(mx, net, tok, prompt, cap)
            out = dict(index=i, answer=answer, stopped=stopped, generation_tokens=count)
            if "choices" in row:
                control = worker.nano.prompt_ids(tok, row["control"], cap)
                for label, prefix in (("original", ""), ("spaced", " ")):
                    tokens = [tok.encode(prefix + word) for word in row["choices"]]
                    scores, ranks = worker.likelihood(mx, forward, prompt, tokens)
                    without, _ = worker.likelihood(mx, forward, control, tokens)
                    out[label] = dict(scores=scores, rank=ranks, control=without, lengths=list(map(len, tokens)))
            answers.append(out)
            if i % 40 == 0:
                print(key, i, "of", len(rows), file=sys.stderr, flush=True)
        if pin != runtime.verify():
            raise ValueError("Changed reading checkpoint")
        return dict(model=key, identity={k: pin[k] for k in ("weights", "parent")}, rows=answers)


# Keep the frozen controls independent of the candidate training manifest.
MODELS = (KEY, BASE, *worker.PEERS)
RUN = STORAGE / "experiment35" / "reading"
CONTROLS = Path(__file__).with_name("nano35_reading_controls.json")
ARCHIVE = "1c16208de822c1b0b9fc98bd82b358936ce260e4009bc3b58504c582d8566146"
HISTORY = (("primary34", 80, "primary34_original"),
           ("crossover34", 80, "crossover34_original"), *archive.HISTORY)


def historical_rows(groups):
    return [row for name, _, _ in HISTORY for row in groups[name]]


def check_rows(fresh, groups, prompts):
    archive.check_rows(fresh, groups, prompts)
    old = historical_rows(groups)
    if (len(old) != PREVIOUS or any(len(groups[name]) != n for name, n, _ in HISTORY)
            or len(set(prompts) | {r["prompt"] for r in fresh + old}) != len(prompts)+len(old)+len(fresh)
            or {r["passage"] for r in fresh}.intersection(r["passage"] for r in old)):
        raise ValueError("Incomplete or repeated reading prompts or passages")


def control_inputs():
    fresh = blind.rows()
    earlier, previous, prompts, stamp, _ = archive.inputs()
    groups = dict(primary34=earlier[:80], crossover34=earlier[80:], **previous)
    check_rows(fresh, groups, prompts)
    old = json.loads(public_worker.verified(archive.REPORT, ARCHIVE))
    first = json.loads(public_worker.verified(archive.FIRST, old["first"]))
    if (first["identity"] != stamp or first != {k: old[k] for k in ("identity", "runs", "models")}
            or first["models"][BASE] != {k: stamp[k] for k in ("weights", "parent")}
            or set(first["models"]) != set(archive.MODELS)):
        raise ValueError("Changed Nano 3.4 evidence")
    sources = [Path(__file__), Path(blind.__file__), Path(archive.__file__), Path(study.__file__),
               Path(worker.__file__), Path(public_worker.__file__), archive.FIRST, archive.REPORT]
    identity = dict(candidate=KEY, base=first["models"][BASE], files=files(sources),
                    peers={k:first["models"][k] for k in worker.PEERS}, cap=worker.CAP,
                    tasks=public.digest((fresh, groups, prompts)), context=2048, decoding="greedy")
    return fresh, groups, prompts, identity, old


def validate(key, arm, size, stamp):
    if key not in MODELS or key != arm["model"] or stamp["candidate"] != KEY:
        raise ValueError("Unexpected reading checkpoint")
    slot = {KEY: archive.KEY, BASE: archive.BASE}.get(key, key)
    archive.validate(slot, dict(arm, model=slot), size, dict(stamp, candidate=archive.KEY))


def collect_arm(key, rows, prompts, stamp, first):
    packet = study.unlabeled(rows) + [dict(prompt=q) for q in prompts]
    identity = dict(stamp=stamp, model=key, inputs=public.digest(packet))
    path = RUN / (key + ".json")
    if first is None and not path.exists():
        print("Collecting", key, len(packet), flush=True)
        if key in worker.PEERS:
            arm = study.invoke(key, packet)
        else:
            check(key, packet)
            proc = subprocess.run([sys.executable, "-IB", __file__, key], check=True,
                                  input=json.dumps(packet), text=True, stdout=subprocess.PIPE, timeout=2400)
            arm = json.loads(proc.stdout)
        validate(key, arm, len(packet), stamp)
        save(path, dict(identity=identity, arm=arm))
    sha = digest(path) if first is None else first["runs"][key]
    item = json.loads(public_worker.verified(path, sha))
    if item["identity"] != identity:
        raise ValueError("Changed reading packet")
    validate(key, item["arm"], len(packet), stamp)
    return sha, item["arm"]


def controls(fresh, stamp, collect=False):
    if collect:
        if CONTROLS.exists():
            raise FileExistsError(CONTROLS)
        RUN.mkdir(mode=0o700, parents=True, exist_ok=True)
    first = None if collect else json.loads(CONTROLS.read_text())
    runs, models, answers = {}, {}, {}
    for key in MODELS[1:]:
        runs[key], arm = collect_arm(key, fresh, [], stamp, first)
        models[key], answers[key] = arm["identity"], arm["rows"]
    seal = dict(identity=stamp, runs=runs, models=models)
    if collect:
        if control_inputs()[3] != stamp:
            raise ValueError("Changed controls during collection")
        save(CONTROLS, seal)
    if seal != json.loads(CONTROLS.read_text()):
        raise ValueError("Changed reading controls")
    return seal, answers


if __name__ == "__main__":
    json.dump(run(sys.argv[1], json.load(sys.stdin)), sys.stdout, allow_nan=False)
