"""Apply the original 3.4 acceptance plan unchanged to the recovery trial."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from evals import nano34_report as original, nano34_recovery_code_dev as dev
from evals import nano34_recovery_reading as reading, nano34_recovery_replay as history
from evals import nano34_recovery_tasks as tasks
from evals.nano34_recovery_tasks import BASE, KEY, MODELS, digest, save
from evals.nano34_report import files, load
from model.nano34 import prepare

PIN = Path(__file__).with_suffix(".json")


def dependencies():
    from evals import nano34_recovery_development as language
    from model.nano34 import recovery
    return language, recovery


def sources(language, recovery):
    return files([Path(__file__), Path(original.__file__), Path(original.prior.__file__),
                  Path(original.nano32_report.__file__), Path(dev.__file__), Path(reading.__file__),
                  prepare.PLAN, prepare.PIN, recovery.PLAN, recovery.PIN, tasks.PIN, tasks.REPORT,
                  reading.FIRST, reading.REPORT, history.PIN, history.REPORT, dev.PIN, dev.REPORT,
                  language.FIRST, language.REPORT])


def summary(words, exercises, past, development):
    """Remap the two-model and five-model scores only during the original calculation."""
    result = original.summary(*(dev.relabel(item) for item in (words, exercises, past, development)))
    return dev.restore(result)


def read(seal=False, recount=False):
    if seal and PIN.exists():
        raise FileExistsError(PIN)
    language, recovery = dependencies()
    stamp = sources(language, recovery)
    if seal or recount:
        with redirect_stdout(StringIO()):
            recovery.verify()
            prepare.training()
            language.run()
            dev.assess()
            reading.run()
            tasks.assess()
            history.assess()
    model = load(recovery.PIN)
    control, baseline = load(language.REPORT), load(language.FIRST)["identity"]
    words, exercises, past, development = map(load, (reading.REPORT, tasks.REPORT, history.REPORT, dev.REPORT))
    pairs = (words["models"], load(tasks.PIN)["identity"]["models"], load(dev.PIN)["identity"]["models"])
    replay = load(history.PIN)["identity"]
    if (control["first"] != digest(language.FIRST) or baseline["model"] != model["weights"]
            or baseline["parent"] != model["parent"] or set(control["scores"]) != set(dev.MODELS)
            or words["first"] != digest(reading.FIRST) or exercises["first"] != digest(tasks.PIN)
            or development["first"] != digest(dev.PIN)
            or past["files"][str(history.PIN.relative_to(prepare.ROOT))] != digest(history.PIN)
            or any(words[k] != v for k, v in load(reading.FIRST).items())
            or any(v["candidate"] != KEY or v["baseline"] != BASE for v in (exercises, past, replay))
            or any(set(pair) != set(names) for pair, names in zip(pairs, (MODELS, MODELS, dev.MODELS), strict=True))
            or any(pair[BASE]["weights"] != model["parent"] or pair[KEY]["weights"] != model["weights"]
                   or pair[KEY]["parent"] != model["parent"] for pair in pairs)
            or any(replay["model"][k] != model[k] for k in ("weights", "parent"))
            or sources(language, recovery) != stamp):
        raise ValueError("Mismatched recovery first responses or checkpoint")
    result = dict(files=stamp, candidate=KEY, weights=model["weights"], language_development=control["scores"],
                  **summary(words, exercises, past, development))
    if seal:
        save(PIN, result)
    if load(PIN) != result:
        raise ValueError("Changed recovery evidence")
    print("Local recount verified" if seal or recount else "Saved aggregate results")
    print("Model          Public/143 Exact/80 Pairs/40 Other/80 Both/80 Reason/60 Rank/80 No text/80 Spec/24 Email/24 Both/24")
    for key, row in result["matrix"].items():
        print(f"{key:<14}" + "".join(f"{n:>{w}}" for n, w in zip(
            row.values(), (11, 9, 9, 9, 8, 10, 8, 11, 8, 9, 8), strict=True)))
    for name, field in (("Primary free answer gain", "exact"), ("Ranking gain from passage", "passage")):
        print(name, "(pp)", result[field]["delta_pp"], "95% interval", result[field]["ci95_pp"])
    print("Development programs across all three instructions /32", result["code_development"]["complete"]["counts"])
    print("Development answers with and without evidence /384",
          {k: (v["correct"], v["without"]) for k, v in result["language_development"].items()})
    print("Repeated including public /743", result["repeated"])
    print("Prior losses by check", {k: n for k, n in result["lost"].items() if n})
    print("Eligible for separate review" if result["eligible"] else "Keep existing models. Failed checks",
          ", ".join(k for k, v in result["checks"].items() if not v))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--seal", action="store_true")
    action.add_argument("--recount", action="store_true")
    read(**vars(parser.parse_args()))
