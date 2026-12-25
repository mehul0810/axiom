"""Offline Axiom Reason training commands."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from tuning import comparison, datasets, plans, session


def dispatch(args):
    action = args.action
    if action == "prepare":
        name = args.dataset if args.dataset is not None else args.profile or datasets.DEFAULT
        return datasets.prepare(name, args.profile)
    if action == "validate":
        return datasets.validate(args.dataset)[1]
    if action == "start":
        return session.execute(args.run, dataset=args.dataset, steps=args.steps, pause_after=args.pause_after)
    if action == "resume":
        return session.execute(args.run, pause_after=args.pause_after)
    record = session.status(args.run)
    if action == "status":
        return record
    if record["status"] != "completed":
        raise ValueError("Complete training before evaluation.")
    cfg = record["config"]
    splits, manifest = datasets.validate(cfg["dataset"])
    if datasets.digest(datasets.serialize(manifest)) != cfg["dataset_sha256"]:
        raise ValueError("Dataset changed after training.")
    cases = datasets.cases(splits["holdout"])
    output = datasets.directory("runs", args.run) / "comparison.json"
    operation = comparison.evaluate if action == "evaluate" else comparison.compare
    return operation(args.run, cases, output, profile=cfg.get("profile"))


def main():
    parser = argparse.ArgumentParser(prog="axiom train", description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action, help_text in (
        ("prepare", "create an original local dataset"),
        ("validate", "verify all splits against their generators"),
        ("start", "train a new offline LoRA adapter"),
        ("status", "inspect the last saved update"),
        ("resume", "continue from the last saved update"),
        ("evaluate", "run the base and adapter on 200 held-out questions"),
        ("compare", "verify and summarize the saved comparison without inference"),
    ):
        cmd = commands.add_parser(action, help=help_text)
        if action == "prepare":
            cmd.add_argument("--profile", choices=[datasets.DEFAULT, plans.PROFILE])
            cmd.add_argument("--dataset", help="snapshot name (defaults to the selected profile)")
        if action in ("validate", "start"):
            cmd.add_argument("--dataset", default=datasets.DEFAULT, help="snapshot name (default: reason-v1)")
        if action not in ("prepare", "validate"):
            cmd.add_argument("--run", required=True)
        if action == "start":
            cmd.add_argument("--model", default=session.MODEL, choices=[session.MODEL])
            cmd.add_argument("--steps", required=True, type=int, help=f"total updates (1 to {session.MAX_STEPS})")
        if action in ("start", "resume"):
            cmd.add_argument("--pause-after", type=int, help="pause at this absolute update number")
    try:
        print(json.dumps(dispatch(parser.parse_args()), indent=2, allow_nan=False))
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
