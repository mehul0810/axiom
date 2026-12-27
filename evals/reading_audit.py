"""Reconstruct every target and contrast from pinned sources on CPU, without fitting."""
from collections import Counter
import json

from evals import public
from model.nano.tokenizer import ASSISTANT, BOS, EOS, USER, Tokenizer
from model.nano11.sources import digest
from model.nano29 import prepare
from model.nano_lab import budget, reading_fit as fit, reading_pairs


def validate_batch(tok, groups, encoded):
    """Independently tokenize each prompt and answer and check all gathered labels."""
    if not groups or any(len(rows) != 4 for _, rows in groups):
        raise ValueError("Invalid contrast group")
    x, positions, targets, valid = reading_pairs.batch(encoded)
    expected = [row for _, rows in groups for row in rows]
    actual = [turn.tolist() for group in encoded for turn in group]
    for i, ((question, answer), turn) in enumerate(zip(expected, actual, strict=True)):
        prefix = [BOS, USER, *tok.encode(question), ASSISTANT]
        labels = [*tok.encode(answer), EOS]
        mask = valid[i].astype(bool)
        if (turn != prefix + labels or x[i, :len(turn)].tolist() != turn
                or positions[i, mask].tolist() != list(range(len(prefix)-1, len(turn)-1))
                or targets[i, mask].tolist() != labels or not (mask == valid[i]).all()):
            raise ValueError("Mismatched turn, role markers or next-token labels")
    return int(valid[::2].sum()), int(valid[1::2].sum())


def dependencies():
    # The fit manifest covers the batcher. Use the pre-existing 2.9 pins for
    # its transitive mask, tokenizer and model dependencies.
    earlier = json.loads((prepare.ROOT/"model/nano29/fit.json").read_text())
    pins = earlier["identity"]["files"]
    for run, paths in (("nano26_first", ("evals/nano20_language.py", "model/nano15/protection.py")),
                       ("nano29_first", ("evals/nano28_collect.py",))):
        prior = json.loads((prepare.ROOT/"evals"/(run+".json")).read_text())
        pins.update({p: prior["identity"]["files"][p] for p in paths})
    for path, sha in pins.items():
        if digest(prepare.ROOT/path) != sha:
            raise ValueError("Changed training or replay dependency " + path)


def audit():
    record = fit.verify()
    dependencies()
    turns = prepare.read()["train_language"]
    groups = list(reading_pairs.contrasts(turns))
    if public.digest(groups) != record["data"] or Counter(k for k, _ in groups) != record["groups"]:
        raise ValueError("Changed reading lessons")
    tok = Tokenizer()
    encoded = reading_pairs.encode(tok, groups)
    lengths = [max(map(len, group)) for group in encoded]
    schedule = list(budget.schedule(lengths, batch=fit.BATCH, epochs=1, seed=fit.SEED))
    if (public.digest(schedule) != record["schedule"]
            or sorted(i for _, ids in schedule for i in ids) != list(range(len(groups)))):
        raise ValueError("Changed schedule or incomplete pass")
    positives = foils = 0
    for _, ids in schedule:
        a, b = validate_batch(tok, [groups[i] for i in ids], [encoded[i] for i in ids])
        positives += a
        foils += b
    if (positives != foils or set(record["arms"]) != {"copy", "contrast"}
            or any(v["steps"] != len(schedule) or v["targets"] != positives
                   for v in record["arms"].values())):
        raise ValueError("Different training budgets")
    print(len(turns), "source turns,", len(groups), "pairs,", len(schedule), "updates per arm,",
          positives, "positive targets and", foils, "alternate targets verified")


if __name__ == "__main__":
    audit()
