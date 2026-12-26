"""Audit lesson mix and training cost on verified Nano rows without fitting weights."""
import argparse
from collections import Counter
import json
from random import Random

from model.nano.tokenizer import ASSISTANT, Tokenizer
from .encoding import encode_pairs


def schedule(lengths, *, batch, epochs, seed):
    """Yield (zero-based epoch, row indices), preserving seeded ties and partial batches."""
    if (type(batch) is not int or type(epochs) is not int or type(seed) is not int
            or batch < 1 or epochs < 1 or not lengths
            or any(type(n) is not int or n < 1 for n in lengths)):
        raise ValueError("Expected positive lengths, batch size and epochs, and an integer seed")
    rng = Random(seed)
    for epoch in range(epochs):
        indices = list(range(len(lengths)))
        rng.shuffle(indices)
        indices.sort(key=lengths.__getitem__)
        groups = [indices[i:i + batch] for i in range(0, len(indices), batch)]
        rng.shuffle(groups)
        for group in groups:
            yield epoch, group


def profile(rows, *, batch, epochs, seed):
    """Rows are (lesson group, prompt, answer). Target counts include one EOS per turn."""
    rows = list(rows)
    totals, lengths, seen = {}, [], set()
    turns = encode_pairs(Tokenizer(), ((q, a) for _, q, a in rows))
    for (group, prompt, answer), turn in zip(rows, turns, strict=True):
        if prompt in seen:
            raise ValueError("Repeated training prompt")
        seen.add(prompt)
        lengths.append(len(turn))
        counts = totals.setdefault(group, Counter())
        counts["rows"] += 1
        counts["positions"] += epochs * len(turn)
        counts["targets"] += epochs * (len(turn) - turn.tolist().index(ASSISTANT) - 1)
        counts["answer_tokens"] = counts["targets"] - epochs * counts["rows"]
    steps = padded = 0
    for _, group in schedule(lengths, batch=batch, epochs=epochs, seed=seed):
        steps += 1
        # The existing language mask rounds sequence width up to a multiple of 32.
        padded += len(group) * 32 * ((max(lengths[i] for i in group) + 31) // 32)
    return dict(steps=steps, epochs=epochs, padded_positions=padded, groups=totals,
                targets=sum(c["targets"] for c in totals.values()),
                positions=epochs * sum(lengths))


def comparison():
    from model.nano24 import train as old
    from model.nano25 import train as new

    before, after = old.verify(), new.verify()
    earlier, _ = old.prepare.read()
    later, _ = new.prepare.read()
    rows = [(kind, q, a) for kind, _, q, a, *_ in earlier["train"]]
    recent = [(kind, q, a) for kind in ("reading", "replay") for _, q, a in later[kind]]
    report = dict(units="Per fit. Rows count once. Positions, targets and answer tokens span all epochs. "
                        "Targets include one end marker per answer. Answer tokens exclude it.")
    for version, corpus, record, fits in (
            ("2.4", rows, before, [before]), ("2.5", recent, after, after["arms"].values())):
        spec = record["identity"]
        result = profile(corpus, batch=spec["batch"], epochs=spec["epochs"], seed=spec["seed"])
        if any(fit[k] != result[k] for fit in fits for k in ("steps", "targets")):
            raise ValueError("Training budget differs from the verified fit")
        report[version] = result
    report["reused_prompt_answer_pairs"] = len({(q, a) for _, q, a in rows} &
                                                {(q, a) for _, q, a in recent})
    return report


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(comparison(), indent=2))
