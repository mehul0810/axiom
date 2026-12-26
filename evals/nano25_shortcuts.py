"""Measure word-position shortcuts on synthetic training examples.

With --reader, refit only the small CPU span reader on curriculum splits.
No checkpoint, benchmark or private example is loaded or written.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from model.nano25 import passages


HERE = Path(passages.__file__).parent


def training_rows(*, verify_reader=False):
    pins = json.loads((HERE / "candidate.json").read_text())["files"]

    def checked(name):
        raw = (HERE / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != pins[name]:
            raise ValueError(f"Changed Nano 2.5 record {name}")
        return json.loads(raw)

    data = checked("fits.json")["data"]
    reader = checked("reader_fit.json")
    source = hashlib.sha256((HERE / "passages.py").read_bytes()).hexdigest()
    if (source != data["sources"]["model/nano25/passages.py"]
            or reader["data"] != data["sha256"] or data["screen"]["reading_filtered"] != 0):
        raise ValueError("Cannot reproduce the pinned reading curriculum")
    if verify_reader:
        actual = hashlib.sha256((HERE / "reader.py").read_bytes()).hexdigest()
        if actual != reader["source"] or actual != pins["reader.py"]:
            raise ValueError("Changed Nano 2.5 reader")
    rows = passages.training()
    if len(rows) != reader["rows"] or len(rows) != data["inventory"]["reading"]["rows"]:
        raise ValueError("Unexpected reading row count")
    return rows


def span(words, start, size):
    return " ".join(words[start:start + size]).strip("'\".,:!?;()")


def score(train, dev):
    """Memorize the modal word offset and width per literal question.

    Ties use first occurrence. Missing answers supply no training position.
    Unmatched questions and missing answers stay in the dev denominator.
    """
    positions = defaultdict(Counter)
    for _, prompt, answer in train:
        if answer == "unknown":
            continue
        _, text, question = prompt.split("\n\n")
        words, size = text.split(), len(answer.split())
        for start in range(len(words) - size + 1):
            if span(words, start, size) == answer:
                positions[question][start, size] += 1
                break
        else:
            raise ValueError("Training answer lacks a word position")

    matched = correct = 0
    for _, prompt, answer in dev:
        _, text, question = prompt.split("\n\n")
        if question in positions:
            matched += 1
            (start, size), _ = positions[question].most_common(1)[0]
            correct += span(text.split(), start, size) == answer
    return dict(train_rows=len(train), dev_rows=len(dev), matched_question_rows=matched,
                correct=correct)


def split(rows, *, fold=None):
    """Hold out the last five draws or two adjacent templates per genre."""
    # One draw produces two questions each for the original and swapped passages.
    train, dev = [], []
    for start in range(0, len(rows), 4):
        template, draw = divmod(start // 4, passages._DRAWS)
        held = draw >= 16 if fold is None else (template % 8) // 2 == fold
        (dev if held else train).extend(rows[start:start + 4])
    return train, dev


def reader_counts(dev, predictions):
    """Credit literal answers only. Report abstentions separately for each class."""
    answered = []
    missing = abstained_missing = abstained_answerable = 0
    for _, prompt, answer in dev:
        prediction = predictions[prompt]
        if answer == "unknown":
            missing += 1
            abstained_missing += prediction is None
            answered.append(None)
        else:
            abstained_answerable += prediction is None
            answered.append(prediction == answer)
    # Each consecutive pair asks two questions about the very same passage.
    pairs = [(a, b) for a, b in zip(answered[::2], answered[1::2], strict=True)
             if a is not None and b is not None]
    return dict(rows=len(dev), answerable=len(dev) - missing,
                exact=answered.count(True), answerable_abstentions=abstained_answerable,
                answerable_pairs=len(pairs), complete_pairs=sum(a and b for a, b in pairs),
                unknown=missing, unknown_abstentions=abstained_missing)


def reader_check(rows, draw_train, draw_dev):
    from model.nano25 import reader

    def refit(train, dev):
        params = reader.fit(train)
        return {q: reader.predict(params, q) for _, q, _ in dev}

    draw_predictions = refit(draw_train, draw_dev)
    # Control for the 48-row difference. Drop one complete draw from
    # each of the first two templates per genre, retaining every template.
    matched = [row for i, row in enumerate(draw_train)
               if not (i // 64 % 8 < 2 and i // 4 % 16 == 15)]
    matched_predictions = refit(matched, draw_dev)
    by_template = {}
    folds = []
    for fold in range(4):
        train, dev = split(rows, fold=fold)
        predictions = refit(train, dev)
        if by_template.keys() & predictions.keys():
            raise ValueError("Overlapping template folds")
        by_template.update(predictions)
        folds.append(dict(held_per_genre=[2 * fold + 1, 2 * fold + 2], train_rows=len(train),
                          train_unknown=sum(a == "unknown" for _, _, a in train),
                          **reader_counts(dev, predictions)))
    if len(by_template) != len(rows):
        raise ValueError("Incomplete template folds")
    # Compare both splits on the same 960 prompts to remove evaluation mix
    # as an explanation. Even at equal size the lesson mix differs.
    return dict(held_out_draws=dict(train_rows=len(draw_train),
                                    train_unknown=sum(a == "unknown" for _, _, a in draw_train),
                                    **reader_counts(draw_dev, draw_predictions)),
                size_matched_draws=dict(train_rows=len(matched),
                                        train_unknown=sum(a == "unknown" for _, _, a in matched),
                                        **reader_counts(draw_dev, matched_predictions)),
                template_folds=folds, pooled_templates=reader_counts(rows, by_template),
                templates_on_same_draws=reader_counts(draw_dev, by_template))


def diagnostic(*, reader=False):
    rows = training_rows(verify_reader=reader)
    draw_train, draw_dev = split(rows)
    template_train, template_dev = split(rows, fold=3)

    prompts = [prompt.split("\n\n") for _, prompt, _ in rows]
    result = dict(
        scope="Training corpus only. No language generator or installed model evaluated.",
        rows=len(rows), templates=sum(map(len, passages._GENRES.values())),
        distinct_instructions=len({p[0] for p in prompts}),
        distinct_passages=len({p[1] for p in prompts}),
        distinct_questions=len({p[2] for p in prompts}),
        distinct_answers=len({answer for _, _, answer in rows}),
        held_out_draws=dict(train="First 16 draws per template", dev="Last 5 draws per template",
                            **score(draw_train, draw_dev)),
        held_out_templates=dict(train="First 6 templates per genre", dev="Last 2 templates per genre",
                                **score(template_train, template_dev)),
    )
    if reader:
        result["reader"] = reader_check(rows, draw_train, draw_dev)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader", action="store_true",
                        help="Refit the 2.5 CPU span reader on training splits (requires NumPy)")
    print(json.dumps(diagnostic(reader=parser.parse_args().reader), indent=2))
