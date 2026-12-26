"""CPU-only Nano 2.9 vocabulary audit. No checkpoint or vocabulary is written."""
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import re

from tokenizers import Tokenizer as BPE, decoders, models, pre_tokenizers, trainers

from model.nano import tokenizer as nano
from model.nano11.sources import digest

REPORT = Path(__file__).resolve().parents[1] / "nano29/tokenizers.json"
RESERVED = (nano.BOS, nano.EOS, nano.USER, nano.ASSISTANT)
SIZES = (16_380, 32_764)
INTEGERS = range(1, 10_000)


def training_texts(data):
    """Keep each field independent, as in Nano's turn encoder. Omit task labels."""
    yield from data["prose"]
    for key in ("train_code", "train_language"):
        for _, prompt, answer in data[key]:
            yield prompt
            yield answer


class DigitTokenizer(nano.Tokenizer):
    """Use Nano's encode/decode contract with an in-memory, training-only BPE."""

    def __init__(self, data, size):
        self.bpe = BPE(models.BPE())
        byte = pre_tokenizers.ByteLevel
        self.bpe.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Digits(individual_digits=True), byte(add_prefix_space=False)])
        self.bpe.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(vocab_size=size, initial_alphabet=byte.alphabet(),
                                      show_progress=False)
        self.bpe.train_from_iterator(training_texts(data), trainer=trainer)
        end = self.bpe.get_vocab_size() + len(RESERVED)
        self.ids = [*range(nano.BOS), *range(nano.ASSISTANT + 1, end)]


def field_counts(tok, text):
    """Count non-whitespace spans crossed by multiple tokens in their original context."""
    offsets = tok.bpe.encode(text, add_special_tokens=False).offsets
    fields = split = i = 0
    for field in re.finditer(r"\S+", text):
        while offsets[i][1] <= field.start():
            i += 1
        fields += 1
        # Multiple byte tokens may share one character offset.
        split += i + 1 < len(offsets) and offsets[i + 1][0] < field.end()
    return fields, split


def measure(tok, rows):
    """Measure content only. Account for framing separately in window overflow."""
    lengths = []
    byte_count = fields = split = overflow = 0
    for row in rows:
        length = 0
        for text in row:
            ids = tok.encode(text)
            if not ids or tok.decode(ids) != text or not set(RESERVED).isdisjoint(ids):
                raise ValueError("Invalid round trip or reserved ID in payload")
            byte_count += len(text.encode("utf-8"))
            n, fragmented = field_counts(tok, text)
            fields += n
            split += fragmented
            length += len(ids)
        lengths.append(length)
        # BOS + EOS for prose, plus USER + ASSISTANT for prompt/answer pairs.
        overflow += length + 2 * len(row) > 256
    if not fields:
        raise ValueError("Empty development split")
    count = sum(lengths)
    return dict(examples=len(lengths), exact_round_trips=len(lengths), bytes=byte_count,
                tokens=count, bytes_per_token=byte_count/count, whitespace_fields=fields,
                split_fields=split, split_fraction=split/fields, max_tokens=max(lengths),
                over_256_with_framing=overflow)


def numbers(tok):
    """Count exact digit segmentation, including identity and order of the IDs."""
    digits = {str(i): tok.encode(str(i)) for i in range(10)}
    if any(len(ids) != 1 for ids in digits.values()):
        raise ValueError("Expected one token per isolated ASCII digit")
    exact = round_trips = tokens = 0
    for i in INTEGERS:
        text = str(i)
        ids = tok.encode(text)
        exact += ids == [digits[ch][0] for ch in text]
        round_trips += tok.decode(ids) == text
        tokens += len(ids)
    return dict(examples=len(INTEGERS), exact_round_trips=round_trips, one_per_digit=exact,
                tokens=tokens, tokens_per_number=tokens/len(INTEGERS))


def compare(data):
    results = {}
    for name, size in (("original", SIZES[0]), ("digits_16k", SIZES[0]), ("digits_32k", SIZES[1])):
        tok = nano.Tokenizer() if name == "original" else DigitTokenizer(data, size)
        # A trainer's vocab_size is an upper bound. Never pad exhausted merges
        # with invented tokens or fit on the development splits to fill the cap.
        actual = tok.bpe.get_vocab_size()
        expected = [i for i in range(actual + len(RESERVED)) if i not in RESERVED]
        if tok.ids != expected or not SIZES[0] <= actual <= size:
            raise ValueError(f"Unexpected {name} vocabulary size or role mapping")
        probe = numbers(tok)
        if (probe["exact_round_trips"] != len(INTEGERS)
                or (name != "original" and probe["one_per_digit"] != len(INTEGERS))):
            raise ValueError(f"Failed {name} numeric probe")
        results[name] = dict(
            requested_content_ids=size, content_ids=actual, unfilled_slots=size - actual,
            vocabulary_with_roles=actual + len(RESERVED),
            tokenizer_sha256=sha256(tok.bpe.to_str().encode()).hexdigest(),
            text_dev=measure(tok, ((text,) for text in data["text_dev"])),
            code_dev=measure(tok, ((q, a) for _, q, a in data["code_dev"])),
            numbers_1_to_9999=probe)
    return dict(arms=results, reserved_ids=list(RESERVED),
                training_rows_for_new_bpes={k: len(data[k]) for k in ("prose", "train_code", "train_language")},
                token_counts_exclude_roles=True, device="cpu", tokenizers=version("tokenizers"))


def main():
    from model.nano29 import prepare

    if REPORT.exists():
        raise FileExistsError(REPORT)

    def hashes():
        return {p.name: digest(p) for p in (Path(__file__), Path(prepare.__file__), prepare.PIN,
                                            Path(nano.__file__), nano.VOCAB)}

    stamp = hashes()
    report = compare(prepare.read())
    if hashes() != stamp:
        raise ValueError("Study inputs changed during comparison")
    payload = json.dumps(dict(files=stamp, **report), indent=2, allow_nan=False) + "\n"
    with REPORT.open("x") as out:
        out.write(payload)


if __name__ == "__main__":
    main()
