"""CPU checks for supervised spans, rehearsal, checkpoint integrity and CLI errors."""
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from model.nano.tokenizer import ASSISTANT, EOS, Tokenizer
from model.nano32 import __main__ as cli, language, prepare, runtime, train


TURNS = [
    ("reading", "The courier carried a parcel to Glimmerdale yesterday. Where did the courier travel?",
     " Glimmerdale"),
    ("code", "Print the number 9.", "print(9)"),
    ("prior", "Calculate twice two.", "4"),
    ("extra", "Name an insect.", "bug"),
]


class Supervision(unittest.TestCase):
    def test_both_contrasts_balance_source_positions_within_each_domain_and_style(self):
        rows = language.training()
        forms = [re.compile(re.escape(form).replace(r"\{p\}", r"(?P<text>.+)")
                            .replace(r"\{q\}", r"(?P<question>.+)")) for form in language.FORMS]
        self.assertEqual((len(rows), len(forms)), (4608, 4))
        counts = Counter()
        for i in range(0, len(rows), 8):
            for j, pattern in enumerate(forms):
                before, after = rows[i+j], rows[i+j+4]
                left, right = (pattern.fullmatch(r[1]).groupdict() for r in (before, after))
                a, b = (r[2].strip() for r in (before, after))
                self.assertNotEqual(a, b)
                swapped = left["question"] == right["question"]
                if swapped:
                    expected = re.sub(r"\b(?:" + a + "|" + b + r")\b",
                                      lambda m: b if m[0] == a else a, left["text"])
                    self.assertEqual(right["text"], expected)
                else:
                    self.assertEqual(left["text"], right["text"])
                for item, answer in ((left, a), (right, b)):
                    intro, *facts = item["text"].split(". ")
                    self.assertEqual(len(facts), 4)
                    matches = [n for n, fact in enumerate(facts) if answer in fact.split()
                               or fact.endswith(" " + answer + ".")]
                    self.assertEqual(len(matches), 1)
                    counts[intro, j, swapped, matches[0]] += 1
        self.assertEqual(len(counts), len(language.DOMAINS) * 4 * 2 * 4)
        self.assertEqual(set(counts.values()), {12})

    def test_reading_uses_verified_answers_only(self):
        text = "Earlier in the day, Leslie visited the butcher and Ivan stopped at the bakery."
        pair = [("food", text+"\nWho visited the butcher?", "Leslie"),
                ("food", text+"\nWho visited the bakery?", "Ivan")]
        lessons = list(prepare.passages(pair))
        self.assertEqual(len(lessons), 8)
        for kind, prompt, answer in lessons:
            self.assertEqual(kind, "reading")
            self.assertEqual(answer, " Leslie" if "butcher?" in prompt else " Ivan")
        self.assertTrue(all(s >= 2 and active for _, _, s, active in prepare.encoded(lessons)))
        for question, answer in (("Ask Mary about Mary.", " Mary"), ("Ask Ben.", " Mary")):
            with self.assertRaisesRegex(ValueError, "source token span"):
                prepare.encoded([("evidence", question, answer)])

    def test_decode_every_live_label_and_exclude_rehearsal_answers(self):
        examples = prepare.encoded(TURNS)
        tokens = Tokenizer()
        symbols = train.alphabet(examples)
        self.assertEqual(symbols, sorted(set(tokens.encode("print(9)")) | {EOS}))
        ids, pos, labels, mask, learn = train.batch(examples, symbols)
        self.assertEqual(learn.tolist(), [1, 1, 0, 0])
        self.assertEqual(ids.shape[1] % 32, 0)
        self.assertEqual(labels.shape[1] % 8, 0)
        for i, (seq, start, source, active) in enumerate(examples):
            self.assertEqual(ids[i, start], ASSISTANT)
            self.assertEqual(ids[i, :len(seq)].tolist(), seq.tolist())
            self.assertFalse(ids[i, len(seq):].any())
            expected = tokens.encode(TURNS[i][2]) + [EOS] if active else []
            n = len(expected)
            self.assertEqual(len(seq), start + 1 + n)
            self.assertEqual(mask[i].tolist(), [1]*n + [0]*(mask.shape[1]-n))
            self.assertEqual(pos[i, :n].tolist(), list(range(start, start+n)))
            self.assertFalse(pos[i, n:].any() or labels[i, n:].any())
            for j, value in enumerate(expected):
                label = labels[i, j]
                if i == 0 and value != EOS:
                    self.assertGreater(n, 2)
                    self.assertEqual(label, len(symbols) + source + j)
                    self.assertLess(source + j, start)
                    self.assertEqual(ids[i, label - len(symbols)], value)
                else:
                    self.assertEqual(label, symbols.index(value))
        rehearsal = examples[2:]
        self.assertEqual(train.alphabet(rehearsal), [EOS])
        _, _, _, mask, learn = train.batch(rehearsal, [EOS])
        self.assertFalse(mask.any() or learn.any())

    def test_corrupt_source_target_and_rehearsal_are_rejected(self):
        examples = prepare.encoded(TURNS)
        symbols = train.alphabet(examples)
        seq, start, source, _ = examples[0]
        for offset in (source + 1, start, start + 1):
            with self.assertRaisesRegex(ValueError, "Incorrect source"):
                train.batch([(seq, start, offset, 1)], symbols)
        with self.assertRaisesRegex(ValueError, "end marker"):
            train.batch([(seq[:-1], start, source, 1)], symbols)
        with self.assertRaisesRegex(ValueError, "Rehearsal"):
            train.batch([(seq, start, -1, 0)], symbols)
        with self.assertRaisesRegex(ValueError, "Overlong"):
            prepare.encoded([("code", "Write code.", "word " * 300)])

    def test_prefix_and_cache_guards_reject_inconsistent_predictions(self):
        # A tiny CPU probability fixture isolates the checks from Metal and model weights.
        examples = prepare.encoded(TURNS)
        def decoder(x, cache=None, only_last=False):
            probs = np.full((len(x), 1 if only_last else x.shape[1], 2), .5)
            if fault == "future" and not only_last:
                probs[0, np.argmax(x[0] == ASSISTANT)] = [.25, .75]
            if fault == "cache" and cache is not None:
                probs[:, 0] = [.25, .75]
            return np.log(probs), True

        with patch.object(train.previous, "check", return_value="verified"):
            fault = None
            self.assertEqual(train.check(np, decoder, examples), "verified")
            for fault, message in (("future", "Future answer"), ("cache", "prefix cache")):
                with self.assertRaisesRegex(ValueError, message):
                    train.check(np, decoder, examples)


class Integrity(unittest.TestCase):
    def test_locked_budget_and_admission_reject_changes_before_encoding(self):
        admission = json.loads(prepare.PIN.read_text())
        self.assertEqual(admission["sources"], prepare.sources())
        self.assertEqual(admission["groups"], dict(evidence=4608, reading=3072, code=1728, prior=5120, extra=1024))
        self.assertEqual((prepare.SEED, train.BATCH, train.EPOCHS, train.RATE), (3201, 32, 8, .001))
        self.assertEqual(divmod(sum(admission["groups"].values()), train.BATCH), (486, 0))
        with patch.object(prepare, "rows", return_value=TURNS), patch.object(prepare, "encoded") as encode:
            with self.assertRaisesRegex(ValueError, "Training inputs changed"):
                prepare.training()
            encode.assert_not_called()

    def test_no_fit_overwrite_or_incomplete_seal(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.multiple(train, FIT=root/"fit", PIN=root/"fit.json"), \
                    patch.object(runtime, "PIN", root/"candidate.json"), \
                    patch.object(train, "identity", return_value={}) as stamp:
                train.FIT.mkdir()
                with self.assertRaises(FileExistsError):
                    train.main()
                stamp.assert_not_called()
                for steps in ([], [486*i for i in range(1, train.EPOCHS+1)]):
                    curve = [dict(steps=v-1) for v in steps]
                    train.PIN.write_text(json.dumps(dict(identity={}, curve=curve)))
                    with self.assertRaisesRegex(ValueError, "Incomplete"):
                        runtime.seal()
                    self.assertFalse(runtime.PIN.exists())

    def test_checkpoint_record_checksum_length_and_lineage_are_required(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            model, record = root/"model.safetensors", root/"record.json"
            model.write_bytes(b"sample")
            fit = dict(weights=runtime.digest(model), bytes=model.stat().st_size,
                       identity=dict(parent="base", trunk="trunk"))
            with patch.object(runtime, "MODEL", model), patch.multiple(train, FIT=root, PIN=root/"pin"), \
                    patch.object(runtime.parent, "verify", return_value=dict(weights="base", parent="trunk")):
                for bad in (dict(fit, weights="corrupt"), dict(fit, bytes=1),
                            dict(fit, identity=dict(parent="other", trunk="trunk")),
                            dict(fit, identity=dict(parent="base", trunk="other"))):
                    train.PIN.write_text(json.dumps(bad))
                    record.write_text(json.dumps(bad))
                    with self.assertRaisesRegex(ValueError, "Inconsistent"):
                        runtime.identity()
                train.PIN.write_text(json.dumps(fit))
                record.write_text(json.dumps(dict(fit, symbols=[42])))
                with self.assertRaisesRegex(ValueError, "Inconsistent"):
                    runtime.identity()

    def test_cli_never_loads_weights_for_invalid_requests_or_check(self):
        with patch.object(cli, "model_session") as session, patch.object(runtime, "load") as load:
            for args in ([], ["--ask", "  "], ["--ask", "x", "--max-tokens", "0"],
                         ["--ask", "x", "--max-tokens", "385"], ["--ask", "word " * 2100],
                         ["--ask", "x", "--check"]):
                with self.subTest(args=args[:1]), redirect_stderr(StringIO()):
                    with self.assertRaises(SystemExit) as err:
                        cli.main(args)
                    self.assertEqual(err.exception.code, 2)
            for error in (FileNotFoundError(), ValueError("Changed checkpoint")):
                with patch.object(runtime, "verify", side_effect=error), redirect_stderr(StringIO()):
                    with self.assertRaises(SystemExit) as err:
                        cli.main(["--check"])
                    self.assertEqual(err.exception.code, 2)
            with patch.object(runtime, "verify", return_value=dict(counts=dict(total=10), weights="test")), \
                    redirect_stdout(StringIO()) as out:
                cli.main(["--check"])
                self.assertIn("Nano 3.2 experiment 10 test", out.getvalue())
            session.assert_not_called()
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
