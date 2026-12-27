"""Regression checks that run with the checked-in sources and no private weights."""
from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from evals import nano30_reading as reading, public
from model.nano.tokenizer import ASSISTANT, BOS, EOS, USER, Tokenizer
from model.nano11.sources import digest
from model.nano30 import __main__ as cli, measure, prepare, runtime, train
from model.nano_lab.encoding import encode_pairs


class Nano30(TestCase):
    def test_shifted_labels_round_trip_and_include_end(self):
        rows = [("Short?", " red"), ("Read this carefully.", "a long answer with several pieces")]
        tok = Tokenizer()
        seqs = list(encode_pairs(tok, rows))
        x, pos, target, valid = measure.batch(seqs)
        for i, (q,a) in enumerate(rows):
            prefix = [BOS, USER, *tok.encode(q), ASSISTANT]
            answer = [*tok.encode(a), EOS]
            n = len(answer)
            self.assertEqual(x[i,:len(prefix)].tolist(), prefix)
            self.assertEqual(target[i,:n].tolist(), answer)
            self.assertEqual(pos[i,:n].tolist(), list(range(len(prefix)-1, len(prefix)+n-1)))
            self.assertEqual(valid[i].sum(), n)
            self.assertFalse(valid[i,n:].any())
        seq = seqs[0]
        for invalid in (seq[1:], seq[:-1], np.append(seq, 3), np.insert(seq, 2, ASSISTANT),
                        np.array([BOS, USER, 3, ASSISTANT, EOS]), np.append(seq, [1]*2048)):
            with self.assertRaises(ValueError):
                measure.batch([invalid])

    def test_lesson_reframing_and_pair_order(self):
        text = "The tall chest holds a red scarf and the small box contains a blue ribbon."
        first, second = text+"\nWhat color is the scarf?", text+"\nWhat color is the ribbon?"
        rows = [("reading",first," red"), ("reading",second," blue")]*64
        seqs = measure.micro_sequences(Tokenizer(), rows)
        self.assertEqual(len(seqs), 256)
        answers = [Tokenizer().decode(s[s.tolist().index(ASSISTANT)+1:-1]) for s in seqs[:4]]
        self.assertEqual(answers, [" red"," blue"," blue"," red"])
        for invalid in (rows[:-1], [rows[0]]*128, [("x", first," white"),rows[1]]*64):
            with self.assertRaises(ValueError):
                measure.micro_sequences(Tokenizer(), invalid)

    def test_threshold_and_development_only_selection(self):
        def arm(trained, ranked=103, both=32, hits=1):
            return dict(curve=[dict(ranked=ranked,both=both)], counts=dict(trained=trained),
                        schedule=[1,2], development=dict(exact=[hits,10]))
        a = arm(10)
        self.assertTrue(train.qualifies(a))
        for weaker in (arm(20, ranked=102, hits=10), arm(20, both=31, hits=10), arm(20)):
            self.assertEqual(train.select(dict(frozen=a, last_two=weaker)), "frozen")
        self.assertEqual(train.select(dict(frozen=a,last_two=arm(20,hits=2))), "last_two")
        for incomplete in (dict(frozen=a), dict(frozen=a,last_two=dict(a,schedule=[1]))):
            with self.assertRaises(ValueError):
                train.select(incomplete)

    def test_all_frozen_inputs_and_assessment_split(self):
        pin = json.loads(prepare.PIN.read_text())
        self.assertEqual(pin["sources"], prepare.sources())
        blind, tasks = prepare.held()
        self.assertEqual(public.digest([blind,tasks]), pin["held"])
        self.assertEqual(len(blind), 80)
        self.assertEqual(len(tasks), 48)
        self.assertEqual(pin["checks"]["checks"], 2800)
        prompts = reading.study.unlabeled(blind)
        self.assertTrue(all(set(r)=={"prompt","control","choices"} for r in prompts))
        self.assertTrue(all(len(r["choices"]) == 4 for r in prompts))
        fit = json.loads(runtime.FIT.read_text())
        a, b = (fit["arms"][k] for k in train.ARMS)
        self.assertEqual(a["initial"], b["initial"])
        self.assertEqual(a["counts"]["total"], b["counts"]["total"])
        self.assertLess(a["counts"]["trained"], b["counts"]["trained"])
        self.assertEqual(train.select(fit["arms"]), fit["selected"])
        for path, sha in fit["identity"]["files"].items():
            self.assertEqual(digest(prepare.ROOT/path),sha,path)

    def test_nonmatching_checkpoint_refused(self):
        pin = json.loads(runtime.PIN.read_text())
        self.assertEqual(pin["files"]["model/nano30/fit.json"],digest(runtime.FIT))
        with TemporaryDirectory() as tmp, patch.object(runtime,"MODEL",Path(tmp)/"delta"), \
                patch.object(runtime,"TRUNK",Path(tmp)/"trunk"):
            (Path(tmp)/"record.json").write_bytes(runtime.FIT.read_bytes())
            runtime.TRUNK.write_bytes(b"wrong trunk")
            runtime.MODEL.write_bytes(b"wrong delta")
            with self.assertRaisesRegex(ValueError, "checkpoint mismatch"):
                runtime.verify()
        with patch.object(runtime, "identity", return_value=dict(pin, selected="other")):
            with self.assertRaises(ValueError):
                runtime.verify()

    def test_reading_boundaries_use_same_free_answer_and_refuse_reordering(self):
        row = dict(answer="example",original=dict(scores=[-2]),spaced=dict(scores=[-1]))
        self.assertEqual(reading.flatten([row], "original"), [dict(answer="example", scores=[-2])])
        self.assertEqual(reading.flatten([row], "spaced"), [dict(answer="example", scores=[-1])])
        info = dict(parent="p",weights="w")
        arm = dict(identity=info,model=reading.KEY,rows=[dict(index=1),dict(index=2)])
        with patch.object(runtime, "verify", return_value=info):
            reading.validate(reading.KEY,arm,2)
            for bad in [dict(arm,rows=arm["rows"][::-1]),dict(arm,model=reading.BASE),
                        dict(arm,identity=dict(info,weights="other"))]:
                with self.assertRaises(ValueError):
                    reading.validate(reading.KEY,bad,2)
        with self.assertRaises(ValueError):
            reading.reader.run(reading.KEY,[dict(prompt="p", control="c", expected="a", choices=list("abcd"))])

    def test_invalid_cli_stops_before_loading(self):
        with patch.object(runtime, "load") as load:
            for argv in ([], ["--ask", " "], ["--check","--ask","hello"], ["--check","--max-tokens","385"]):
                with self.assertRaises(SystemExit) as error, redirect_stderr(StringIO()):
                    cli.main(argv)
                self.assertEqual(error.exception.code,2)
            load.assert_not_called()
