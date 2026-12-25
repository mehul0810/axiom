"""Offline Nano data, checkpoint and prompt contracts."""
import hashlib
import json
from pathlib import Path
import os
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from model.nano import audit, data, train
from model.nano import __main__ as nano
from model.nano.tokenizer import ASSISTANT, BOS, EOS, USER, Tokenizer


class NanoTests(unittest.TestCase):
    def test_runtime_matches_native_65m(self):
        from evals.public_worker import CHECKPOINTS, PINS
        for name, sha in dict(PINS, **{"config.json": CHECKPOINTS["axiom65"][2]}).items():
            self.assertEqual(nano.digest(nano.HERE/name), sha)

    def test_special_ids_round_trip_and_bounds(self):
        tok = Tokenizer()
        q = '😀 <USER> <ASSISTANT> अ {"name":"Ada"}'
        ids = nano.prompt_ids(tok, q, 128)
        self.assertEqual(ids[:2], [BOS, USER])
        self.assertEqual(ids[-1], ASSISTANT)
        self.assertFalse({BOS, USER, ASSISTANT, EOS}.intersection(ids[2:-1]))
        self.assertEqual(tok.decode(ids[2:-1]), q)
        for text in ("   ", "very long "*2048):
            with self.assertRaises(ValueError):
                nano.prompt_ids(tok, text, 96)

    def test_weighting_resets_after_each_turn(self):
        tokens = [[BOS, USER, 44, ASSISTANT, 66, EOS, BOS, USER, 5, ASSISTANT, 2, 3, EOS, BOS]]
        np.testing.assert_array_equal(train.weights(np.array(tokens)),
                                      [[.25,.25,.25,1,1,0,.25,.25,.25,1,1,1,0]])

    def test_exclusion_handles_whitespace_and_case(self):
        index = bytes.fromhex(data.normalized("Which NUMBER?"))
        with patch.object(audit, "INDEX", hashlib.sha256(index).hexdigest()):
            audit.check(index, [dict(prompt="Another question")])
            with self.assertRaisesRegex(ValueError, "in corpus"):
                audit.check(index, [dict(prompt="  which\nnumber? ")])
            with self.assertRaisesRegex(ValueError, "index"):
                audit.check(b"", [])

    def test_bad_interpreter_reply_blocks_verification(self):
        with patch.object(data.subprocess, "run") as run:
            run.return_value.stdout = "0\n"
            with self.assertRaisesRegex(ValueError, "verification failed"):
                data.verify_code({"Python": {"print(4)": "4"}})

    def test_generated_families_are_deterministic(self):
        tok = Tokenizer()
        for task in ("story", "arithmetic", "trace", "write", "reading", "format", "json", "logic", "tool"):
            for difficult in (False, True):
                def pair():
                    checks = {k: {} for k in ("PHP", "JavaScript", "Python")}
                    return data.sample(random.Random(39), task, difficult, checks)
                q, a = pair()
                self.assertEqual((q, a), pair())
                self.assertLessEqual(len(tok.encode(q))+len(tok.encode(a))+4, data.WINDOW+1)
                if task in ("tool", "json"):
                    self.assertIsInstance(json.loads(a), dict)

    def test_verify_export_rejects_replacement_and_incomplete_steps(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            model = folder/"model.safetensors"
            model.write_bytes(b"test")
            files = {name: nano.digest(nano.HERE/name) for name in
                     ("config.json", "model.py", "tokenizer.py", "vocab.json")}
            meta = dict(spec=dict(files=files,total=10), step=10, params=65389057, sha256=nano.digest(model))
            path = folder/"meta.json"
            path.write_text(json.dumps(meta))
            self.assertEqual(nano.verify(folder), meta)
            path.write_text(json.dumps(dict(meta, step=9)))
            with self.assertRaises(ValueError):
                nano.verify(folder)
            path.write_text(json.dumps(meta))
            model.write_bytes(b"other")
            with self.assertRaises(ValueError):
                nano.verify(folder)

    def test_dev_turns_are_separate(self):
        tok = Tokenizer()
        row = [BOS, USER, *tok.encode("one"), ASSISTANT, *tok.encode("two"), EOS,
               BOS, USER, *tok.encode("three"), ASSISTANT, *tok.encode("four"), EOS, BOS]
        with patch.object(audit, "arrays", return_value={"dev": np.array([row])}):
            self.assertEqual(list(nano.dev_cases(tok)),
                             [(nano.prompt_ids(tok, "one", 96), "two"),
                              (nano.prompt_ids(tok, "three", 96), "four")])


class RecoveryTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("AXIOM_TEST_NANO_GPU") == "1",
                         "needs a free Apple GPU and verified Nano data")
    def test_corrupt_latest_save_replays_previous_update(self):
        from axiom_resources import model_session
        from model.nano import checkpoint
        from model.nano.engine import Engine
        import mlx.core as mx
        from mlx.utils import tree_flatten

        rows = audit.arrays(data.BASE/"data")["basic"]
        with model_session("training", mode="eco"), TemporaryDirectory() as tmp:
            folder = Path(tmp)
            engine = Engine()
            meta = dict(spec={"trial": 1}, params=engine.net.count(), validation=[1],
                        elapsed=0, pauses=0)
            for batch in (rows[:2], rows[2:4]):
                engine.step(batch, train.weights(batch), .0001)
                checkpoint.save(folder, engine, meta)
            (folder/"step-00000002.safetensors").write_bytes(b"interrupted")
            other = Engine()
            with self.assertRaisesRegex(ValueError, "differ"):
                checkpoint.restore(folder, other, {"trial": 2})
            restored = checkpoint.restore(folder, other, meta["spec"])
            self.assertEqual(restored["step"], 1)
            other.step(batch, train.weights(batch), .0001)
            for first, second in ((engine.net.parameters(), other.net.parameters()),
                                  (engine.opt.state, other.opt.state)):
                actual = dict(tree_flatten(second))
                for key, expected in tree_flatten(first):
                    self.assertTrue(mx.array_equal(expected, actual[key]).item(), key)
