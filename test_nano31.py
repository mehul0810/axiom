"""Offline regression tests for admission, retention and CLI safety."""
from collections import Counter, defaultdict
from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from model.nano.tokenizer import ASSISTANT, Tokenizer
from model.nano_lab.encoding import encode_pairs
from model.nano31 import __main__ as cli, lessons, runtime, prepare


class Admission(unittest.TestCase):
    def test_action_cannot_predict_the_source_slot(self):
        for split in (False, True):
            layouts = defaultdict(Counter)
            positions = Counter()
            for r in lessons.scenes(split):
                action = r["prompt"].splitlines()[2].split()[1]
                layouts[action][r["change"],r["position"]] += 1
                positions[r["change"],r["position"]] += 1
            self.assertEqual(len(layouts),8)
            self.assertEqual(len(positions),8)
            self.assertEqual(set(positions.values()),{6 if split else 192})
            for layouts_by_action in layouts.values():
                grouped = Counter()
                for (kind, pos), n in layouts_by_action.items():
                    grouped[pos] += n
                self.assertEqual(set(grouped),set(range(4)))
                self.assertEqual({k for k,i in layouts_by_action},{"facts","question"})
                if not split:
                    self.assertEqual(set(layouts_by_action.values()),{24})
                    self.assertEqual(len(layouts_by_action),8)
                else:
                    self.assertLessEqual(max(grouped.values()),2)

    def test_reserved_operations_and_short_answers(self):
        def signature(x):
            return tuple(sorted(x))
        train, test = (list(lessons.arithmetic(t)) for t in (False, True))
        self.assertEqual(len(train),1536)
        self.assertEqual(len(test),24)
        self.assertFalse({signature(t) for q,a,t in train} & {signature(t) for q,a,t in test})
        for block in (test[:12], test[12:]):
            self.assertEqual(len({a for _,a,_ in block}),12)
            self.assertEqual(sum(t[1]>0 for _,_,t in block),6)
            for q,a,t in block:
                self.assertEqual(int(a),sum(t))
                self.assertNotIn(int(a),map(abs,t))
        self.assertEqual(Counter((a>0,b>0) for _,_,(_,a,b) in test[12:]),
                         {(i,j):3 for i in (False,True) for j in (False,True)})

    def test_nonunique_or_missing_evidence_disallowed(self):
        examples = list(encode_pairs(Tokenizer(), [("Ask Mary about Alice.", " Mary"),
                                                    ("Ask Mary about Mary.", " Mary"),
                                                    ("Ask Ben.", " Mary")]))
        for i,seq in enumerate(examples):
            where = list(seq).index(ASSISTANT)
            if i:
                with self.assertRaises(ValueError):
                    lessons.span(seq,where)
            else:
                j = lessons.span(seq,where)
                target = seq[where+1:-1]
                self.assertEqual(list(seq[j:j+len(target)]),list(target))

    def test_source_and_held_manifests(self):
        packet = prepare.held()
        self.assertEqual([len(x) for x in packet],[80,48,48])
        with patch.object(prepare,"evaluation",return_value=packet[::-1]):
            with self.assertRaises(ValueError):
                prepare.held()
        with patch.object(prepare,"rows",return_value=[]):
            with self.assertRaises(ValueError):
                prepare.training()

    def test_invalid_cli_never_loads_or_calls_metal(self):
        for args in (["--ask","  "],["--ask","x","--max-tokens","385"]):
            with patch.object(cli,"model_session") as session, redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit) as error:
                    cli.main(args)
                self.assertEqual(error.exception.code,2)
                session.assert_not_called()

    def test_different_checkpoint_refused(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"model.safetensors"
            path.write_bytes(b"changed")
            record = dict(identity=dict(parent="parent",trunk="trunk"),weights="unmatched")
            fit = path.with_name("record.json")
            fit.write_text(json.dumps(record))
            with patch.object(runtime,"MODEL",path), patch.object(runtime.train,"FIT",path.parent), \
                    patch.object(runtime.train,"PIN",fit), patch.object(runtime.parent,"verify",
                    return_value=dict(weights="parent",parent="trunk")):
                with self.assertRaisesRegex(ValueError,"Inconsistent"):
                    runtime.identity()
