import json
from unittest import TestCase
from unittest.mock import patch

from evals import nano25_recount as recount
from model.nano25 import extract


class Audit(TestCase):
    def test_same_explicit_direction_for_every_followup(self):
        from evals import nano25_format as repeat
        original = repeat.first.packet.cases()
        corrected = repeat.corrected()
        self.assertEqual(len(corrected),40)
        self.assertIn("only the exact answer",repeat.DIRECTION)
        for before,after in zip(original,corrected,strict=True):
            self.assertEqual(after,dict(before,prompt=before["prompt"]+"\n\n"+repeat.DIRECTION))

    def test_json_pair_comparison(self):
        record = dict(losses=1,lost_ids=[("older","old-9")],total=30)
        saved = json.loads(json.dumps(record))
        self.assertNotEqual(record,saved)
        recount.verify_history(record,saved)
        with self.assertRaises(ValueError):
            recount.verify_history(record,dict(saved,lost_ids=[["older","old-8"]]))
        with self.assertRaises(ValueError):
            recount.verify_history(record,dict(saved,total=31))
        with self.assertRaises(ValueError):
            recount.verify_history(dict(record,losses=2),saved)
        with self.assertRaises(ValueError):
            recount.verify_history(dict(record,lost_ids=[("old",1)]),saved)

    def test_preserve_abstention_and_reject_nonliteral(self):
        with patch.object(extract.reader,"predict",return_value=None):
            self.assertIsNone(extract.answer({},"No source"))
        with patch.object(extract.reader,"predict",return_value="outside"):
            with self.assertRaises(ValueError):
                extract.answer({},"No source")
        with patch.object(extract.reader,"predict",return_value="unknown"):
            with self.assertRaises(ValueError):
                extract.answer({},"Return unknown when absent.")
