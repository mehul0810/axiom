"""Regression tests for bounded typed field learning without model checkpoints."""
from itertools import islice
from random import Random
import unittest

from model.nano13 import values as v
from model.nano16 import fields as f,field_data as data


def decode(text,roles,mode=f.OBJECT):
    return f._decode(mode,text,list(f._TOKEN.finditer(text)),roles)


class FieldTests(unittest.TestCase):
    def test_scalars(self):
        roles = [v.KEY,v.TEXT,v.KEY,v.NUMBER,v.KEY,v.TRUE,v.KEY,v.NULL]
        result = decode('code "003" temp -3.5 paid true other null',roles)
        self.assertEqual(result,'{"code":"003","temp":-3.5,"paid":true,"other":null}')

    def test_tool_name_is_data(self):
        result = decode('post_data job "parse this" open false',
                        [v.TOOL,v.KEY,v.TEXT,v.KEY,v.FALSE],f.CALL)
        self.assertEqual(result,'{"name":"post_data","arguments":{"job":"parse this","open":false}}')
        self.assertIsNone(decode("post_data k 7",[v.TOOL,v.KEY,v.NUMBER]))
        self.assertIsNone(decode("k 7",[v.KEY,v.NUMBER],f.CALL))

    def test_ambiguous_values(self):
        for value,role in [('null',v.TRUE),('true',v.FALSE),('17',v.TEXT),
                           ('"3"',v.NUMBER),('005',v.NUMBER),('NaN',v.NUMBER)]:
            with self.subTest(value=value,role=role):
                self.assertIsNone(decode("n "+value,[v.KEY,role]))
        self.assertIsNone(decode("n 7 n 8",[v.KEY,v.NUMBER]*2))
        self.assertIsNone(decode("n 7 8",[v.KEY,v.NUMBER,v.SKIP]))

    def test_incomplete_projections_abstain(self):
        weights = {"mode":{"bias":[0,9,0]}, "markers":["json"], "avoid":[],
                   "tokens":{"self place":[0,9,0,0,0,0,0,0],
                             "self north":[0,0,9,0,0,0,0,0]}}
        self.assertEqual(f.predict(weights,"JSON: place=North"),'{"place":"North"}')
        self.assertIsNone(f.predict(weights,"JSON: place=North Pier"))
        self.assertIsNone(f.predict(weights,"JSON: place=North. Omit place."))
        for tail in ("/Pier","@example.org","\nPier",". Do not include place.",". Only include state."):
            self.assertIsNone(f.predict(weights,"JSON: place=North"+tail))
        self.assertIsNone(f.predict(weights,"JSON: {outer:{place: North}}"))

    def test_numeric_fragments_defer(self):
        weights = {"mode":{"bias":[0,9,0]}, "markers":["json"], "avoid":[],
                   "tokens":{"self amt":[0,9,0,0,0,0,0,0],
                             "shape number":[0,0,0,9,0,0,0,0]}}
        self.assertEqual(f.predict(weights,"JSON: amt=3.2."),'{"amt":3.2}')
        for amount in (".7","1%","3.2e7"):
            self.assertIsNone(f.predict(weights,"JSON: amt="+amount))

    def test_verified_pairs(self):
        pair = next(data.fresh(Random(data.SEED)))
        self.assertNotEqual(pair[0][2],pair[1][2])
        for row in pair:
            self.assertIsNotNone(data.sample(row))
            self.assertIsNone(data.sample((*row[:2],'{}',row[3])))

    def test_training_replay_and_abstention(self):
        rows = [r for generator in (data.fresh, data.negatives)
                for pair in islice(generator(Random(177)),16) for r in pair]
        weights = data.train(rows)
        self.assertEqual(data.train(rows),weights)
        for query in ("h=3","JSON "*500,'JSON: h="unterminated'):
            self.assertIsNone(f.predict(weights,query))
        self.assertGreater(sum(f.predict(weights,r[1])==r[2] for r in rows[:32]),0)
