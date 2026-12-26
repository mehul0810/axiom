"""Regression coverage for the Nano 1.8 training, routing and export boundaries."""
import json
import os
from pathlib import Path
from random import Random
import re
import tempfile
import unittest
from unittest.mock import Mock, patch

from model.nano import __main__ as nano
from model.nano11.sources import digest
from model.nano18 import lookup,lookup_data,prepare,runtime


class TestNano18(unittest.TestCase):
    def test_positions_and_reverse_lookup(self):
        for dev in (False,True):
            held = Mock()
            held.matches.return_value = False
            ranks = set()
            for question,answer in prepare.instructions(held,Random(123),128,dev):
                color = re.search(r"Who chose (\w+)\?",question)
                if color:
                    pairs = re.findall(r"(\w+) chose (\w+)\.",question)
                    ranks.add(pairs.index((answer,color[1])))
            self.assertTrue({0,1,2}<=ranks)

    def test_declaration_body_matters(self):
        held = Mock()
        held.matches.return_value = False
        with tempfile.TemporaryDirectory() as tmp:
            lookup_data.train(held,Path(tmp))
            weights = json.loads((Path(tmp)/"lookup.json").read_text())
        code = "\n".join(f"def f{i}(row): return row['vendor'].{op}()"
                         for i,op in enumerate(("lower","strip","upper")))
        for i,term in enumerate(("lowercase","trim","uppercase")):
            q = f"Which function handles the vendor with {term}?\n"
            self.assertEqual(lookup.predict(weights,q+code),f"f{i}")
        self.assertIsNone(lookup.predict(weights,code))

    def test_retention_and_denials(self):
        net = runtime.Decoder(Mock(),None,{"calls":{"bias":1.},"programs":{}})
        for prompt in ("What is the signature of collect(limit: int = 10)?",
                       "Do not call collect(limit: int = 10).",
                       "List the words in alphabetical order. tree, stone, art"):
            self.assertEqual(net.decide(prompt),("parent",None))
        with patch.object(net,"confident_definition",return_value=True):
            self.assertEqual(net.decide("Implement multiply(a,b) in Python."),("parent",None))

    def test_signature_calls_and_trailing_question(self):
        parent = Mock()
        parent.span.return_value = None
        net = runtime.Decoder(parent,None,{"lookup":[1.]*8,"calls":{"bias":1.}})
        q = "Given def next_id(start: int): ... write a Python call for 388."
        self.assertEqual(net.decide(q),("calls","next_id(start=388)"))
        code = "def alpha(n): return n + 5\ndef beta(n): return n * 5\n"
        self.assertEqual(net.decide(code+"Which function multiplies by five?"),("lookup","beta"))
        self.assertEqual(net.decide(code+"Which function adds five?"),("lookup","alpha"))

    def test_cap_and_unchanged_path(self):
        tok = nano.Tokenizer()
        net = Mock()
        ids = nano.prompt_ids(tok,"example",1)
        net.decide.return_value = "calls","photo.set(exposure=100)"
        self.assertEqual(runtime.generate_counted(None,net,tok,ids,1)[1:],(False,1,"calls"))
        net.decide.return_value = "parent",None
        self.assertIsNone(runtime.generate_counted(None,net,tok,ids,1,changes=True))

    def test_pins(self):
        from evals import nano18_worker
        pin = json.loads(runtime.PIN.read_text())
        for path,sha in pin["package"]["code"].items():
            self.assertEqual(digest(runtime.HERE/path),sha)
        self.assertEqual(digest(Path(nano18_worker.__file__)),pin["worker"])
        training = pin["training"]
        for path,sha in training["sources"].items():
            self.assertEqual(digest(runtime.HERE/path),sha)
        epochs = training["training"]["epochs"]
        self.assertEqual(min(epochs,key=lambda e:e["dev"]["loss"])["sha256"],
                         pin["package"]["files"]["1.8/"+runtime.HEAD])
        with patch.object(runtime,"identity",return_value={}):
            with self.assertRaises(ValueError):
                runtime.verify()

    @unittest.skipUnless(os.getenv("AXIOM_TEST_NANO_GPU")=="1","Native Nano weights and MLX required")
    def test_installed_tail_and_unchanged_parent(self):
        import mlx.core as mx
        from mlx.utils import tree_flatten
        from model.nano_lab.engine import EXPORT,PARENT_SHA
        from axiom_resources import model_session
        with model_session("benchmark",mode="eco"):
            net = runtime.load()
            self.assertEqual(digest(EXPORT/"model.safetensors"),PARENT_SHA)
            parent = mx.load(str(EXPORT/"model.safetensors"))
            old = dict(tree_flatten(net.parent.language.parameters()))
            new = dict(tree_flatten(net.language.parameters()))
            self.assertEqual(old.keys(),parent.keys())
            self.assertEqual(new.keys(),parent.keys())
            tail = mx.load(str(runtime.EXPORT/runtime.HEAD))
            for name,value in parent.items():
                self.assertTrue(mx.array_equal(old[name],value).item(),name)
                if name.startswith("layers."):
                    _,index,rest = name.split(".",2)
                    name_in_tail = f"layers.{int(index)+2-len(net.language.layers)}.{rest}"
                else:
                    name_in_tail = name
                expected = tail.pop(name_in_tail,value)
                self.assertTrue(mx.array_equal(new[name],expected).item(),name)
            self.assertFalse(tail)
