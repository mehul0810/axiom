"""Offline checks for the 1.9 update and inference boundaries."""
import json
import os
from pathlib import Path
from random import Random
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
from model.nano import __main__ as nano
from model.nano11.sources import digest,normal
from model.nano17.prepare import Exclusions
from model.nano19 import examples,prepare,requests,runtime,sequences,sequential_data as seq,train


class Nano19Tests(unittest.TestCase):
    def test_grounded_changes(self):
        for q,a in [
            ("Start at 8. Add 3, then double it. Answer only.","22"),
            ("Start with 12, halve it, subtract three, then triple the result.","9"),
            ("I start with 12. Multiply it by 4 and take away 9. What do you get?", "39"),
            ("Mae has 13 pens. She buys 2 pens and gives away 4. How many pens remain?", "11"),
            ("The cart holds 7 boxes. It gets 3 more, then loses 2. How many are left?", "8")]:
            self.assertEqual(requests.arithmetic(q),a,q)
        for text in ("Start with 8. Divide by 0. Subtract 5.",
                     "Start with 3. Multiply by 2. Exclude four.",
                     "Alex has 7 apples. He gets 3, then she buys 4. How many apples are left?",
                     "Start with 5, then divide by 4, then add 3.",
                     "Start with 1.5, then double it, then add 1.",
                     "Mae has 13 pens. She buys 2 cups and gives away 4. How many pens remain?",
                     "Mae has 13 pens. Jen buys 2 pens then loses 3. How many pens remain?",
                     "Start with 2. Add 3. What is the total? Add 4."):
            self.assertIsNone(requests.arithmetic(text),text)

    def test_paired_examples_and_exclusions(self):
        for factory in (seq.arithmetic,seq.links):
            rows = seq.pairs(factory,Exclusions(set()),7,64,False)
            blocked = Exclusions({normal(rows[0][0])})
            more = seq.pairs(factory,blocked,7,64,False)
            self.assertEqual(rows,seq.pairs(factory,Exclusions(set()),7,64,False))
            self.assertFalse(set(rows[:2])&set(more))
            for a,b in zip(more[::2],more[1::2],strict=True):
                self.assertNotEqual(a[1],b[1])
        self.assertEqual(len(prepare.calls(Exclusions(set()),Random(8),False,100)),100)

    def test_trusted_examples_only(self):
        tests = examples.probes(">>> measure(-4)\n4\nassert measure(3) == 3","measure")
        self.assertTrue(examples.consistent("absolute",tests))
        self.assertFalse(examples.consistent("cube",tests))
        for q in ("assert f(g()) == 3", "assert f(10**10) == 1","assert f(x.foo) == 1",
                  "assert f(4000) == 1","assert f('%s') == 'x'","assert f('a'*100) == 'x'"):
            with self.assertRaises(ValueError):
                examples.probes(q,"f")
        self.assertFalse(examples.consistent("even",[(("%s",),True)]))
        self.assertFalse(examples.consistent("remainder",[(("%d",4),"4")]))
        req = "Implement f(x) in Python.\nassert f('50%') == '50%'"
        self.assertEqual(examples.select({},req,"already correct"),(False,None))

    def test_no_lazy_assignment_or_reversed_operands(self):
        w = {"patterns":{}}
        for body in ("a=1//x\n    return a if x else 0","a=1//x; return a if x else 0",
                     "a=1//x\n    b=a if x else 0\n    return b","a=1//x\n    a=x+2\n    return a"):
            q = "def first(x):\n    "+body+"\ndef second(x): return x + 1\nWhich function returns 0 for 0?"
            self.assertIsNone(runtime.reading(w,q))
        before = "def left(x): return x-2\ndef right(x): return 2-x\n"
        for suffix in ("","?"):
            from unittest.mock import patch
            with patch.object(runtime.trace,"predict",return_value="left") as reader:
                self.assertIsNone(runtime.reading(w,before+"Which function subtracts its parameter from 2"+suffix))
                reader.assert_not_called()

    def test_preserve_user_intent(self):
        stub = 'def amount(n):\n    """Double it, then add one."""'
        for prefix in ("Write a short explanation, do not output code:", "Provide the equivalent in JavaScript:"):
            question = prefix+"\n"+stub
            self.assertEqual(requests.function_text(question),question)
            model = runtime.Decoder(Mock(),None,{}, {})
            self.assertEqual(model.decide(question),("fallback",None))
        self.assertEqual(requests.function_text("Complete this Python function:\n"+stub),stub)

    def test_limits_and_no_retry(self):
        tok = nano.Tokenizer()
        net = Mock()
        ids = nano.prompt_ids(tok,"A prompt",1)
        net.decide.return_value = "trace","long_function_name"
        self.assertEqual(runtime.generate_counted(None,net,tok,ids,1)[1:],(False,1,"trace"))
        net.decide.return_value = "fallback",None
        self.assertIsNone(runtime.generate_counted(None,net,tok,ids,1,changes=True))
        net.previous.decide.assert_not_called()

    def test_nested_calls_are_bounded(self):
        base = ("What will the following program print?\n"
                "def scale(x, y): return x * y\ndef dec(n): return n-1\n")
        self.assertEqual(requests.nested(base+"print(scale(dec(-2),4))"),"-12")
        self.assertEqual(requests.nested(base+"print(dec(scale(-2,4)))"),"-9")
        for call in ("print(scale(dec(2),foo()))","print(scale(3,4))","print(dec(scale(10,100001)))",
                     "print(dec(scale(2,3)),end='')","print(dec(scale(1,2)))\nprint(1)",
                     "print(dec(scale(1,2.0)))","print(dec(scale([1],4)))"):
            self.assertIsNone(requests.nested(base+call),call)
        self.assertIsNone(requests.nested(base.replace("def dec","@foo\ndef dec")+"print(dec(scale(1,2)))"))

        mixed = ("What does this code print?\ndef f(x): return x if x>1 else True\n"
                 "def g(y): return y\nprint(g(f(0)))")
        self.assertIsNone(requests.nested(mixed))

    def test_keep_signature_constraints(self):
        p = "Write a Python function with the signature def strips(nums): "
        q = p+"that removes duplicate entries, then sorts in descending order. Return a list."
        self.assertEqual(requests.function_text(q),
                         "def strips(nums) -> list: that deduplicate in order, then sort in descending order")
        self.assertEqual(requests.function_text(q.replace("nums):","nums) -> str:")),"")
        example = '\nassert strips("strips") == "strips"'
        self.assertTrue(requests.function_text(q+example).endswith(example))

    def test_pins(self):
        from evals import nano19_worker
        pin = json.loads(runtime.PIN.read_text())
        self.assertEqual(pin["worker"],digest(Path(nano19_worker.__file__)))
        for name,h in pin["package"]["code"].items():
            self.assertEqual(digest(runtime.HERE/name),h)
        self.assertEqual(train.sources(),pin["training"]["sources"])
        info = pin["training"]["training"]
        self.assertEqual(len(info["epochs"]),4)
        self.assertEqual(info["tensors"],80)
        from model.nano19 import recover
        initial = json.loads(recover.INITIAL.read_text())
        self.assertEqual(initial["training"],pin["training"])
        self.assertEqual(min(info["epochs"],key=lambda e:e["dev"]["loss"])["sha256"],
                         initial["package"]["files"][runtime.WEIGHTS])
        recovery = pin["recovery"]
        self.assertEqual(recovery["trial"],digest(recover.INITIAL))
        self.assertEqual(recovery["sources"]["nano19/recover.py"],digest(runtime.HERE/"recover.py"))
        self.assertEqual(recovery["data"]["groups"],recover.QUOTAS)
        self.assertEqual(len(recovery["training"]["epochs"]),2)
        self.assertEqual(min(recovery["training"]["epochs"],key=lambda e:e["dev"]["loss"])["sha256"],
                         pin["package"]["files"][runtime.WEIGHTS])

    @unittest.skipUnless(os.getenv("AXIOM_TEST_NANO_GPU")=="1","MLX and local weights required")
    def test_native_export(self):
        from axiom_resources import model_session
        import mlx.core as mx
        from mlx.utils import tree_flatten
        from model.nano.model import Decoder
        with model_session("benchmark",mode="eco"):
            net = runtime.load()
            old = Decoder("fp16")
            train.initialize(old)
            base = dict(tree_flatten(old.parameters()))
            prior = dict(tree_flatten(net.previous.language.parameters()))
            new = dict(tree_flatten(net.language.parameters()))
            self.assertEqual(base.keys(),new.keys())
            self.assertEqual(net.language.count(),65389057)
            for name,value in base.items():
                self.assertTrue(mx.array_equal(value,prior[name]).item(),name)
                self.assertFalse(mx.array_equal(value,new[name]).item(),name)
                self.assertTrue(mx.isfinite(new[name]).all().item(),name)
