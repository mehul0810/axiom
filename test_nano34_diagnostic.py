"""Post-fit attribution must not count proposals as correct real answers."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import numpy
except ImportError:
    numpy = None


@unittest.skipIf(numpy is None, "NumPy required for diagnostics")
class AttributionTests(unittest.TestCase):
    def setUp(self):
        from evals import nano34_recovery_diagnostic as diagnostic
        from model.nano.tokenizer import Tokenizer
        self.d = diagnostic
        self.tok = Tokenizer()

    def test_supported_layout_is_not_an_execution_result(self):
        target = "def f(): return 2"
        tokens = self.tok.encode(target) + [self.d.EOS]
        layout = {str(len(tokens)): [[token] for token in tokens]}
        net = SimpleNamespace(tok=self.tok, meta={"layout": layout}, predict=lambda ids: ())
        rows = [{"prompt": "Question", "expected": x} for x in (target, "def f(): return 3", "pass")]
        self.assertEqual(self.d.programs(net, rows), dict(
            total=3, reference_in_layout=1, proposed_program=0, proposed_reference=0))

    def test_declined_proposal_and_inconsistent_answer(self):
        net = SimpleNamespace(tok=self.tok, meta={"idf": {}}, weights={}, floor=.8, predict=lambda ids: ())
        rows = [{"prompt": "Who?", "expected": "Jaya"}]
        outputs = [{"answer": "Sam"}]
        with (patch.object(self.d.evidence, "candidates", return_value=(["Jaya"], [])),
              patch.object(self.d.evidence, "propose", return_value=("Jaya", .91))):
            self.assertEqual(self.d.words(net, rows, outputs), dict(
                total=1, available=1, proposed_correct=1, confident_correct=1,
                active=0, active_correct=0, correct=0))
            net.predict = lambda ids: tuple(self.tok.encode(" Jaya") + [self.d.EOS])
            with self.assertRaisesRegex(ValueError, "differs"):
                self.d.words(net, rows, outputs)
            with self.assertRaises(ValueError):
                self.d.words(net, rows, [])
