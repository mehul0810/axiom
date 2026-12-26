"""Exercise uneven examples, partial masks, denied shapes and a real MLX update."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent/"src"))
from model.nano.tokenizer import ASSISTANT, BOS, USER, EOS
from model.nano16.language_data import masked
from model.nano22 import balance, balanced_data


def row(n, label=7):
    return np.array([BOS, USER, 12, ASSISTANT] + [label]*(n-1) + [EOS])


class Schedule(unittest.TestCase):
    def test_prediction_boundary_is_not_a_new_example(self):
        a, b = row(7), row(3)
        first, last = list(balance.distribute("test", [a,b], 2, 5))
        self.assertEqual([s.end-s.start for s in first+last], [5,2,3])
        self.assertIs(first[0].row, last[0].row)
        x, m = balance.arrays(first+last)
        self.assertTrue(np.array_equal(x[0], x[1]))
        self.assertEqual((m[0]+m[1]).tolist(), masked([a])[1][0].tolist())
        self.assertEqual(m[2].tolist(), masked([b])[1][0].tolist())
        self.assertEqual((x[:,1:][m == 1] == EOS).sum(), 2)

    def test_exact_allocation_every_step_no_padding_or_label_reuse(self):
        rows = {k: [row(16) for _ in range(n//16)] for k,n in balance.BUDGET.items()}
        plan = balance.updates(rows, 3)
        self.assertEqual(len(plan), 128)
        seen = set()
        for update in plan:
            counts = dict.fromkeys(rows, 0)
            for s in update:
                self.assertNotIn(id(s.row), seen)
                seen.add(id(s.row))
                counts[s.kind] += s.end-s.start
            self.assertEqual(counts, dict(instruction=256, program=576, earlier=384))
        self.assertEqual(len(seen), sum(map(len,rows.values())))
        rows["program"].pop()
        with self.assertRaises(ValueError):
            balance.updates(rows, 3)

    def test_runtime_rejects_a_loop_even_when_the_python_is_valid(self):
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            balanced_data.compatible([("sum","q","def f(xs):\n    n=0\n    for v in xs: n+=v\n    return n")],
                                     require_route=False)
        with self.assertRaisesRegex(ValueError, "recover"):
            balanced_data.compatible([("increment","q","def f(x):\n    return x+1")],require_route=True)

    @unittest.skipUnless(os.environ.get("AXIOM_TEST_BALANCE_MLX") == "1", "opt-in local MLX comparison")
    def test_multiple_microbatches_match_one_joint_loss(self):
        from axiom_resources import Planner, model_session
        with model_session("benchmark", planner=Planner("eco")):
            import mlx.core as mx
            import mlx.nn as nn
            import mlx.optimizers as optim
            from mlx.utils import tree_map
            from model.nano_lab import engine

            class Tiny(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.embed = nn.Embedding(260, 8)
                    self.dtype = mx.float32

                def hidden(self, tokens):
                    return self.embed(tokens), None

            mx.random.seed(24)
            net = Tiny()
            spans = [balance.Span(k, row(n//16,i+1), 3, 3+n//16)
                     for i,(k,n) in enumerate(balance.QUOTA.items()) for _ in range(16)]
            self.assertGreater(len(list(balance.batches(spans))), 1)
            x, m = masked([s.row for s in spans])
            idx, v = engine.selection(m)
            loss, g = nn.value_and_grad(net, engine.projected_loss)(net, mx.array(x), mx.array(idx), mx.array(v))
            g, _ = optim.clip_grad_norm(g, 1.)
            expected = tree_map(lambda a,b: a-0.1*b, net.parameters(), g)
            mx.eval(loss, expected)
            trainer = SimpleNamespace(net=net, opt=optim.SGD(learning_rate=0.1))
            value = balance.step(trainer, balance.gradients(net), spans, 0.1)
            self.assertAlmostEqual(value, loss.item(), places=5)
            self.assertTrue(mx.allclose(net.embed.weight, expected["embed"]["weight"], atol=1e-6).item())
            self.assertEqual(trainer.opt.step.item(), 1)
