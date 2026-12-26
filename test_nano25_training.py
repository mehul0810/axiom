import os
import unittest


class Budget(unittest.TestCase):
    def test_schedule(self):
        from model.nano25 import train
        rows = [list(range(3+i%4)) for i in range(139)]
        groups = list(train.batches(rows))
        self.assertEqual(groups,list(train.batches(rows)))
        for start in (0,5):
            self.assertEqual(sorted(i for g in groups[start:start+5] for i in g),list(range(139)))

    def test_selection(self):
        from model.nano25.train import choose
        def trial(lost,correct,loss):
            return dict(losses=lost,scale=1.,reading=dict(exact={"genre":correct},loss=loss))
        winner = trial(0,3,2.)
        self.assertEqual(choose([trial(1,7,1.),trial(0,2,1.),winner,trial(0,3,3.)]),winner)


@unittest.skipUnless(os.environ.get("AXIOM_TEST_NANO25_MLX")=="1","requires Apple GPU and verified Nano")
class Metal(unittest.TestCase):
    def test_update(self):
        from axiom_resources import Planner,model_session
        from model.nano21 import runtime as base
        from model.nano.tokenizer import Tokenizer
        from model.nano_lab.encoding import encode_pairs
        from model.nano16.language_data import masked
        with model_session("training",planner=Planner("eco")):
            import mlx.core as mx
            from mlx.utils import tree_flatten
            from model.nano25.network import Trainer,fold,objective
            mx.set_default_device(mx.gpu)
            prompt = "The satchel fell in the yard. Where did it fall?"
            x,m = masked(list(encode_pairs(Tokenizer(),[(prompt,"yard"),("Say hi.","hi")])))
            for arm in ("adapter","full"):
                trainer = Trainer(base.EXPORT/base.WEIGHTS,arm,2501)
                self.assertEqual(trainer.count,350208 if arm=="adapter" else 65389057)
                ref = dict(tree_flatten(trainer.teacher.parameters()))
                trainer.step(x,m,[False,True],.0001)
                before,_ = trainer.net(mx.array(x))
                if arm=="adapter":
                    fold(trainer.net)
                after,_ = trainer.net(mx.array(x))
                self.assertTrue(mx.array_equal(before,after).item())
                self.assertEqual(trainer.net.count(),65389057)
                new = dict(tree_flatten(trainer.net.parameters()))
                self.assertTrue(all(mx.array_equal(ref[k],v).item()
                                    for k,v in tree_flatten(trainer.teacher.parameters())))
                changes = {k for k,v in new.items() if not mx.array_equal(ref[k],v).item()}
                if arm=="adapter":
                    self.assertEqual(changes,{f"layers.{i}.{k}.weight"
                                            for i in range(6,12) for k in ("out","down")})
                else:
                    self.assertGreater(len(changes),60)
                del trainer
            # Masked filler has zero gradient. Only rehearsal should depend on teacher values.
            def measure(t,flag):
                return objective(mx.array([[2.,-2.],[1.,2.]]),mx.array(t),mx.array([0,0]),
                                 mx.array([1.,0.]),mx.array([flag,True])).item()
            a,b = [[2.,-2.],[0.,0.]],[[-2.,2.],[1.,1.]]
            self.assertEqual(measure(a,False),measure(b,False))
            self.assertGreater(measure(b,True),measure(a,True))
