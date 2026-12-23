import tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
import mlx.core as mx
from checkpoint import save

class Net:
    def parameters(self): return {'w':mx.array([1.])}

class Optimizer:
    def __init__(self): self.state={'step':mx.array(1)}
    @property
    def step(self): return self.state['step']

class RecoveryTest(unittest.TestCase):
    def test_repeat_save_keeps_previous_checkpoint(self):
        e=SimpleNamespace(net=Net(),opt=Optimizer())
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            save(folder,e,{})
            e.opt.state['step']=mx.array(2)
            save(folder,e,{})
            save(folder,e,{})
            self.assertTrue((folder/'step-00000001.json').exists())
            self.assertTrue((folder/'step-00000002.json').exists())
            e.opt.state['step']=mx.array(3)
            save(folder,e,{})
            self.assertFalse((folder/'step-00000001.json').exists())
            self.assertTrue((folder/'step-00000002.json').exists())

if __name__=='__main__': unittest.main()
