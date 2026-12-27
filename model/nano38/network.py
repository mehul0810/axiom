"""Expose the 3.1 causal decoder as one MLX module without double-counting shared layers."""
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from model.nano31 import runtime as base
from model.nano36.embedding import DenseLookup
from model.nano.model import VOCAB, WIDTH


class Language(nn.Module):
    def __init__(self, arm, decoder=None):
        super().__init__()
        if decoder is None:
            decoder = base.load()
        self.core = decoder.base.trunk
        self.output = decoder.base.tail.output
        self.correction = decoder.update
        self.arm = arm
        # The last two blocks and normalization are shared with the tail.
        if (decoder.base.tail.norm is not self.core.norm
                or not all(a is b for a,b in zip(self.core.layers[-2:], decoder.base.tail.layers, strict=True))):
            raise ValueError("Unshared tail")
        if arm == "full":
            table = DenseLookup(VOCAB, WIDTH)
            table.weight = self.core.embed.weight
            self.core.embed = table
            decoder.base.embed = table
            self.core.unfreeze()
            self.core.load_weights([(k,v.astype(mx.float32)) for k,v in tree_flatten(self.core.parameters())])
        elif arm == "last_two":
            self.core.freeze()
            for layer in self.core.layers[-2:]:
                layer.unfreeze()
        else:
            raise ValueError("Unrecognized training arm")
        # Keep the inference wrapper outside the MLX parameter tree.
        object.__setattr__(self, "_decode", decoder)
        if self.count() != {"last_two":18692739, "full":74986116}[arm]:
            raise ValueError(f"Unexpected trainable count {self.count()}")

    def count(self):
        return sum(v.size for _,v in tree_flatten(self.trainable_parameters()))

    def save(self, path):
        mx.save_safetensors(str(path),dict(tree_flatten(self.trainable_parameters())))

    def restore(self, path):
        params = mx.load(str(path))
        keys = dict(tree_flatten(self.trainable_parameters()))
        if set(keys)!=set(params) or any(v.shape!=keys[k].shape or v.dtype!=keys[k].dtype
                                         for k,v in params.items()):
            raise ValueError("Wrong checkpoint layout")
        self.load_weights(list(params.items()),strict=False)
        self.eval()
        mx.eval(self.parameters())
        return self._decode

    def probabilities(self, ids, y):
        """Compute the target mass directly, avoiding a vocabulary scatter in backward."""
        h,_ = self.core.hidden(ids)
        z, cache = self.output.features(h,ids)
        table = self.core.embed.weight.astype(h.dtype)
        # Use the tied table for inputs and outputs. Stop the additional
        # indexed lexical branch's gradient to avoid unordered scatter adds.
        new,score,updated = self.correction.features(z,ids,mx.stop_gradient(table))
        pos = mx.arange(ids.shape[1])[None,:]

        def target(head, states, memory):
            lm, copy = head.distributions(states,pos,memory,table)
            gen = mx.take_along_axis(lm,y[...,None],axis=-1)[...,0]
            return gen+(copy*(ids[:,None,:]==y[...,None])).sum(-1)

        gate = (mx.sigmoid(score)*mx.clip((score-4.)/4.,0.,1.))[...,0]
        first = target(self.output,z,cache)
        second = target(self.correction.output,new,updated[0])
        return first*(1.-gate)+second*gate

    def objective(self, tokens, weights):
        p = self.probabilities(tokens[:,:-1],tokens[:,1:])
        return -(mx.log(mx.maximum(p,1e-30))*weights).sum()/weights.sum()
