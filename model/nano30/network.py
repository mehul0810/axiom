"""One causal language model. Its attention can also emit tokens observed in the prompt."""
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from model.nano.model import Block, CONTEXT, WIDTH
from model.nano.tokenizer import ASSISTANT, BOS

DIM = 128
DEPTH = 2


def projection(layer, x):
    return x @ layer.weight.astype(x.dtype).T


class Output(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = Block()
        for layer in (self.block.out, self.block.down):
            layer.weight = mx.zeros_like(layer.weight)
        self.query = nn.Linear(WIDTH, DIM, bias=False)
        self.key = nn.Linear(WIDTH, DIM, bias=False)
        self.mix = nn.Linear(WIDTH, 1, bias=False)
        self.norm = nn.RMSNorm(WIDTH)
        self.bias = mx.array([-2.])

    def features(self, h, ids, past=None):
        z, kv = self.block(h, None if past is None else past[0])
        key = projection(self.key, h)
        if past is not None:
            key = mx.concatenate([past[1], key], axis=1)
            ids = mx.concatenate([past[2], ids], axis=1)
        return z, (kv, key, ids)

    def distributions(self, z, positions, memory, weight):
        """Use the same probabilities for gathered training labels and incremental decoding."""
        _, keys, ids = memory
        v = self.norm(z).astype(z.dtype)
        gate = mx.sigmoid(projection(self.mix, v).astype(mx.float32) + self.bias)
        logits = projection(self.query, v) @ keys.swapaxes(1, 2)
        lexical = (ids < BOS) | (ids > ASSISTANT)
        prompt = lexical & (mx.cumsum((ids == ASSISTANT).astype(mx.int32), axis=1) == 0)
        visible = prompt[:, None, :] & (mx.arange(ids.shape[1]) <= positions[..., None])
        attention = mx.softmax(mx.where(visible, logits.astype(mx.float32) * DIM**-.5, -1e9), axis=-1)
        # The first prefix positions have no visible lexical token. Their mass stays in the LM.
        copy = mx.where(visible, attention * gate, 0.)
        lm = mx.softmax((z @ weight.T).astype(mx.float32), axis=-1)
        return lm * mx.clip(1 - copy.sum(-1, keepdims=True), 0, 1), copy


class Tail(nn.Module):
    def __init__(self, trunk, update):
        super().__init__()
        self.layers = trunk.layers[-DEPTH:]
        self.norm = trunk.norm
        self.output = Output()
        self.norm.freeze()
        for layer in self.layers:
            if update:
                layer.load_weights([(k, v.astype(mx.float32)) for k, v in tree_flatten(layer.parameters())])
            else:
                layer.freeze()

    def __call__(self, x, ids, past=None):
        states = []
        for i, layer in enumerate(self.layers):
            x, state = layer(x, None if past is None else past[i])
            states.append(state)
        h = self.norm(x).astype(x.dtype)
        z, mem = self.output.features(h, ids, None if past is None else past[-1])
        return z, states + [mem]

    def predictions(self, x, ids, weight, positions, target):
        z, cache = self(x, ids)
        selected = z[mx.arange(len(ids))[:, None], positions]
        lm, att = self.output.distributions(selected, positions, cache[-1], weight)
        gen = mx.take_along_axis(lm, target[..., None], axis=-1)[..., 0]
        copy = (att * (ids[:, None, :] == target[..., None])).sum(-1)
        return -mx.log(mx.maximum(gen + copy, 1e-30))


class Decoder:
    """Split the unchanged first ten blocks from the two experimental blocks."""
    def __init__(self, trunk, update):
        self.trunk = trunk
        self.tail = Tail(trunk, update)
        self.embed, self.dtype = trunk.embed, trunk.dtype
        self.split = len(trunk.layers) - DEPTH
        self.update = update

    def prefix(self, ids, cache=None):
        t = ids.shape[1]
        offset = 0 if cache is None else cache[0][0].shape[2]
        if t < 1 or offset + t > CONTEXT:
            raise ValueError("Invalid Nano context length")
        states = []
        x = self.embed(ids).astype(self.dtype)
        for i, layer in enumerate(self.trunk.layers[:self.split]):
            x, kv = layer(x, None if cache is None else cache[i])
            states.append(kv)
            if i == len(self.trunk.layers)//2 - 1:
                x, memory = self.trunk.recall(x, None if cache is None else cache[self.split], offset)
        return x, states + [memory]

    def hidden(self, ids, cache=None, only_last=False):
        x, states = self.prefix(ids, cache)
        z, tail = self.tail(x, ids, None if cache is None else cache[len(states):])
        return (z[:, -1:] if only_last else z), states + tail

    def __call__(self, ids, cache=None, only_last=False):
        z, states = self.hidden(ids, cache, only_last)
        memory = states[-1]
        keys = memory[2]
        b, t = z.shape[:2]
        positions = mx.arange(keys.shape[1]-t, keys.shape[1])[None, :]
        lm, copy = self.tail.output.distributions(z, positions, memory, self.embed.weight.astype(self.dtype))
        # Scatter-add is essential when the same word occurs more than once.
        rows = mx.arange(b)[:, None, None]
        cols = mx.arange(t)[None, :, None]
        probs = lm.at[rows, cols, keys[:, None, :]].add(copy)
        return mx.log(mx.maximum(probs, 1e-30)), states

    def counts(self):
        added = sum(v.size for _, v in tree_flatten(self.tail.output.parameters()))
        trained = sum(v.size for _, v in tree_flatten(self.tail.trainable_parameters()))
        return dict(total=self.trunk.count()+added, trained=trained, added=added)

    def payload(self):
        return self.tail if self.update else self.tail.output
