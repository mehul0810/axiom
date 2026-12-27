"""Use a single matrix product for embedding gradients, including repeated words."""
import mlx.core as mx
import mlx.nn as nn


class DenseLookup(nn.Embedding):
    def __call__(self, ids):
        if not self.training:
            return super().__call__(ids)
        # Repeated indices in the ordinary gather backward can race on Metal.
        # Make the reduction a GEMM. Keep the training vocabulary bounded.
        table = self.weight
        flat = ids.reshape(-1, 1)
        indicators = (flat == mx.arange(table.shape[0])).astype(table.dtype)
        return (indicators @ table).reshape(*ids.shape, table.shape[1])
