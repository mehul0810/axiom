"""Real paired objective gradient check on a randomly initialized pilot. No optimizer."""
import math
import sys

from pilot import arguments
from plan import ROOT, SEED, verify_inputs
from dialogue import bridge_sample


def main():
    args = arguments()
    if args.train or args.resume:
        raise ValueError('This check never trains')
    sys.path.insert(0, str(ROOT/'model/pilots'))
    verify_inputs(args)
    sys.path.insert(0, str(args.runtime))
    import train24 as api
    from mlx.utils import tree_flatten

    gate = api.Governor(timeout=60, sample=bridge_sample(args.bridge))
    if not api.mains() or not gate.wait(lambda: False) or not gate.status().get('metal_available'):
        raise RuntimeError(f'Check requires AC and available Metal {gate.status()}')
    api.limits()
    mx = api.mx
    mx.set_default_device(mx.gpu)
    mx.random.seed(SEED)
    net = api.Decoder('fp16')
    row = api.read(args.sft/'train.jsonl')['paired'][0]
    x,w,p = api.paired_tensors(row)
    if not p.item() or not (w.sum(axis=1)>0).all().item():
        raise ValueError('Expected two active targets')
    def objective(net):
        return 32 * api.objective(net, x, w, p, .85)
    value, grads = api.nn.value_and_grad(net, objective)(net)
    leaves = tree_flatten(grads)
    norm = mx.sqrt(sum((g.astype(mx.float32)**2).sum() for _,g in leaves))/32
    loss = value.item()/32
    if not math.isfinite(loss + norm.item()) or norm.item() <= 0:
        raise ArithmeticError('Invalid paired objective or gradients')
    print(args.size, 'paired loss', loss, 'gradient tensors', len(leaves),
          'norm', norm.item(), 'peak MiB', mx.get_peak_memory()/2**20)


if __name__ == '__main__':
    main()
