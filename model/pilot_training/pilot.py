"""Train an isolated matched scratch pilot. Read-only verification unless --train."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import re
import shutil
import signal
import time

from plan import ROOT, SEED, CONTEXT, WINDOW, prepare, verify_inputs
from dialogue import bridge_sample, evaluate, destination

GIB = 2**30


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('runtime', 'foundation', 'sft', 'bridge'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--size', choices=('65m', '156m'), required=True)
    parser.add_argument('--run', required=True)
    parser.add_argument('--pretrain-steps', type=int, default=16384)
    parser.add_argument('--sft-steps', type=int, default=2000)
    parser.add_argument('--smoke', action='store_true', help='Use eight pretraining and four supervised updates')
    parser.add_argument('--until', type=int, help='Checkpoint and stop after this global step')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--train', action='store_true')
    args = parser.parse_args(argv)
    if args.smoke:
        args.pretrain_steps, args.sft_steps = 8, 4
    if not (1 <= args.pretrain_steps <= 16384 and 1 <= args.sft_steps <= 2000):
        parser.error('Supported budgets are 1..16384 pretraining and 1..2000 supervised steps')
    total = args.pretrain_steps + args.sft_steps
    if args.until is None:
        args.until = total
    if not 1 <= args.until <= total:
        parser.error('Invalid stopping point')
    if args.runtime.is_symlink():
        parser.error('Expected a real runtime directory')
    args.runtime = args.runtime.resolve(strict=True)
    return args


def folder(root, name, resume):
    if not resume:
        return destination(root, name)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,47}', name):
        raise ValueError('Invalid run name')
    local = root/'local'
    target = local/name
    states = target/'states'
    if any(x.is_symlink() or not x.is_dir() for x in (local, target, states)):
        raise ValueError('Expected existing, unlinked pilot state directory')
    if (target/'foundation').exists() or (target/'foundation').is_symlink():
        raise ValueError('Completed runs cannot be resumed')
    if any(x.is_symlink() or not x.is_file() for x in (*target.iterdir(), *states.iterdir()) if x != states):
        raise ValueError('Unexpected or linked entry under run')
    if not (target/'spec.json').is_file() or not (target/'lock').is_file():
        raise ValueError('Incomplete pilot directory')
    return target


def sft_update(engine, api):
    from mlx.utils import tree_map
    mx = api.mx
    grad = api.nn.value_and_grad(engine.net, lambda m,x,w,p: api.objective(m,x,w,p,.85)*32)

    def update(x, w, paired):
        engine.opt.learning_rate = mx.array(5e-5, mx.float32)
        value, grads = grad(engine.net, x, w, paired)
        grads, norm = api.optim.clip_grad_norm(tree_map(lambda a: a/32, grads), 1.)
        engine.opt.update(engine.net, grads)
        return value/32, norm

    step = mx.compile(update, inputs=engine.state, outputs=engine.state)

    def apply(row):
        value, norm = step(*api.paired_tensors(row))
        mx.eval(value, norm, engine.net.parameters(), engine.opt.state)
        if not math.isfinite(value.item()+norm.item()):
            raise ArithmeticError('Non-finite supervised update')
        return value.item()
    return apply


class Pause(Exception):
    pass


def train(args, target, spec, arrays, rows, offsets, order):
    import engine
    import checkpoint
    import model
    import train24 as api
    import variant
    mx = api.mx
    if model.CONTEXT != CONTEXT or engine.Decoder is not model.Decoder or api.Decoder is not model.Decoder:
        raise ValueError('Unexpected decoder')
    verify_inputs(args)
    dev = api.read(args.sft/'dev.jsonl')
    api.read(args.sft/'train.jsonl')
    if args.smoke:
        dev = {k: v[:1] for k,v in dev.items() if k != 'paired'}
    stopped = False

    def stop(*_):
        nonlocal stopped
        stopped = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, stop)
    gate = api.Governor(timeout=60, sample=bridge_sample(args.bridge))
    next_check = 0.
    params = variant.parameter_count(args.size)

    def disk():
        if shutil.disk_usage(ROOT).free < 5*GIB+params*13:
            raise OSError('Insufficient space for another checkpoint and 5 GiB reserve')

    def ready():
        nonlocal next_check
        if not gate.wait(lambda: stopped or (target/'pause').exists()):
            raise Pause(str(gate.status()))
        if not gate.status().get('metal_available'):
            raise Pause('Metal unavailable')
        if time.monotonic() >= next_check:
            if not api.mains():
                raise Pause('AC power required')
            disk()
            next_check = time.monotonic()+1

    ready()
    engine.limits()
    mx.set_default_device(mx.gpu)
    e = engine.Engine(seed=SEED)
    if e.net.count() != params:
        raise ValueError('Unexpected parameter count')
    states = target/'states'
    if not args.resume:
        target.parent.mkdir(exist_ok=True, mode=0o700)
        destination(ROOT, args.run)
        target.mkdir(mode=0o700)
        states.mkdir()
        checkpoint.atomic_json(target/'spec.json', spec)
    lock = (target/'lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.resume:
        if json.loads((target/'spec.json').read_text()) != spec:
            raise ValueError('Run specification changed')
    if args.resume and any(states.iterdir()):
        meta = checkpoint.restore(states, e, spec)
    else:
        # No update can be recovered before the first snapshot. Restart from seed.
        meta = dict(spec=spec, step=0, params=params, validation=[], pretrain_seconds=0.,
                    sft_seconds=0., peak_mib=0., pauses=0)
    last = meta['step']
    previous_pauses = meta['pauses']
    total = len(offsets)+len(order)
    if last > args.until:
        raise ValueError('Requested stop precedes checkpoint')
    supervised = sft_update(e, api)

    def status(state):
        meta.update(step=last, elapsed=meta['pretrain_seconds']+meta['sft_seconds'],
                    peak_mib=max(meta['peak_mib'], mx.get_peak_memory()/2**20),
                    pauses=previous_pauses+gate.pauses)
        checkpoint.atomic_json(target/'progress.json', dict(meta, state=state))
        print(state, last, 'peak MiB', round(meta['peak_mib']), 'pretrain seconds',
              round(meta['pretrain_seconds'], 2), 'SFT seconds', round(meta['sft_seconds'], 2), flush=True)

    def persist():
        if meta['validation'] and getattr(e, 'last_good', -1) != last:
            disk()
            status('saving')
            checkpoint.save(states, e, meta)

    def validate():
        if any(r['step'] == last for r in meta['validation']):
            return
        e.net.eval()
        losses = []
        count = 2 if args.smoke else 16
        stream = arrays['dev']
        for i in range(count):
            ready()
            start = i*((len(stream)-1)//WINDOW-1)//(count-1)*WINDOW
            losses.append(model.loss(e.net, mx.array(stream[None,start:start+WINDOW+1])).item())
        if not all(map(math.isfinite, losses)):
            raise ArithmeticError('Nonfinite foundation validation')
        metrics = dict(step=last, foundation_nats=sum(losses)/count, foundation_targets=count*WINDOW,
                       supervised=evaluate(e.net, dev, ready, api))
        meta['validation'].append(metrics)
        print(json.dumps(metrics), flush=True)
        e.net.train()

    try:
        if last in (0, len(offsets), total):
            validate()
        for i in range(last, args.until):
            ready()
            tick = time.monotonic()
            if i < len(offsets):
                start = offsets[i]
                loss = e.step(arrays['train'][None,start:start+WINDOW+1], engine.rate(i,len(offsets)))
                meta['pretrain_seconds'] += time.monotonic()-tick
            else:
                loss = supervised(rows['train'][order[i-len(offsets)]])
                meta['sft_seconds'] += time.monotonic()-tick
            last = i+1
            meta['last_loss'] = loss
            if last % 100 == 0 or last == 1:
                status('training')
            if last in (len(offsets), total):
                validate()
            if last % 2000 == 0 or last in (len(offsets), args.until):
                persist()
        if last != total:
            status('paused')
            return 0
        ready()
        verify_inputs(args)
        ready()
        checkpoint.publish(target/'foundation', e, meta)
        status('complete')
        return 0
    except Pause as exc:
        print('Stopping at last complete step', exc, flush=True)
        persist()
        status('paused')
        return 2
    finally:
        lock.close()


def main():
    args = arguments()
    target = folder(ROOT, args.run, args.resume)
    plan = prepare(args)
    print(json.dumps(plan[0], sort_keys=True), flush=True)
    if not args.train:
        print('Verified inputs and planned samples only. No training.')
        return 0
    return train(args, target, *plan)


if __name__ == '__main__':
    raise SystemExit(main())
