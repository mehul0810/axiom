"""CPU-only verification and deterministic sample planning for both pilot sizes."""
import hashlib
import json
from pathlib import Path
import random
import sys
import unicodedata

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'model/experiment'))
from dialogue import BRIDGE, digest, verify

MANIFEST = 'c99035cdf960b1223621f77dbbb7d68dee8221914d851907c3a480a207315161'
SFT = 'c71eccab50337f1a7769450dcadf26f60e7c1f444281f0988f8e19b4fccb39aa'
SEED = 2701
WINDOW = 512
CONTEXT = 2048
USER, ASSISTANT = 258, 259


def verify_inputs(args):
    import variant
    variant.verify(args.runtime, args.size)
    pins = variant.hashes(args.size)
    for name in pins:
        module = sys.modules.get(name[:-3]) if name.endswith('.py') else None
        if module and Path(module.__file__).resolve() != args.runtime / name:
            raise ValueError('Start a fresh process per pilot variant')
    verify(args.bridge, BRIDGE)
    manifest = ROOT.parent / 'axiom17/data17.json'
    verify(manifest, MANIFEST)
    verify(args.sft / 'manifest.json', SFT)
    data = json.loads(manifest.read_text())
    sft = json.loads((args.sft / 'manifest.json').read_text())
    if not pins['vocab.json'] == data['vocab_sha256'] == sft['vocabulary_sha256']:
        raise ValueError('Incompatible vocabulary')
    for split in ('train', 'dev'):
        verify(args.foundation / (split + '.npy'), data[split]['sha256'])
        verify(args.foundation / (split + '.docs'), data[split]['index_sha256'])
        verify(args.sft / (split + '.jsonl'), sft[split]['sha256'])
    return pins, data, sft


def normalized(ids, tokenizer):
    return ' '.join(unicodedata.normalize('NFKC', tokenizer.decode(ids)).casefold().split())


def blocked(ids, source, held, questions, tokenizer):
    if source in held:
        return True
    for i in np.flatnonzero(ids == USER):
        ends = np.flatnonzero(ids[i+1:] == ASSISTANT)
        if not len(ends):
            raise ValueError('Broken role boundaries')
        if normalized(ids[i+1:i+1+ends[0]], tokenizer) in questions:
            return True
    return False


def chunks(stream, docs, count, dev, tokenizer):
    """Reject an entire input+target window for any overlap, including its last target."""
    held = {r['source_hash'] for r in dev if r.get('source_hash')}
    questions = set()
    for row in dev:
        prompt = row['ids'][:row['start']-1]
        questions.add(normalized(prompt[len(prompt)-prompt[::-1].index(USER):], tokenizer))
    offsets = []
    end = excluded_end = rejected_docs = 0
    inputs, targets = hashlib.sha256(), hashlib.sha256()
    for start in range(0, len(stream)-WINDOW, WINDOW):
        while end <= start + WINDOW:
            _, size, key = next(docs).split()
            doc = stream[end:end+int(size)]
            end += int(size)
            if doc[0] != 256 or doc[-1] != 257 or len(doc) != int(size):
                raise ValueError('Invalid indexed document')
            if blocked(doc, key, held, questions, tokenizer):
                excluded_end = end
                rejected_docs += 1
        if start < excluded_end:
            continue
        offsets.append(start)
        block = stream[start:start+WINDOW+1]
        inputs.update(block.tobytes())
        targets.update(block[1:].tobytes())
        if len(offsets) == count:
            return offsets, dict(excluded_docs=rejected_docs,
                                 skipped_windows=start//WINDOW + 1 - count,
                                 inputs_and_targets_sha256=inputs.hexdigest(),
                                 targets_sha256=targets.hexdigest(), targets=count*WINDOW)
    raise ValueError('Insufficient eligible pretraining windows')


def schedule(rows, count):
    # Each epoch traverses rows without replacement. Keep the two paired rows
    # as separate decisions and use the same shuffled row indices in both arms.
    rng = random.Random(SEED)
    order = []
    while len(order) < count:
        indices = list(range(len(rows)))
        if not indices:
            raise ValueError('Empty SFT pool')
        rng.shuffle(indices)
        order.extend(indices)
    order = order[:count]
    digest_rows = hashlib.sha256()
    supervised = 0
    for i in order:
        row = rows[i]
        digest_rows.update(json.dumps(row, sort_keys=True, separators=(',', ':')).encode()+b'\n')
        supervised += len(row['ids']) - row['start']
        if row.get('all_turns'):
            active = False
            for t in row['ids'][:row['start']]:
                if t in (USER, ASSISTANT):
                    active = t == ASSISTANT
                elif active:
                    supervised += 1
    return order, dict(rows_sha256=digest_rows.hexdigest(), targets=supervised, updates=count)


def prepare(args):
    sys.path.insert(0, str(ROOT / 'model/pilots'))
    pins, data, sft = verify_inputs(args)
    sys.path.insert(0, str(args.runtime))
    from tokenizer import Tokenizer
    arrays, rows = {}, {}
    for split in ('train', 'dev'):
        a = np.load(args.foundation / (split+'.npy'), mmap_mode='r', allow_pickle=False)
        if a.shape != (data[split]['tokens'],) or a.dtype != np.int32 or a.min() < 0 or a.max() >= 16384:
            raise ValueError('Unexpected packed stream')
        arrays[split] = a
        with (args.sft / (split+'.jsonl')).open() as f:
            rows[split] = list(map(json.loads, f))
    if {r['group'] for r in rows['train']} & {r['group'] for r in rows['dev']}:
        raise ValueError('SFT group overlap')
    with (args.foundation / 'train.docs').open() as docs:
        offsets, pre = chunks(arrays['train'], docs, args.pretrain_steps, rows['dev'], Tokenizer())
    order, supervised = schedule(rows['train'], args.sft_steps)
    helpers = [Path(__file__), Path(__file__).with_name('pilot.py'), ROOT/'model/experiment/dialogue.py',
               ROOT/'model/pilots/variant.py']
    spec = dict(seed=SEED, context=CONTEXT, window=WINDOW, size=args.size, hashes=pins,
                helpers={p.name: digest(p) for p in helpers}, bridge=BRIDGE,
                pretrain_steps=args.pretrain_steps, sft_steps=args.sft_steps,
                foundation_manifest=MANIFEST, sft_manifest=SFT, pretrain=pre, supervised=supervised,
                smoke=args.smoke, diagnostic_only='Semantic and historical exposure possible')
    return spec, arrays, rows, offsets, order
