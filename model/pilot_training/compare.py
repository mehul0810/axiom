"""Verify resumed smoke against uninterrupted smoke, independently of header ordering."""
import argparse
import hashlib
import json
from pathlib import Path


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        header_size = int.from_bytes(f.read(8), 'little')
        if not 1 <= header_size <= 8*1024**2:
            raise ValueError('Invalid header length')
        header = json.loads(f.read(header_size))
        header.pop('__metadata__', None)
        for name, item in sorted(header.items()):
            start, end = item['data_offsets']
            if not 0 <= start <= end <= path.stat().st_size - 8 - header_size:
                raise ValueError('Invalid tensor offsets')
            f.seek(8 + header_size + start)
            digest.update(json.dumps([name,item['shape'],item['dtype'],end-start]).encode())
            digest.update(f.read(end-start))
    return len(header), digest.hexdigest()


def differences(a, b):
    import numpy as np

    def read(path):
        with path.open('rb') as f:
            n = int.from_bytes(f.read(8),'little')
            header = json.loads(f.read(n))
            header.pop('__metadata__', None)
        return header, np.memmap(path, mode='r', dtype=np.uint8, offset=8+n)

    first, second = read(a), read(b)
    if first[0].keys() != second[0].keys():
        raise ValueError('Different tensor names')
    for key in first[0]:
        left, right = [h[key] for h,_ in (first,second)]
        if left['shape'] != right['shape'] or left['dtype'] != right['dtype']:
            raise ValueError('Different tensor metadata')
        x,y = [arr[slice(*h[key]['data_offsets'])] for h,arr in (first,second)]
        if np.array_equal(x,y):
            continue
        if left['dtype'] != 'F32':
            raise ValueError('Non-float tensor mismatch')
        delta = np.abs(x.view(np.float32) - y.view(np.float32))
        print(key, 'different entries', np.count_nonzero(delta), 'max abs', float(delta.max()))


def compare(a, b):
    records = [json.loads((folder/'foundation/meta.json').read_text()) for folder in (a,b)]
    mismatch = False
    for key in ('spec','step','params','validation','last_loss'):
        if records[0][key] != records[1][key]:
            print('Different ' + key)
            mismatch = True
    step = records[0]['step']
    for path in ('foundation/model.safetensors',f'states/step-{step:08d}.safetensors'):
        left = fingerprint(a/path)
        right = fingerprint(b/path)
        print(path, left, right)
        if left != right:
            differences(a/path, b/path)
            mismatch = True
    if mismatch:
        raise ValueError('Exact parity failed. Inspect differences above.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('a',type=Path)
    parser.add_argument('b',type=Path)
    args = parser.parse_args()
    compare(args.a,args.b)
