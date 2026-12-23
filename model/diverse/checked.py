"""Derive a byte-preserving subset of diverse02 with only previously checked Python."""
import argparse
from collections import Counter
import json
from pathlib import Path

import prepare as p

PARENT = '77663111252eb6c47c114ab92def996077ab6bd3ec41f12f60225839b3d5f6bc'


def subset(data):
    return [r for r in data if r['source'] != 'code' or r.get('code_review') == 'prior_restricted_assertions']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    target = p.destination(p.ROOT, args.name)
    manifest = args.parent / 'manifest.json'
    p.check(manifest, PARENT)
    report = json.loads(manifest.read_text())
    p.check(Path(p.__file__), report['script_sha256'])
    result = {}
    hashes = {}
    for split, expected in [('train', 736), ('dev', 29)]:
        source = args.parent / f'{split}.jsonl'
        p.check(source, report[split]['sha256'])
        with source.open() as stream:
            result[split] = subset(map(json.loads, stream))
        old = Counter(report[split]['counts'])
        old['code'] = expected
        if Counter(r['source'] for r in result[split]) != old:
            raise ValueError('Unexpected subset counts')
        code = {r['source_hash']: r['turns'] for r in result[split] if r['source'] == 'code'}
        previous = args.work / f'lang20/{split}.jsonl'
        hashes[str(previous.relative_to(args.work))] = p.sha(previous)
        with previous.open() as stream:
            for row in map(json.loads, stream):
                if row['source_hash'] in code and row['turns'] == code[row['source_hash']] and row['checks']:
                    del code[row['source_hash']]
        if code:
            raise ValueError('Missing earlier assertion evidence')
    if not args.prepare:
        print('Verified parent and earlier assertion evidence', target)
        return
    report.update(parent_manifest_sha256=PARENT, subset_script_sha256=p.sha(Path(__file__)),
                  historical_checks=hashes)
    report['excluded']['ast_only'] = 160
    report['provenance']['code'] = 'BigCode via lang22, matching lang20 turns and recorded checks'
    p.write(target, result, report)
    print(p.sha(target / 'manifest.json'))


if __name__ == '__main__':
    main()
