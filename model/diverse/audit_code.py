"""Match legacy sources and count test shapes without invoking any example."""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import pyarrow.parquet as pq


def assertions(question, name):
    blocks = re.findall(r'```(?:python|py)?[ \t]*\n(.*?)```', question, re.S | re.I)
    if len(blocks) != 1:
        return 0
    try:
        nodes = ast.parse(blocks[0].strip()).body
    except SyntaxError:
        return 0
    for item in nodes:
        if not isinstance(item, ast.Assert):
            return 0
        cmp = item.test
        if not isinstance(cmp, ast.Compare) or len(cmp.ops) != 1 or not isinstance(cmp.ops[0], ast.Eq):
            return 0
        call = cmp.left
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                and call.func.id == name and not call.keywords):
            return 0
        try:
            for expr in call.args + cmp.comparators:
                ast.literal_eval(expr)
        except (ValueError, SyntaxError):
            return 0
    return len(nodes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    args = parser.parse_args()
    code = {}
    for split in ('train', 'dev'):
        with (args.data / f'{split}.jsonl').open() as stream:
            for row in map(json.loads, stream):
                if row['source'] == 'code':
                    code[row['source_hash']] = row
    counts = Counter(r['code_review'] for r in code.values())
    for split in ('train', 'dev'):
        with (args.work / f'lang20/{split}.jsonl').open() as stream:
            for row in map(json.loads, stream):
                if row['source_hash'] in code and row['turns'] == code[row['source_hash']]['turns'] and row['checks']:
                    counts['matched_lang20_' + code[row['source_hash']]['code_review']] += 1
    wanted = {k: ast.parse(r['turns'][0][1]).body[0].name for k, r in code.items() if r['code_review'] == 'ast_only'}
    for batch in pq.ParquetFile(args.work / 'lang17/data/self-oss-instruct.parquet').iter_batches(512, columns=['messages']):
        for row in batch.to_pylist():
            if len(row['messages']) != 2:
                continue
            question, answer = (m['content'].strip() for m in row['messages'])
            key = hashlib.sha256(' '.join((question+' '+answer).lower().split()).encode()).hexdigest()
            if key in wanted:
                counts['matched_supplement'] += 1
                prompt = code[key]['turns'][0][0].strip()
                counts['shortened_prompt'] += int(len(prompt) < len(question))
                counts['shortened_colon'] += int(len(prompt) < len(question) and prompt.endswith(':'))
                counts['assert_keyword'] += int('assert ' in question)
                n = assertions(question, wanted.pop(key))
                counts['direct_literal_rows'] += int(n > 0)
                counts['direct_literal_assertions'] += n
    print(json.dumps(counts, sort_keys=True))


if __name__ == '__main__':
    main()
