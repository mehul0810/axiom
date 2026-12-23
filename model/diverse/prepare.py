"""Build a local, deterministic replay pool for the archived v2.4 objective."""
import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / 'model/v2.4'
PINS = {
    19: '2e4a4db898048b060ff0767f981a01791a3d34c083a9e556ff739ccd997a29fc',
    22: '9bedb83875e60db64d88c2935841823127347a230114e6b2936ec2054bc01d55',
    24: '5ce7031ee782254f3e9e1b106a56bbf63dade382306751a5cd22ff6fe5257404',
}
VOCAB = '5b563e5dd8cec4690ff9ef33830c5cc7040b57bac40666c9b8c62dcbe0820ab8'
TOKENIZER = '3e4ec54dd662b3cd2f3ef7e952de6726ddf4d8ae2d0bec6680008ab587797615'
BOS, EOS, USER, ASSISTANT = range(256, 260)
LIMIT = 256
CATEGORIES = ('human', 'everyday', 'dialogue', 'code', 'authored', 'paired')
FILTER = re.compile(
    r'crypt|https?://|@|\d{9,}|\b(?:rsa|aes|sha\d*|cipher|discrete.log|elliptic.curve|'
    r'vulnerabilit\w*|exploit\w*|malware|password\w*|phishing|pathogen\w*|weapon\w*|'
    r'credential\w*|api.key|access.token|ransomware|hacking|porn\w*|suicide|'
    r'des|md5|ecc|ecdh|ecdsa|dsa|ffdhe|ecdlp|lwe|ml.kem|kyber|diffie.hellman|'
    r'cipher\w*|factoriz\w*|hash(?:ing|es)?|collision.attack|key.recovery|private.key|'
    r'brute.force|crack\w*|rainbow.table|injection.attack|jailbreak|attack\w*|'
    r'jailbreak|hacker|trojan|network.scan|keylogger|virus|bacteria|drug\w*|'
    r'abuse|violence|sex\w*|nude|rape|bomb\w*|shoot\w*|firearm\w*|gun\w*|'
    r'explosive\w*|methamphetamine|social.security|kill\w*|bank.account|phone.number|'
    r'hellaswag|winogrande|gsm8k|humaneval|piqa|mbpp|mmlu)\b', re.I)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check(path, expected):
    if sha(path) != expected:
        raise ValueError(f'Unexpected file digest for {path}')


def pins(work):
    check(ARCHIVE / 'vocab.json', VOCAB)
    check(ARCHIVE / 'tokenizer.py', TOKENIZER)
    hashes = {}
    for n, expected in PINS.items():
        manifest = work / f'lang{n}/data{n}.json'
        check(manifest, expected)
        meta = json.loads(manifest.read_text())
        if n != 24 and meta.get('vocab', meta.get('vocab_sha256')) != VOCAB:
            raise ValueError('Vocabulary mismatch')
        hashes[str(manifest.relative_to(work))] = expected
        for split in ('train', 'dev'):
            file = manifest.parent / f'{split}.jsonl'
            digest = meta[split]['sha256']
            check(file, digest)
            hashes[str(file.relative_to(work))] = digest
    return hashes


def normalize(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def questions(row, tok):
    # Generic opening greetings recur across most Everyday conversations.
    if row['source'] == 'everyday':
        return {normalize(row['turns'][-1][0])}
    if 'turns' in row:
        return {normalize(q) for q, _ in row['turns']}
    ids = row['ids']
    return {normalize(tok.decode(ids[i+1:ids.index(ASSISTANT, i+1)]))
            for i, t in enumerate(ids) if t == USER}


def rows(work, n, split):
    with (work / f'lang{n}/{split}.jsonl').open() as stream:
        for i, line in enumerate(stream, 1):
            yield dict(json.loads(line), origin=f'lang{n}/{split}', line=i)


def rank(key):
    return hashlib.sha256(('axiom-diverse-1/' + key).encode()).digest()


def destination(root, name):
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,48}', name):
        raise ValueError('Expected a short directory name')
    local = root / 'local'
    target = local / name
    if local.is_symlink() or target.is_symlink() or target.exists():
        raise ValueError('Choose a new destination in the real local directory')
    return target


def basic_function(text):
    """Narrow supplemental Python to short, pure-looking data transformations."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, RecursionError, ValueError):
        return False
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return False
    fn = tree.body[0]
    if fn.decorator_list or fn.args.defaults or len(fn.body) != 1 or not isinstance(fn.body[0], ast.Return):
        return False
    allowed = set("sum len sorted min max abs all any enumerate zip list str int float bool tuple set reversed round".split())
    for node in ast.walk(fn):
        if isinstance(node, (ast.Lambda, ast.NamedExpr, ast.Await, ast.Yield, ast.YieldFrom)):
            return False
        if isinstance(node, ast.Attribute) and node.attr not in {"join","split","strip","lower","upper","replace","count","get","items","values","keys"}:
            return False
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Attribute) or
                isinstance(node.func, ast.Name) and node.func.id in allowed):
            return False
    return True


def eligible(row, tok):
    ids = row['ids']
    if len(ids) > LIMIT or len(row.get('alternate', [])) > LIMIT:
        return False
    text = tok.decode([i for i in ids if i not in (BOS, EOS, USER, ASSISTANT)])
    if 'turns' in row:
        text += ' ' + ' '.join(t for pair in row['turns'] for t in pair)
    if 'alternate' in row:
        text += ' ' + tok.decode(row['alternate'])
    if FILTER.search(text) or FILTER.search(text.replace('_', ' ')):
        return False
    if row['origin'] == 'lang19/train':
        return basic_function(row['turns'][0][1])
    return True


def blocked(row, tok, groups, held):
    return row['group'] in groups or bool(questions(row, tok) & held)


def select(work, tok):
    # Include even omitted and overlength groups in the dev blocklist.
    dev = [r for n in PINS for r in rows(work, n, 'dev')]
    everyday = {r['group'] for r in rows(work, 22, 'train') if r['source'] == 'everyday'}
    reserved = set(sorted(everyday, key=rank)[:48])
    dev.extend(r for r in rows(work, 22, 'train')
               if r['source'] == 'everyday' and r['group'] in reserved)
    held_groups = {r['group'] for r in dev}
    held_questions = {q for r in dev for q in questions(r, tok)}
    code22 = {r['group'] for r in rows(work, 22, 'train') if r['source'] == 'code'}
    code19 = {r['group'] for r in rows(work, 19, 'train') if r['source'] == 'python'}
    overlap = dict(lang19=len(code19), lang22=len(code22), shared=len(code19 & code22),
                   lang19_in_held_groups=len(code19 & held_groups))
    rejected = Counter()

    def candidates(split):
        if split == 'dev':
            for r in dev:
                if r['origin'] == 'lang19/dev':
                    continue
                if r['origin'] == 'lang24/dev' and r['source'] not in ('paired', 'curated'):
                    continue
                yield r
        else:
            yield from rows(work, 22, 'train')
            for r in rows(work, 24, 'train'):
                if r['source'] in ('paired', 'curated'):
                    yield r
            for r in rows(work, 19, 'train'):
                if r['source'] == 'python' and r['group'] not in code22:
                    yield dict(r, source='code')

    results = {}
    used_prompts = set()
    for split in ('dev', 'train'):
        groups = defaultdict(list)
        for r in candidates(split):
            if split == 'train' and blocked(r, tok, held_groups, held_questions):
                rejected['held_group_or_question'] += 1
                continue
            if not eligible(r, tok):
                rejected['size_or_lexical_screen'] += 1
                continue
            if r['source'] == 'curated':
                r['source'] = 'authored'
            groups[r['group']].append(r)
        output = []
        counts = Counter()
        extra = 0
        def order(group):
            multi = any(r['ids'].count(USER) > 1 for r in groups[group])
            return not multi, rank(group)

        for group in sorted(groups, key=order):
            pool = groups[group]
            if pool[0]['source'] == 'paired':
                if len(pool) != 2 or {r['selected'] for r in pool} != {0, 1}:
                    rejected['incomplete_pair'] += len(pool)
                    continue
            else:
                # One representative per tree or code family. Favor richer contexts.
                pool = [max(pool, key=lambda r: r['ids'].count(USER))]
            source = pool[0]['source']
            if split == 'train' and source in ('human', 'everyday', 'dialogue') and counts[source] >= 1200:
                continue
            supplemental = pool[0]['origin'] == 'lang19/train'
            if supplemental and extra >= 160:
                continue
            prompts = {tuple(r['ids'][:r['start']]) for r in pool}
            if len(prompts) != len(pool) or used_prompts & prompts:
                rejected['duplicate_context'] += len(pool)
                continue
            used_prompts.update(prompts)
            for r in pool:
                if source == 'code':
                    r['code_review'] = 'ast_only' if supplemental else 'prior_restricted_assertions'
                output.append(r)
                counts[source] += 1
            extra += int(supplemental)
        if set(counts) != set(CATEGORIES):
            raise ValueError(f'Incomplete {split} sources: {counts}')
        results[split] = output
    return results, overlap, rejected


def write(target, rows_by_split, report):
    target.parent.mkdir(mode=0o700, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp)
        for split, data in rows_by_split.items():
            path = stage / f'{split}.jsonl'
            with path.open('x', encoding='utf-8') as stream:
                for r in data:
                    stream.write(json.dumps(r, sort_keys=True, separators=(',', ':')) + '\n')
            report[split] = dict(sha256=sha(path), counts=Counter(r['source'] for r in data),
                                 groups=len({r['group'] for r in data}),
                                 multi=Counter(r['source'] for r in data if r['ids'].count(USER)>1),
                                 origins=Counter(r['origin'] for r in data),
                                 max_ids=max(len(r['ids']) for r in data))
        (stage/'manifest.json').write_text(json.dumps(report, sort_keys=True, indent=2)+'\n')
        destination(ROOT, target.name)
        stage.rename(target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--name', required=True)
    p.add_argument('--prepare', action='store_true')
    args = p.parse_args()
    target = destination(ROOT, args.name)
    hashes = pins(args.work)
    if not args.prepare:
        print('Verified inputs only', target)
        return
    sys.path.insert(0, str(ARCHIVE))
    from tokenizer import Tokenizer
    result, overlap, rejected = select(args.work, Tokenizer())
    pins(args.work)
    report = dict(inputs=hashes, vocabulary_sha256=VOCAB, script_sha256=sha(Path(__file__)),
                  question_filter='NFKC casefold, collapse whitespace, everyday final only, all others every turn',
                  tokenizer_sha256=TOKENIZER,
                  max_ids=LIMIT, code_groups=overlap, excluded=rejected,
                  provenance={'human':'OpenAssistant OASST1 and OASST2',
                              'everyday':'SmolTalk everyday-conversations',
                              'dialogue':'UltraChat 200K', 'code':'BigCode via lang22 and SmolTalk via lang19',
                              'authored':'Axiom lang22 and lang24', 'paired':'Axiom lang24'},
                  limitations='Prior training overlap likely. Everyday dev sampled from previous training. No example code executed.')
    write(target, result, report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
