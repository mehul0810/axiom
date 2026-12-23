import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import prepare as p
import checked
from audit_code import assertions


class Preparation(unittest.TestCase):
    def test_ordinary_greeting(self):
        row = dict(source='everyday', group='tree', turns=[['Hi', 'Hello'], ['Ｗhy  now?', 'Today']])
        self.assertFalse(p.blocked(row, None, set(), {'hi'}))
        self.assertTrue(p.blocked(row, None, set(), {'why now?'}))
        self.assertTrue(p.blocked(row, None, {'tree'}, set()))
        row['source'] = 'human'
        self.assertTrue(p.blocked(row, None, set(), {'hi'}))

    def test_checked_subset(self):
        rows = [dict(source='dialogue'), dict(source='code', code_review='prior_restricted_assertions'),
                dict(source='code', code_review='ast_only'), dict(source='code')]
        self.assertEqual(checked.subset(rows), rows[:2])

    def test_static_assertion_shape(self):
        block = '```python\nassert f([1]) == 1\n```'
        self.assertEqual(assertions(block, 'f'), 1)
        self.assertEqual(assertions(block, 'g'), 0)
        self.assertEqual(assertions(block.replace('[1]', 'read()'), 'f'), 0)

    def test_ast_filter(self):
        self.assertTrue(p.basic_function('def n(x): return len(x)'))
        for body in ('open(x)', 'x.run()', 'x.__class__', 'eval(x)', 'lambda: x', '('):
            self.assertFalse(p.basic_function('def n(x): return ' + body))

    def test_limits_and_screen(self):
        row = dict(origin='lang22/train', ids=[0] * 256)
        tok = type('Dummy', (), {'decode': staticmethod(lambda ids: 'ok')})
        self.assertTrue(p.eligible(row, tok))
        self.assertFalse(p.eligible(dict(row, alternate=[0]*257), tok))
        self.assertFalse(p.eligible(dict(row, ids=[0]*257), tok))
        self.assertFalse(p.eligible(dict(row, turns=[['api_key', 'demo']]), tok))

    def test_no_overwrite_or_escape(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            p.destination(root, 'data').mkdir(parents=True)
            (root / 'local/link').symlink_to(root)
            for name in ('../escape', '/tmp', 'data', 'link'):
                with self.assertRaises(ValueError):
                    p.destination(root, name)

    @unittest.skipUnless(os.getenv('DIVERSE_DATA'), 'Set DIVERSE_DATA for prepared splits')
    def test_real_splits(self):
        sys.path.insert(0, str(p.ARCHIVE))
        from tokenizer import Tokenizer
        tok = Tokenizer()
        path = Path(os.environ['DIVERSE_DATA'])
        meta = json.loads((path / 'manifest.json').read_text())
        p.check(Path(p.__file__), meta['script_sha256'])
        if 'subset_script_sha256' in meta:
            p.check(Path(checked.__file__), meta['subset_script_sha256'])
            self.assertEqual(meta['parent_manifest_sha256'], checked.PARENT)
        groups, questions, contexts = set(), set(), set()
        for split in ('dev', 'train'):
            source = path / f'{split}.jsonl'
            p.check(source, meta[split]['sha256'])
            counts, paired = p.Counter(), p.Counter()
            for row in map(json.loads, source.read_text().splitlines()):
                counts[row['source']] += 1
                ids = row['ids']
                self.assertTrue(p.eligible(row, tok))
                if row['source'] == 'code' and 'subset_script_sha256' in meta:
                    self.assertEqual(row['code_review'], 'prior_restricted_assertions')
                prompt = tuple(ids[:row['start']])
                self.assertNotIn(prompt, contexts)
                contexts.add(prompt)
                if row['source'] == 'paired':
                    paired[row['group']] += 1
                    self.assertEqual(row['alternate'][:row['start']], list(prompt))
                user = len(prompt) - 1 - prompt[::-1].index(p.USER)
                q = p.normalize(tok.decode(prompt[user+1:-1]))
                if split == 'dev':
                    questions.add(q)
                    groups.add(row['group'])
                else:
                    self.assertNotIn(row['group'], groups)
                    self.assertNotIn(q, questions)
            self.assertEqual(set(paired.values()), {2})
            self.assertEqual(counts, meta[split]['counts'])
            self.assertEqual(set(counts), set(p.CATEGORIES))
        self.assertGreaterEqual(counts['everyday'], 1000)
