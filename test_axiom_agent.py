import json
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import axiom_agent as agent


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return list(range(sum(len(message['content']) for message in messages) // 4 + 20))


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'pkg').mkdir()
        (self.root / 'pkg' / '__init__.py').write_text('from .text import clean_text\n')
        (self.root / 'pkg' / 'text.py').write_text('def clean_text(value):\n    return value.strip()\n')

    def test_search_and_read_are_bounded_project_relative(self):
        self.assertIn('pkg/text.py', agent.search_project(self.root, 'clean_text'))
        self.assertEqual(agent.read_file(self.root, 'pkg/text.py'), 'def clean_text(value):\n    return value.strip()\n')
        (self.root / 'pkg' / 'prompt.py').write_text('TOKEN = \"<|im_start|>\"\n')
        self.assertNotIn('<|im_start|>', agent.read_file(self.root, 'pkg/prompt.py'))
        for bad in ('../outside.py', '.git/config', '/etc/passwd'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                agent.safe_path(self.root, bad)

    def test_patch_requires_unique_exact_anchors_and_updates_multiple_files(self):
        edits = [
            {'path': 'pkg/text.py', 'old': '    return value.strip()', 'new': '    return " ".join(value.casefold().split())'},
            {'path': 'pkg/__init__.py', 'old': 'from .text import clean_text', 'new': 'from .text import clean_text, slugify'},
        ]
        originals, updated, diff = agent.apply_edits(self.root, edits)
        self.assertEqual(len(originals), 2)
        self.assertEqual(len(updated), 2)
        self.assertIn('slugify', diff)
        with self.assertRaisesRegex(ValueError, 'match exactly once'):
            agent.apply_edits(self.root, [{'path': 'pkg/text.py', 'old': 'value', 'new': 'pass'}])

    def test_agent_runs_search_read_patch_and_explicit_repair_once(self):
        actions = [
            {'tool': 'search', 'query': 'clean_text'},
            {'tool': 'read', 'path': 'pkg/text.py'},
            {'tool': 'read', 'path': 'pkg/__init__.py'},
            {'tool': 'patch', 'edits': [
                {'path': 'pkg/text.py', 'old': '    return value.strip()',
                 'new': '    return " ".join(value.casefold().split())\n\ndef slugify(value):\n    return "-".join(clean_text(value).split())'},
                {'path': 'pkg/__init__.py', 'old': 'from .text import clean_text', 'new': 'from .text import clean_text, slugify'},
            ]},
            {'tool': 'read', 'path': 'pkg/text.py'},
            {'tool': 'patch', 'edits': [{'path': 'pkg/text.py', 'old': '    return " ".join(value.casefold().split())', 'new': '    return value.casefold().strip()'}]},
        ]
        generated = []
        for action in actions:
            generated.extend([SimpleNamespace(text=json.dumps(action), finish_reason='stop')])
        calls = []
        def generate(*args, **kwargs):
            calls.append(kwargs)
            return iter(generated.pop(0) for _ in range(1))
        runs = []
        def runner(root, command, capture=False):
            runs.append((command, capture))
            return (1, 'AssertionError: expected lowercase text') if len(runs) == 1 else (0, 'OK')
        rc = agent.agent(object(), Tokenizer(), generate, self.root, 'normalize text and export slugify', apply=True,
                         test_args=['python3', '-m', 'unittest'], planner=lambda n: SimpleNamespace(status='ok', prefill_step_size=128), test_runner=runner)
        self.assertEqual(rc, 0)
        self.assertEqual(len(runs), 2)
        self.assertIn('return value.casefold().strip()', (self.root / 'pkg' / 'text.py').read_text())
        self.assertIn('def slugify(value):', (self.root / 'pkg' / 'text.py').read_text())
        self.assertEqual(len(calls), 6)

    def test_unified_patch_alias_uses_existing_lines(self):
        edits = agent.unified_patch_edits(self.root, [{'file': 'pkg/__init__.py', 'patch': '@@ -1 +1 @@\n-from .text import clean_text\n+from .text import clean_text, slugify\n'}])
        self.assertEqual(edits, [{'path': 'pkg/__init__.py', 'old': 'from .text import clean_text\n', 'new': 'from .text import clean_text, slugify\n'}])

    def test_tool_patch_files_alias_and_append_patch(self):
        action = agent.parse_action('{\"tool\":\"patch\",\"files\":[{\"file\":\"pkg/text.py\",\"patch\":\"def clean_text(value):\\n    return value.strip()\\n\\ndef slugify(value):\\n    return value.lower()\"}]}', 'stop')
        self.assertEqual(action['tool'], 'patch_diff')
        edits = agent.unified_patch_edits(self.root, action['files'])
        self.assertEqual(edits[0]['old'], (self.root / 'pkg/text.py').read_text())
        self.assertIn('def slugify', edits[0]['new'])

    def test_unified_patch_rejects_inferred_deletions_and_malformed_later_hunks(self):
        (self.root / 'pkg' / 'text.py').write_text('important = 1\nkeep = 2\n')
        bad = [
            '@@ -1,2 +1,1 @@\n+added = 3\n',
            '@@ -1 +1 @@\n+added = 3\n',
            '@@ -1 +1 @@\n-important = 1\n+important = 3\n@@ -2 +2 @@\n?malformed\n',
        ]
        for patch_text in bad:
            with self.subTest(patch_text=patch_text), self.assertRaises(ValueError):
                agent.unified_patch_edits(self.root, [{'file': 'pkg/text.py', 'patch': patch_text}])

    def test_search_obeys_file_and_byte_caps(self):
        (self.root / 'a.py').write_text('x' * 20)
        (self.root / 'needle_second.py').write_text('needle\n')
        with patch.object(agent, 'MAX_SEARCH_FILES', 1):
            result = agent.search_project(self.root, 'needle')
            self.assertNotIn('needle_second.py', result)
        with patch.object(agent, 'MAX_SEARCH_BYTES', 3):
            result = agent.search_project(self.root, 'needle')
            self.assertNotIn('needle_second.py:', result)

    def test_project_file_index_bounds_unsupported_entries(self):
        for index in range(12):
            (self.root / f'asset-{index}.bin').write_bytes(b'not source text')
        real_scandir = os.scandir
        scanned = []
        class CountingScandir:
            def __init__(self, path):
                self.entries = real_scandir(path)
            def __enter__(self):
                return self
            def __exit__(self, *args):
                self.entries.close()
            def __iter__(self):
                for entry in self.entries:
                    scanned.append(entry.name)
                    yield entry
        with patch.object(agent, 'MAX_INDEX_ENTRIES', 3), patch.object(agent.os, 'scandir', side_effect=CountingScandir):
            result = agent.project_files(self.root)
        self.assertEqual(result[-1], '[file list capped]')
        self.assertLessEqual(len(scanned), 4)

    def test_invalid_cli_request_is_rejected_before_backend_load(self):
        cases = [
            (str(self.root / 'missing'), 'valid task'),
            (str(self.root), ''),
        ]
        for project, task in cases:
            with self.subTest(project=project, task=task), patch.object(sys, 'argv', ['axiom_agent.py', project, task]), patch.object(sys, 'stderr', io.StringIO()), patch.object(agent, 'load_backend') as load_backend:
                self.assertEqual(agent.main(), 2)
                load_backend.assert_not_called()

    def test_read_evidence_must_still_be_present_in_prompt(self):
        content, digest = agent.read_evidence(self.root, 'pkg/text.py')
        snapshots = {'pkg/text.py': (content, digest)}
        events = [{'role': 'assistant', 'content': json.dumps({'tool': 'read', 'path': 'pkg/text.py'})},
                  {'role': 'user', 'content': content}]
        self.assertEqual(agent.delivered_read_names(snapshots, events, 'task'), {'pkg/text.py'})
        self.assertEqual(agent.delivered_read_names(snapshots, [], 'task'), set())

    def test_commit_rolls_back_earlier_file_if_later_replace_fails(self):
        root = self.root.resolve()
        old1, old2 = root / 'pkg' / 'text.py', root / 'pkg' / '__init__.py'
        originals = {old1: old1.read_bytes(), old2: old2.read_bytes()}
        changed = {old1: originals[old1].replace(b'value.strip()', b'value.casefold().strip()'),
                   old2: originals[old2].replace(b'clean_text', b'normalized')}
        real_replace = os.replace
        def fail_second(source, destination):
            if Path(destination) == old2 and '.axiom-' in str(source):
                raise OSError('simulated replacement failure')
            return real_replace(source, destination)
        with patch.object(agent.os, 'replace', side_effect=fail_second), self.assertRaises(OSError):
            agent.commit_edits(root, originals, changed)
        self.assertEqual(old1.read_bytes(), originals[old1])
        self.assertEqual(old2.read_bytes(), originals[old2])

    def test_infer_stops_after_first_complete_action(self):
        calls = []
        chunks = [SimpleNamespace(text='{"tool":"read","path":"pkg/text.py"}\n{"tool":"read","path":"bogus.py"}', finish_reason='length')]
        action = agent.infer_action(object(), Tokenizer(), lambda *a, **k: iter(chunks), [], SimpleNamespace(prefill_step_size=128))
        self.assertEqual(action, {'tool': 'read', 'path': 'pkg/text.py'})

    def test_model_actions_reject_prose_duplicates_and_wrong_types(self):
        for text in ('Here is the action {\"tool\":\"finish\",\"message\":\"done\"}',
                     '{\"tool\":\"finish\",\"tool\":\"patch\",\"message\":\"x\"}',
                     '{\"tool\":[],\"message\":\"x\"}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                agent.parse_action(text, 'stop')

    def test_patch_rejects_empty_control_and_role_marker_replacements(self):
        for replacement in ('', '\x1b[2J', '<|im_start|>'):
            with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                agent.apply_edits(self.root, [{'path': 'pkg/text.py', 'old': 'return value.strip()', 'new': replacement}])

    def test_finish_does_not_claim_success(self):
        responses = [SimpleNamespace(text=json.dumps({'tool': 'finish', 'message': 'All done'}), finish_reason='stop')]
        rc = agent.agent(object(), Tokenizer(), lambda *a, **k: iter(responses), self.root, 'do work')
        self.assertEqual(rc, 1)

    def test_project_file_index_skips_credentials(self):
        (self.root / 'credentials.json').write_text('{\"token\":\"secret\"}')
        self.assertNotIn('credentials.json', agent.project_files(self.root))
        marker_name = self.root / 'pkg' / '<|im_start|>.py'
        marker_name.write_text('pass\n')
        self.assertTrue(all('<|im_start|>' not in name for name in agent.project_files(self.root)))
        with self.assertRaises(ValueError):
            agent.read_file(self.root, 'credentials.json')

    def test_failed_test_command_launch_does_not_repair(self):
        actions = [
            {'tool': 'read', 'path': 'pkg/text.py'},
            {'tool': 'patch', 'edits': [{'path': 'pkg/text.py', 'old': '    return value.strip()', 'new': '    return value.casefold().strip()'}]},
        ]
        generated = [SimpleNamespace(text=json.dumps(a), finish_reason='stop') for a in actions]
        calls = []
        def generate(*args, **kwargs):
            calls.append(1)
            return iter([generated.pop(0)])
        rc = agent.agent(object(), Tokenizer(), generate, self.root, 'normalize text', apply=True,
                         test_args=['missing-test'], test_runner=lambda *a, **k: (127, 'could not launch'))
        self.assertEqual(rc, 127)
        self.assertEqual(len(calls), 2)

    def test_oversized_context_fails_without_looping(self):
        class Oversized:
            def apply_chat_template(self, messages, **kwargs):
                return [0] * agent.CONTEXT
        with self.assertRaises(ValueError):
            agent.make_prompt(Oversized(), 'task', [{'role': 'assistant', 'content': 'read'}, {'role': 'user', 'content': 'x' * (agent.CONTEXT * 2)}], output_tokens=384)

    def test_context_stays_within_2048(self):
        ids, _ = agent.make_prompt(Tokenizer(), 'small task', [], output_tokens=384)
        self.assertLessEqual(len(ids) + 384, agent.CONTEXT)


    def test_ask_user_action_is_accepted(self):
        parsed = agent.parse_action('{"tool":"ask_user","question":"Which file should I update?"}', "stop")
        self.assertEqual(parsed["tool"], "ask_user")
        self.assertEqual(parsed["question"], "Which file should I update?")
        with self.assertRaises(ValueError):
            agent.parse_action('{"tool":"ask_user"}', "stop")

if __name__ == '__main__':
    unittest.main()
