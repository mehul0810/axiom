import tempfile
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import axiom_code as code


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return list(range(10))


class CodeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.file = self.root / 'hello.py'
        self.file.write_text('def greet(name):\n    return name\n')

    def test_rejects_escape_and_symlink(self):
        (self.root / 'link.py').symlink_to(self.file)
        (self.root / 'nested').symlink_to(self.root, target_is_directory=True)
        (self.root / '.git').mkdir()
        (self.root / '.git' / 'config').write_text('secret')
        for name in ('../outside', '.git/config', 'link.py', 'nested/hello.py'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                code.target_file(self.root, name)

    def test_rejects_binary_and_large_files(self):
        for data in (b'\x00binary', b'x' * (code.MAX_FILE_BYTES + 1)):
            self.file.write_bytes(data)
            with self.assertRaises(ValueError):
                code.target_file(self.root, 'hello.py')

    def test_complete_fenced_output_required(self):
        self.assertEqual(code.parse_file('```python\nprint(1)\n```', 'stop'), 'print(1)\n')
        for text, reason in [('print(1)', 'stop'), ('```\nprint(1)\n```', 'length'), ('```\n\n```', 'stop'), ('```\nx=1\n```\ntext\n```\nx=2\n```', 'stop'), ('```\n\x1b[2J\n```', 'stop')]:
            with self.subTest(text=text, reason=reason), self.assertRaises(ValueError):
                code.parse_file(text, reason)

    def test_context_limit(self):
        with patch.object(code, 'CONTEXT', 10), self.assertRaises(ValueError):
            code.build_prompt(Tokenizer(), 'hello.py', 'x', 'change', 1)

    def test_apply_detects_concurrent_change(self):
        root, path, original, _ = code.target_file(self.root, 'hello.py')
        self.file.write_text('user change')
        with self.assertRaises(ValueError):
            code.apply_file(root, path, original, 'replacement')
        self.assertEqual(self.file.read_text(), 'user change')

    def test_invalid_test_fails_before_reading_target(self):
        for value in ("", "'", "''"):
            with self.subTest(value=value), patch.object(sys, 'argv', ['axiom code', str(self.root), 'hello.py', 'change', '--apply', '--test', value]), patch.object(code, 'target_file') as target:
                self.assertEqual(code.main(), 2)
                target.assert_not_called()

    def test_apply_preserves_file_mode(self):
        self.file.chmod(0o755)
        root, path, original, _ = code.target_file(self.root, 'hello.py')
        code.apply_file(root, path, original, 'print(1)\n')
        self.assertEqual(self.file.stat().st_mode & 0o777, 0o755)
        self.assertEqual(self.file.read_text(), 'print(1)\n')

    def test_timeout_terminates_test(self):
        self.assertEqual(code.run_test(self.root, ['python3', '-c', 'import time; time.sleep(5)'], timeout=0.05), 124)

    def test_test_command_runs_without_shell_and_returns_failure(self):
        self.assertEqual(code.run_test(self.root, ['python3', '-c', 'raise SystemExit(3)']), 3)


if __name__ == '__main__':
    unittest.main()
