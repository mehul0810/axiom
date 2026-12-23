import os
from pathlib import Path
import subprocess
import tempfile
import unittest

AXIOM = Path(__file__).resolve().with_name("axiom")


class CheckPythonCLI(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.cwd = Path(folder.name)
        self.source = self.cwd / "my module.py"

    def check(self, path=None):
        return subprocess.run(
            [AXIOM, "check-python", path or self.source.name], cwd=self.cwd,
            text=True, capture_output=True, timeout=5,
        )

    def test_no_execution_or_bytecode(self):
        body = "open('ran', 'w').close()\nimport module_that_does_not_exist\n"
        self.source.write_text(body)
        result = self.check()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("syntax OK", result.stdout)
        self.assertEqual(list(self.cwd.iterdir()), [self.source])
        self.assertEqual(self.source.read_text(), body)

    def test_error_location_and_semantic_syntax(self):
        for error in ["if True print(7)", "return 3", "if True:\npass"]:
            with self.subTest(error=error):
                self.source.write_text("# comment\n" + error + "\n")
                result = self.check()
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertRegex(result.stderr, r"my module\.py:[23](:\d+)?: (Syntax|Indentation)Error: .+")
                self.assertNotIn("Traceback", result.stderr)
                self.assertEqual(result.stdout, "")

    def test_source_encoding(self):
        self.source.write_bytes(b"# coding: latin-1\nlabel='caf\xe9'\n")
        self.assertEqual(self.check().returncode, 0)
        self.source.write_bytes(b"value=\x00\n")
        result = self.check()
        self.assertEqual(result.returncode, 1)
        self.assertIn("null", result.stderr.lower())

    def test_missing_directory_and_size_limit(self):
        for path in [self.source, self.cwd]:
            result = self.check(path)
            self.assertEqual(result.returncode, 2)
            self.assertIn(str(path), result.stderr)
        self.source.write_bytes(b"#" * (1024 * 1024 + 1))
        result = self.check()
        self.assertEqual(result.returncode, 2)
        self.assertIn("1 MiB", result.stderr)

    def test_pipe_does_not_hang(self):
        os.mkfifo(self.source)
        result = self.check()
        self.assertEqual(result.returncode, 2)
        self.assertIn("regular", result.stderr)
