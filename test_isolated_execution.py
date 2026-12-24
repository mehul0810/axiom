"""Regression coverage for the generated-code runner and benchmark grading."""

import contextlib
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from evals import model_bench as bench
from axiom.tools import checks
from axiom_tools import execute_tool


TASKS = {task["id"]: task for task in bench.TASKS}


class ExecutionPolicyTests(unittest.TestCase):
    def test_chat_reports_the_new_relative_preview_before_a_long_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "local").mkdir()
            stale = root / "local/preview.png"
            stale.write_bytes(b"stale")
            (root / "local/script.py").write_text("pass")
            call = {"tool": "run_blender", "path": "local/script.py"}

            def render(*args, preview, **kwargs):
                preview.write_bytes(b"fresh")
                return subprocess.CompletedProcess([], 0, "log" * 2000)

            with patch.object(checks, "find_blender", return_value="/fake/Blender"), \
                    patch.object(checks, "run_isolated", side_effect=render):
                result = execute_tool(call, root, confirm=lambda _: True)
            self.assertTrue(result["ok"])
            heading = result["output"][:2000].splitlines()[0]
            self.assertTrue(heading.startswith("Preview: local/render-"))
            path = heading.removeprefix("Preview: ")
            view = execute_tool({"tool": "inspect_image", "path": path, "prompt": "check"},
                                root, vision_fn=lambda p, q: (True, p.read_bytes()))
            self.assertEqual(view["output"], b"fresh")
            self.assertEqual(stale.read_bytes(), b"stale")

    def test_missing_sandbox_never_launches_generated_programs(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "scene.py"
            script.write_text("pass", encoding="utf-8")
            with patch.object(checks, "find_blender", return_value="/fake/Blender"), \
                    patch.object(checks.shutil, "which", return_value=None), \
                    patch.object(checks.subprocess, "Popen") as launch:
                ok, message = checks.run_blender_script(script)
                self.assertFalse(ok)
                self.assertIn("sandbox-exec is required", message)
                self.assertFalse(checks.run_blender_script(script, sandboxed=False)[0])
                with self.assertRaisesRegex(RuntimeError, "sandbox-exec is required"):
                    bench._run_task(TASKS["py_median"], "from statistics import median", tmp)
                launch.assert_not_called()

    def test_render_export_filters_links_and_caps_output_before_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            output = root / "render"
            output.mkdir()
            external = root / "private.png"
            external.write_bytes(b"unrelated")
            (output / "symlink.png").symlink_to(external)
            os.link(external, output / "hardlink.png")
            valid = output / "asset.blend"
            valid.write_bytes(b"scene")
            self.assertEqual(checks._render_files(output), [valid])
            for index in range(128):
                (output / f"{index}.png").write_bytes(b"test")
            with self.assertRaisesRegex(RuntimeError, "128 files"):
                checks._render_files(output)

    def test_missing_runtime_is_a_skip_without_generation_or_success(self):
        stream = Mock()
        release = Mock()
        backend = (lambda: (object(), Mock()), release, stream)
        output = io.StringIO()
        with patch.object(bench, "TASKS", [TASKS["php_array_key"]]), patch.object(bench, "model_session"), \
                patch.object(bench, "resolve_model_path", return_value=("fixture", ".", {})), \
                patch.object(bench, "make_mlx_backend", return_value=backend), \
                patch.object(bench, "make_repetition_processors", return_value=None), \
                patch.object(bench.shutil, "which", return_value=None), \
                contextlib.redirect_stdout(output):
            self.assertEqual(bench.run_model_bench(), 1)
        stream.assert_not_called()
        release.assert_called_once()
        self.assertIn("[SKIP] php_array_key", output.getvalue())
        self.assertIn("0/0 passed, 1 skipped", output.getvalue())


@unittest.skipUnless(shutil.which("sandbox-exec", path="/usr/bin"), "macOS sandbox-exec unavailable")
class SandboxIntegrationTests(unittest.TestCase):
    def test_private_cwd_minimal_environment_and_denied_external_access(self):
        with tempfile.TemporaryDirectory() as tmp:
            outside = Path(tmp).resolve() / "outside.txt"
            outside.write_text("unchanged", encoding="utf-8")
            code = f"""
import os
import socket
from pathlib import Path
from statistics import median
assert Path.cwd() == Path(os.environ['HOME']) == Path(os.environ['TMPDIR'])
assert 'AXIOM_PARENT_SENTINEL' not in os.environ
Path('inside.txt').write_text('allowed')
outside = Path({str(outside)!r})
with socket.socket() as sock:
    for action in (outside.read_text, lambda: outside.write_text('changed'),
                   lambda: sock.bind(('127.0.0.1', 0))):
        try:
            action()
        except PermissionError:
            continue
        raise AssertionError('sandbox failed to block external access')
"""
            with patch.dict(os.environ, AXIOM_PARENT_SENTINEL="private"):
                result = bench._run_task(TASKS["py_median"], code, tmp)
            self.assertEqual(result.returncode, 0, result.stdout)
            self.assertEqual(outside.read_text(), "unchanged")
            self.assertEqual(list(Path(tmp).resolve().iterdir()), [outside])

    def test_output_and_time_limits(self):
        python = [sys.executable, "-I", "-S", "-B", "-c"]
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "256 KiB"):
                checks.run_isolated([*python, "print('x' * 300000)"], tmp, 5)
            with self.assertRaises(subprocess.TimeoutExpired):
                checks.run_isolated([*python, "import time; time.sleep(3)"], tmp, 0.2)

    def test_median_must_raise_value_error_on_empty_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            code = "import statistics\ndef median(values): return statistics.median(values) if values else 0"
            result = bench._run_task(TASKS["py_median"], code, tmp)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("expected ValueError", result.stdout)

    @unittest.skipUnless(shutil.which("php"), "PHP unavailable")
    def test_php_closing_tag_and_clean_early_exit_cannot_skip_assertions(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = TASKS["php_array_key"]
            code = "<?php function has_key(array $a, string $k): bool { return false; } ?>"
            self.assertNotEqual(bench._run_task(task, code, tmp).returncode, 0)
            with self.assertRaisesRegex(ValueError, "before the checks completed"):
                bench._run_task(task, "<?php exit(0); ?>", tmp)
            correct = code.replace("return false", "return array_key_exists($k, $a)")
            result = bench._run_task(task, correct, tmp)
            self.assertEqual(result.returncode, 0, result.stdout)

    @unittest.skipUnless(shutil.which("node"), "Node unavailable")
    def test_node_sort_must_be_numeric_and_preserve_types(self):
        with tempfile.TemporaryDirectory() as tmp:
            for expression in ("[...nums].sort().reverse()", "[...nums].sort((a,b)=>b-a).map(String)"):
                code = "function sortDesc(nums) { return " + expression + "; }"
                result = bench._run_task(TASKS["js_sort_desc"], code, tmp)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("AssertionError", result.stdout)

    @unittest.skipUnless(checks.find_blender(), "Blender unavailable")
    def test_blender_exports_a_fresh_private_preview_and_blocks_external_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "scene.py"
            preview = script.with_suffix(".png")
            outside = script.with_suffix(".txt")
            script.write_text(f"""
import bpy
import os
from pathlib import Path
path = Path(os.environ['AXIOM_PREVIEW_PATH'])
assert path == Path.cwd() / 'local' / 'preview.png'
try:
    Path({str(outside)!r}).write_text('forbidden')
except PermissionError:
    pass
else:
    raise AssertionError('external write succeeded')
image = bpy.data.images.new("fixture", width=2, height=2)
image.file_format = 'PNG'
image.filepath_raw = str(path)
image.save()
""", encoding="utf-8")
            ok, detail = checks.run_blender_script(script, preview_path=preview)
            self.assertTrue(ok, detail)
            self.assertTrue(preview.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertFalse(outside.exists())


if __name__ == "__main__":
    unittest.main()
