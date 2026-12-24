"""Regression cases derived from real multi-file and single-file proposals."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import axiom_agent as agent
from axiom_review import review_changes


class ReviewTests(unittest.TestCase):
    def test_edited_sibling_import_tracks_original_name_even_with_an_alias(self):
        library, client = Path("pkg/rates.py"), Path("pkg/order.py")
        original = {library: b"def price(): return 5", client: b"from .rates import price"}
        changed = {library: b"def base_price(): return 5", client: b"from .rates import price as total"}
        with self.assertRaisesRegex(ValueError, "order.py imports price but rates.py"):
            review_changes(original, changed)
        review_changes(original, {**changed, client: b"from .rates import base_price as total"})
        # Unedited siblings and unrelated packages are outside the candidate.
        review_changes(original, {client: b"from .rates import price as total"})
        review_changes(original, {**changed, client: b"from other.rates import price"})
        review_changes({**original, library: b"x = 1"}, changed)

    def test_sibling_review_handles_exports_that_are_deleted_or_dynamic(self):
        library, client = Path("pkg/values.py"), Path("pkg/render.py")
        original = {library: b"pi = 3", client: b""}
        client_source = b"from .values import pi"
        with self.assertRaisesRegex(ValueError, "does not define"):
            review_changes(original, {library: b"pi = 3\ndel pi", client: client_source})
        review_changes(original, {library: b"from math import *", client: client_source})
        review_changes(original, {library: b"pi = 3\ndel pi\npi = 4", client: client_source})

    def test_python_json_and_static_exports_are_checked_without_execution(self):
        path, package = Path("store/util.py"), Path("store/__init__.py")
        original = {path: b"x = 1", package: b""}
        for candidate, problem in [
            ({path: b"return 1"}, "outside function"),
            ({Path("options.json"): b'{"key":}'}, "options.json"),
            ({path: b"def total():\n    subtotal = subtotal()\n    return subtotal"}, "shadows"),
            ({path: b"x = 2", package: b"from .util import total"}, "does not define"),
            ({path: b"total: int", package: b"from .util import total"}, "does not define"),
        ]:
            with self.subTest(problem=problem), self.assertRaisesRegex(ValueError, problem):
                review_changes(original, candidate)
        review_changes(original, {
            path: b"def total(cost):\n    cost = cost()\n    return cost\nraise RuntimeError()",
            package: b"from .util import total",
        })

    def test_existing_export_cannot_lose_its_binding_in_an_edited_module(self):
        path, package = Path("store/util.py"), Path("store/__init__.py")
        original = {path: b"total: int = 1", package: b"from .util import total"}
        candidate = {path: b"total: int", package: b"from .util import total as current"}
        with self.assertRaisesRegex(ValueError, "does not define"):
            review_changes(original, candidate)
        for source in (b"total: int = 2", b"total: int\ntotal = 2", b"from math import pi as total",
                       b"def __getattr__(name): return 2"):
            review_changes(original, {**candidate, path: source})

    def test_review_retry_cannot_silently_drop_a_second_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "helpers.py").write_text("base = 1\n")
            (root / "__init__.py").write_text("from .helpers import base\n")
            extra = {"path": "__init__.py", "old": "import base", "new": "import base, convert"}
            add = {"path": "helpers.py", "old": "base = 1", "new": "base = 1\ndef convert(): return 2"}
            actions = iter([
                {"tool": "read", "path": "helpers.py"},
                {"tool": "read", "path": "__init__.py"},
                {"tool": "patch", "edits": [dict(add, new="base = 1\ndef convert(:"), extra]},
                {"tool": "patch", "edits": [add]},
                {"tool": "patch", "edits": [add, extra]},
            ])
            def generate(*args, **kwargs):
                yield SimpleNamespace(text=json.dumps(next(actions)), finish_reason="stop")
            tok = Mock()
            tok.apply_chat_template.return_value = [1, 2]
            log = io.StringIO()
            with patch.object(agent, "save_proposal") as save, redirect_stdout(log):
                self.assertEqual(agent.agent(None, tok, generate, root, "Add a convert helper and export it",
                                             save=True), 0)
            save.assert_called_once()
            self.assertEqual(set(save.call_args.args[2]), {root / "helpers.py", root / "__init__.py"})
            self.assertIn("previous patch was not applied", log.getvalue())
            self.assertEqual((root / "helpers.py").read_text(), "base = 1\n")

    def test_trim_optional_context_before_evidence_in_low_power(self):
        tok = Mock()
        tok.apply_chat_template.side_effect = lambda messages, **kw: [1] * (sum(len(m['content']) for m in messages) // 3)
        source = "def process():\n" + "    # notes\n" * 480 + "    return 1\n"
        history = [{"role": "assistant", "content": '{"tool":"read","path":"helpers.py"}'},
                   {"role": "user", "content": "Tool result: " + source}]
        paths = ["a" * 80 + str(i) + ".py" for i in range(60)]
        ids, kept = agent.make_prompt(tok, "Fix process", history, project_files=paths,
                                      context_limit=4096, hints="h" * 1500)
        self.assertLessEqual(len(ids) + agent.MAX_OUTPUT_TOKENS, 4096)
        self.assertEqual(agent.delivered_read_names({"helpers.py": (source, "")}, kept, ""), {"helpers.py"})


class AppliedAgentTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name).resolve()
        (self.root / "pkg").mkdir()
        self.module = self.root / "pkg" / "text.py"
        self.exports = self.root / "pkg" / "__init__.py"
        self.module.write_text("base = 1\n")
        self.exports.write_text("from .text import base\n")
        self.read = {"tool": "read", "path": "pkg/text.py"}
        self.helper = {"path": "pkg/text.py", "old": "base = 1",
                       "new": "base = 2\ndef slugify(s): return '-'.join(s.lower().split())"}
        self.export = {"path": "pkg/__init__.py", "old": "import base", "new": "import base, slugify"}
        self.actions = [self.read, {"tool": "read", "path": "pkg/__init__.py"},
                        {"tool": "patch", "edits": [self.helper, self.export]}]
        self.repair = [self.read, {"tool": "patch", "edits": [
            {"path": "pkg/text.py", "old": "base = 2", "new": "base = 3"}]}]
        self.log = io.StringIO()

    def run_actions(self, actions, **kwargs):
        stream = iter(actions)
        def generate(*args, **options):
            yield SimpleNamespace(text=json.dumps(next(stream)), finish_reason="stop")
        tok = Mock()
        tok.apply_chat_template.return_value = [1, 2]
        with redirect_stdout(self.log):
            return agent.agent(None, tok, generate, self.root, "Add and export slugify",
                               max_steps=len(actions), **kwargs)

    def test_direct_apply_checks_exports_before_writing_then_imports_corrected_package(self):
        bad = {"tool": "patch", "edits": [dict(self.helper, new="base = 2"), self.export]}
        actions = [*self.actions[:2], bad]
        self.assertEqual(self.run_actions(actions), 1)
        self.assertIn("does not define it", self.log.getvalue())
        self.log.seek(0)
        self.log.truncate()
        command = [sys.executable, "-I", "-B", "-S", "-c",
                   "import sys; sys.path.insert(0, '.'); from pkg import slugify; "
                   "assert slugify('A B') == 'a-b'"]
        self.assertEqual(self.run_actions([*actions, self.actions[-1]], apply=True, test_args=[command]), 0)
        log = self.log.getvalue()
        self.assertIn("does not define it", log)
        self.assertEqual(log.count("Patch applied."), 1)
        self.assertEqual(log.count("Running user-supplied test"), 1)
        self.assertIn("Test passed.", log)

    def test_repair_cannot_remove_an_export_from_the_first_patch(self):
        rename = {"tool": "patch", "edits": [
            {"path": "pkg/text.py", "old": "def slugify", "new": "def slug"}]}
        runner = Mock(return_value=(1, "wrong"))
        self.assertEqual(self.run_actions([*self.actions, self.read, rename], apply=True,
                                          test_args=["check"], test_runner=runner), 1)
        runner.assert_called_once()
        self.assertIn("does not define it", self.log.getvalue())
        self.assertIn("def slugify", self.module.read_text())

    def test_interruption_is_terminal_before_a_second_model_write(self):
        for status in (-9, 124, 125, 126, 127, 130):
            runner = Mock(return_value=(status, "interrupted"))
            self.module.write_text("base = 1\n")
            self.exports.write_text("from .text import base\n")
            with self.subTest(status=status):
                self.assertEqual(self.run_actions(self.actions + self.repair, apply=True,
                                                  test_args=["check"], test_runner=runner), status)
                runner.assert_called_once()
                self.assertIn("base = 2", self.module.read_text())

    def test_replaced_file_stops_success_or_repair_even_with_same_bytes(self):
        for status in (0, 1):
            self.module.write_text("base = 1\n")
            self.exports.write_text("from .text import base\n")
            def replace(*args, **kwargs):
                other = self.root / "copy"
                other.write_bytes(self.exports.read_bytes())
                other.replace(self.exports)
                return status, "done"
            runner = Mock(side_effect=replace)
            with self.subTest(status=status), self.assertRaisesRegex(agent.PatchCommitError, "__init__.py changed"):
                self.run_actions(self.actions + self.repair, apply=True,
                                 test_args=[["first"], ["second"]], test_runner=runner)
            runner.assert_called_once()
            self.assertIn("base = 2", self.module.read_text())
            self.assertNotIn("Test passed.", self.log.getvalue())

    def test_repair_checks_even_the_file_it_did_not_rewrite(self):
        def changed(*args, **kwargs):
            if "base = 2" in self.module.read_text():
                return 123, "wrong"
            self.exports.write_text("# external edit\n")
            return 0, "done"
        runner = Mock(side_effect=changed)
        with self.assertRaisesRegex(agent.PatchCommitError, "__init__.py changed"):
            self.run_actions(self.actions + self.repair, apply=True,
                             test_args=["check"], test_runner=runner)
        self.assertEqual(runner.call_count, 2)
        self.assertEqual(self.exports.read_text(), "# external edit\n")
        self.assertNotIn("Test passed.", self.log.getvalue())

    def test_change_during_repair_generation_stops_before_second_write(self):
        runner = Mock(return_value=(1, "wrong"))
        infer = agent.infer_action
        def generate(*args):
            action = infer(*args)
            if action == self.repair[-1]:
                self.exports.write_text("# edited during repair\n")
            return action
        with patch.object(agent, "infer_action", side_effect=generate), \
                self.assertRaisesRegex(agent.PatchCommitError, "__init__.py changed"):
            self.run_actions(self.actions + self.repair, apply=True,
                             test_args=["check"], test_runner=runner)
        runner.assert_called_once()
        self.assertEqual(self.exports.read_text(), "# edited during repair\n")
        self.assertIn("base = 2", self.module.read_text())

    def test_invalid_check_request_stops_before_model_or_write(self):
        for apply, args in ((False, ["check"]), (True, []), (True, [[""]]), (True, [["check"]] * 6)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.run_actions(self.actions, apply=apply, test_args=args)
        self.assertEqual(self.module.read_text(), "base = 1\n")


if __name__ == "__main__":
    unittest.main()
