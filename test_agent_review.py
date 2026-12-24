"""Regression cases derived from real multi-file and single-file proposals."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import axiom_agent as agent
from axiom_review import review_changes


class ReviewTests(unittest.TestCase):
    def test_python_json_and_static_exports_are_checked_without_execution(self):
        path, package = Path("store/util.py"), Path("store/__init__.py")
        original = {path: b"x = 1", package: b""}
        for candidate, problem in [
            ({path: b"return 1"}, "outside function"),
            ({Path("options.json"): b'{"key":}'}, "options.json"),
            ({path: b"def total():\n    subtotal = subtotal()\n    return subtotal"}, "shadows"),
            ({path: b"x = 2", package: b"from .util import total"}, "does not define"),
        ]:
            with self.subTest(problem=problem), self.assertRaisesRegex(ValueError, problem):
                review_changes(original, candidate)
        review_changes(original, {
            path: b"def total(cost):\n    cost = cost()\n    return cost\nraise RuntimeError()",
            package: b"from .util import total",
        })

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


if __name__ == "__main__":
    unittest.main()
