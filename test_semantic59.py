"""Repository reranking is optional, local, and subordinate to existing evidence."""
from contextlib import nullcontext
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import axiom_agent as agent
import axiom_project as project
from axiom.runtime import orchestration, semantic


class SentenceTests(unittest.TestCase):
    def test_normalized_bounded_batch_on_stdin_only(self):
        helper = Path(__file__).resolve()
        row = struct.pack("<512f", 3, 4, *([0] * 510))
        with patch.object(sys, "platform", "darwin"), patch.object(semantic, "HELPER", helper), \
                patch.object(subprocess, "run") as run:
            run.return_value.stdout = row * 2
            q, c = semantic.embeddings(["ItemCount\nitem_count", "a" * 4096])
            self.assertEqual(q[:2], [0.6, 0.8])
            self.assertEqual(q, c)
            self.assertEqual(run.call_args.args, ([str(helper)],))
            self.assertEqual(run.call_args.kwargs["input"], b"item count\n" + b"a" * 384 + b"\n")
            self.assertIsNone(semantic.embeddings(["123"]))
            self.assertIsNone(semantic.embeddings(["item"] * 34))
            run.assert_called_once()
            for bad in (row[:32], row * 2, bytes(len(row)), struct.pack("<f", float("nan")) + row[4:]):
                run.return_value.stdout = bad
                self.assertIsNone(semantic.embeddings(["task"]))
            run.side_effect = subprocess.TimeoutExpired("embed", 2)
            self.assertIsNone(semantic.embeddings(["task"]))

    def test_fallback_for_missing_or_untrusted_binary(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(sys, "platform", "darwin"), \
                patch.object(subprocess, "run") as run, \
                patch.object(semantic, "HELPER", Path(directory).resolve() / "embed") as helper:
            self.assertIsNone(semantic.embeddings(["task"]))
            helper.symlink_to(Path(__file__).resolve())
            self.assertIsNone(semantic.embeddings(["task"]))
            run.assert_not_called()

    def test_rank_routes_and_abstains_on_unavailable_or_invalid_ane_results(self):
        rows = [[1., 0.], [0., 1.], [1., 0.], [1., 0.]]
        labels = ["first", "second", "third"]
        score = Mock(return_value=[0., 1., 1.])
        with patch.object(semantic, "embeddings", return_value=rows) as encode, \
                patch.dict(sys.modules, {"axiom.runtime.ane": SimpleNamespace(context_scores=score)}):
            self.assertIsNone(semantic.rank("task", labels, "off"))
            self.assertIsNone(semantic.rank("task", labels * 11, "ane"))
            encode.assert_not_called()
            self.assertEqual(semantic.rank("task", labels, "semantic"), [1, 2, 0])
            score.assert_not_called()
            self.assertEqual(semantic.rank("task", labels, "ane"), [1, 2, 0])
            score.assert_called_once_with(rows[0], rows[1:])
            for bad in (None, [0.], [1., float("nan"), 0.], [1., -2., 0.]):
                score.return_value = bad
                self.assertIsNone(semantic.rank("task", labels, "ane"))
            score.side_effect = RuntimeError("unavailable")
            self.assertIsNone(semantic.rank("task", labels, "ane"))


class SelectionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def write(self, name, contents):
        path = self.root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(contents)
        return name

    def items(self, count=8):
        return [self.write(f"item_{i:02}.py", f"def item_{i:02}(): return 'hidden' # private")
                for i in range(count)]

    @staticmethod
    def reverse(task, labels, mode, *, allowed=None):
        return list(reversed(range(len(labels))))

    def test_only_permitted_bounded_lexical_ties_reach_the_scorer(self):
        files = self.items(40)
        for name in ("local/item.py", "item_config.py", "secrets.py", "vendor/item.py", ".git/item.py"):
            files.insert(0, self.write(name, "def hidden_item(): pass"))
        self.write("source.txt", "def hidden_item(): pass")
        (self.root / "item.py").symlink_to(self.root / "source.txt")
        files.insert(0, "item.py")
        task = "Change item quantities"
        with patch.object(semantic, "rank", side_effect=self.reverse) as rank:
            original = project.project_context(self.root, task, files=files)
            rank.assert_not_called()
            base, proposed = project.project_choices(self.root, task, files=files, mode="ane")
            rank.assert_called_once()
            self.assertEqual(rank.call_args.args, (task, [f"item_{i:02} item_{i:02}" for i in range(32)], "ane"))
        self.assertEqual(original, base)
        self.assertIn("item_00.py", base)
        self.assertIn("item_31.py", proposed)
        self.assertNotIn("item_00.py", proposed)
        self.assertEqual(len(proposed), len(base))

    def test_preserves_path_definition_linked_test_and_stronger_partial_match(self):
        files = self.items() + [self.write("target.py", "def compute_total(): pass"),
                               self.write("linked.py", "import target"),
                               self.write("direct.py", "def calculate_tax(): pass"),
                               self.write("item_tax.py", "def item_tax(): pass")]
        task = "Fix calculate_tax() item tax in target.py"
        with patch.object(semantic, "rank", side_effect=self.reverse) as rank:
            base, proposed = project.project_choices(self.root, task, files=files, mode="semantic")
            self.assertEqual(len(rank.call_args.args[1]), 8)
        self.assertEqual(base.split("item_00.py")[0], proposed.split("item_07.py")[0])
        self.assertIn("linked.py", proposed)
        self.assertIn("item_tax.py", proposed)
        self.assertIn("direct.py", proposed)

    def test_never_extends_or_truncates_hints(self):
        files = self.items(6)
        with patch.object(semantic, "rank", side_effect=self.reverse):
            with patch.object(project, "MAX_CONTEXT_CHARS", 155):
                self.assertIsNone(project.project_choices(self.root, "item", files=files, mode="ane")[1])
            files.append(self.write("item_extension_longer.py", "def item_extension_longer(): pass"))
            self.assertIsNone(project.project_choices(self.root, "item", files=files, mode="ane")[1])

    def test_prompt_checks_final_token_count_and_preserves_the_tool_read_and_repair(self):
        events = [{"role": "user", "content": "Tool result: preserved"}]

        def encode(messages, **kwargs):
            self.assertTrue(kwargs["sanitize_control_tokens"])
            text = "\n".join(m["content"] for m in messages)
            return list(text.replace("EXP", "EXPENSIVE").encode())

        tokenizer = SimpleNamespace(apply_chat_template=encode)

        def render(proposed, limit=8192):
            ids, kept = agent.make_prompt(tokenizer, "task", events, repair_text="failure proof",
                                          hints="BASE", proposed_hints=proposed, project_files=["item.py"],
                                          context_limit=limit, output_tokens=1)
            self.assertEqual(kept, events)
            return bytes(ids)

        base = render(None)
        self.assertEqual(render("EXP"), base)
        alternate = render("NEW")
        self.assertEqual(alternate, base.replace(b"BASE", b"NEW"))
        self.assertIn(b"Tool result: preserved", alternate)
        self.assertIn(b"failure proof", alternate)
        without_reminder = len(base.partition(b"\nReturn one JSON action")[0])
        self.assertEqual(render("EXP", without_reminder + 1), render(None, without_reminder + 1))
        trimmed = render("NEW", without_reminder)
        self.assertEqual(trimmed, render(None, without_reminder))
        self.assertNotIn(b"BASE", trimmed)
        self.assertIn(b"Tool result: preserved", trimmed)

    def test_agent_checks_eligibility_and_finishes_ranking_before_loading(self):
        self.items(3)
        cases = (
            ("", [], []),
            ("ane", [False], []),
            ("semantic", [True, True], ["check", "embed"]),
            ("ane", [True, True, True], ["check", "embed", "check", "score"]),
            ("ane", [True, False], ["check"]),
            ("ane", [True, True, False], ["check", "embed", "check"]),
        )
        for mode, permissions, expected in cases:
            events = []
            planner = Mock()
            planner.before_load.side_effect = lambda: events.append("check") or "fresh"

            def embed(texts):
                events.append("embed")
                return [[1.], [-1.], [0.], [1.]]

            def score(query, candidates):
                events.append("score")
                return [-1., 0., 1.]

            def load(*args):
                events.append("load")
                return (None,) * 4

            with patch.dict(os.environ, AXIOM_CONTEXT=mode), patch.object(agent, "Planner", return_value=planner), \
                    patch.object(agent, "resolve_model_path", return_value=("test", None, {"max_context": 8192})), \
                    patch.object(agent, "model_session", return_value=nullcontext("plan")), \
                    patch.object(orchestration, "allow_context", side_effect=permissions) as allow, \
                    patch.object(sys, "argv", ["agent", str(self.root), "Fix item"]), \
                    patch.object(agent, "load_backend", load), patch.object(agent, "check_snapshot"), \
                    patch.dict(sys.modules, {"axiom.runtime.ane": SimpleNamespace(context_scores=score)}), \
                    patch.object(semantic, "embeddings", embed), patch.object(agent, "agent", return_value=0) as run:
                self.assertEqual(agent.main(), 0)
                self.assertEqual([c.args for c in allow.call_args_list],
                                 [(mode, "fresh" if i else "plan") for i in range(len(permissions))])
                self.assertEqual(events, expected + (["check"] if expected else []) + ["load"])
                prepared = run.call_args.kwargs["prepared"]
                self.assertEqual(bool(prepared), bool(expected))
                if prepared:
                    self.assertEqual(bool(prepared[2]), all(permissions))

    def test_critical_pressure_during_embedding_stops_the_session(self):
        allowed = Mock(side_effect=[True, RuntimeError("critical pressure")])
        with patch.object(semantic, "embeddings", return_value=[[1.], [-1.], [1.]]), \
                self.assertRaisesRegex(RuntimeError, "critical pressure"):
            semantic.rank("item", ["cost", "value"], "ane", allowed=allowed)
