"""The reviewed diff, the written bytes and the files restored by undo must agree."""

from contextlib import ExitStack, nullcontext, redirect_stderr, redirect_stdout
import fcntl
import io
import json
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import axiom_agent as agent
import axiom_code as code
import axiom_patch as proposals


class ProposalTests(unittest.TestCase):
    def setUp(self):
        controls = ExitStack()
        self.addCleanup(controls.close)
        base = Path(controls.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.root = base / "test project"
        self.root.mkdir()
        self.store = base / "private"
        controls.enter_context(patch.object(proposals, "STORE", self.store))
        self.stdout = controls.enter_context(redirect_stdout(io.StringIO()))
        self.stderr = controls.enter_context(redirect_stderr(io.StringIO()))
        self.a, self.b = self.root / "price.py", self.root / "tax.py"
        self.a.write_bytes(b"price = 100")
        self.a.chmod(0o755)
        self.b.write_bytes(b"tax = 20\r\n")
        self.originals = {self.a: self.a.read_bytes(), self.b: self.b.read_bytes()}
        self.changed = {self.a: b"price = 105\n", self.b: b"tax = 21\r\n"}
        self.new = self.root / "pkg" / "data" / "rate.py"

    def save(self, *, new=False):
        if new:
            self.originals[self.new] = None
            self.changed[self.new] = b"rate = 0.2\n"
        return proposals.save_proposal(self.root, self.originals, self.changed)

    def command(self, action, digest, *args):
        return proposals.main([action, str(self.root), digest, *args])

    def test_round_trip_preserves_bytes_and_mode_and_does_not_run_inference(self):
        digest = self.save()
        self.assertRegex(digest, "^[0-9a-f]{64}$")
        self.assertEqual(self.save(), digest)
        self.assertEqual(self.store.stat().st_mode & 0o777, 0o700)
        self.assertEqual((self.store / f"{digest}.json").stat().st_mode & 0o777, 0o600)
        with patch("axiom.runtime.backend.make_mlx_backend", side_effect=AssertionError):
            self.assertEqual(self.command("show", digest), 0)
            self.assertIn("-price = 100\n\\ No newline at end of file\n+price = 105", self.stdout.getvalue())
            self.assertEqual(self.command("undo", digest), 2)
            self.assertEqual(self.command("apply", digest), 0)
            self.assertEqual(self.command("apply", digest), 2)
            self.assertEqual({p: p.read_bytes() for p in self.changed}, self.changed)
            self.assertEqual(self.a.stat().st_mode & 0o777, 0o755)
            self.assertEqual(self.command("undo", digest), 0)
            self.assertEqual({p: p.read_bytes() for p in self.originals}, self.originals)
            self.assertEqual(self.a.stat().st_mode & 0o777, 0o755)
            self.assertEqual(self.command("undo", digest), 2)

    def test_stale_or_replaced_project_mode_and_content_do_not_partially_apply(self):
        digest = self.save(new=True)
        other = self.root.parent / "copy"
        other.mkdir()
        self.assertEqual(proposals.main(["apply", str(other), digest]), 2)
        self.b.chmod(0o777)
        self.assertEqual(self.command("apply", digest), 2)
        self.b.chmod(0o644)
        self.b.write_text("owner edit")
        self.assertEqual(self.command("apply", digest), 2)
        self.assertEqual(self.a.read_bytes(), self.originals[self.a])
        self.assertEqual(self.b.read_text(), "owner edit")
        self.assertFalse((self.root / "pkg").exists())

    def test_reconcile_requires_a_complete_external_revert_and_keeps_project_files(self):
        digest = self.save(new=True)
        receipt = self.store / f"{digest}.applied"
        self.assertEqual(self.command("reconcile", digest), 2)
        self.assertEqual(self.command("apply", digest), 0)
        state = receipt.read_bytes()
        self.a.write_bytes(self.originals[self.a])
        self.assertEqual(self.command("reconcile", digest), 2)
        self.b.write_bytes(self.originals[self.b])
        self.assertEqual(self.command("reconcile", digest), 2)
        self.new.unlink()
        self.a.chmod(0o644)
        self.assertEqual(self.command("reconcile", digest), 2)
        self.a.chmod(0o755)
        self.assertEqual(self.save(new=True), digest)
        self.assertEqual(self.command("apply", digest), 2)
        self.assertEqual(receipt.read_bytes(), state)
        self.assertEqual(self.command("reconcile", digest), 0)
        self.assertFalse(receipt.exists())
        self.assertTrue(self.new.parent.is_dir())
        self.assertFalse(self.new.exists())
        self.assertEqual(self.a.read_bytes(), self.originals[self.a])
        self.assertEqual(self.b.read_bytes(), self.originals[self.b])
        self.assertEqual(self.command("apply", digest), 0)
        self.assertEqual(self.command("undo", digest), 0)

    def test_reconcile_uses_the_lock_and_rejects_damaged_receipts(self):
        digest = self.save()
        self.assertEqual(self.command("apply", digest), 0)
        for path, data in self.originals.items():
            path.write_bytes(data)
        receipt = self.store / f"{digest}.applied"
        with proposals._private_file(self.store / ".lock", create=True) as fd:
            fcntl.flock(fd, fcntl.LOCK_EX)
            self.assertEqual(self.command("reconcile", digest), 2)
        self.assertTrue(receipt.exists())
        receipt.write_text("{}")
        self.assertEqual(self.command("reconcile", digest), 2)
        self.assertEqual(receipt.read_text(), "{}")

    def test_successful_check_rewriting_a_created_target_stops_later_checks(self):
        digest = self.save(new=True)
        def change(*args, **kwargs):
            self.new.write_text("external = True\n")
            return 0, "OK"
        with patch.object(proposals, "run_test", side_effect=change) as checks:
            self.assertEqual(self.command("apply", digest, "--test", "first", "--test", "second"), 2)
        checks.assert_called_once_with(self.root, ["first"], capture=True)
        self.assertIn("pkg/data/rate.py changed", self.stderr.getvalue())
        self.assertEqual(self.command("undo", digest), 2)
        self.assertEqual(self.new.read_text(), "external = True\n")

    def test_rejects_modified_oversized_or_linked_proposal(self):
        digest = self.save()
        path = self.store / f"{digest}.json"
        raw = path.read_bytes()
        path.write_bytes(raw.replace(b"105", b"106"))
        self.assertEqual(self.command("apply", digest), 2)
        self.assertIn("contents changed", self.stderr.getvalue())
        path.write_bytes(b"x" * (proposals.MAX_PROPOSAL_BYTES + 1))
        self.assertEqual(self.command("apply", digest), 2)
        path.rename(self.store / "other")
        path.symlink_to(self.store / "other")
        self.assertEqual(self.command("apply", digest), 2)
        self.assertEqual(self.command("apply", "../" + digest), 2)
        self.assertEqual(self.a.read_bytes(), self.originals[self.a])

    def test_target_and_store_symlinks_are_rejected(self):
        self.store.symlink_to(self.root)
        with self.assertRaises(ValueError):
            self.save()
        self.store.unlink()
        digest = self.save()
        self.b.rename(self.root / "other")
        self.b.symlink_to(self.root / "other")
        self.assertEqual(self.command("apply", digest), 2)
        self.assertEqual(self.a.read_bytes(), self.originals[self.a])

    def test_control_characters_do_not_hide_changes(self):
        self.assertNotEqual(proposals.render_diff(self.root, self.originals, {self.a: b"text\r\n"}),
                            proposals.render_diff(self.root, self.originals, {self.a: "text␍\n".encode()}))
        for control in ("\r", "\x1b", "\u2066", "\u202e", "\u200b", "\u2028"):
            with self.subTest(control=control), self.assertRaises(ValueError):
                proposals.render_diff(self.root, self.originals, {self.a: f"a{control}b".encode()})
            with self.assertRaises(ValueError):
                proposals.new_target(self.root, f"a{control}b.py")

    def test_failed_test_does_not_generate_a_repair_or_run_later_checks(self):
        digest = self.save()
        self.assertEqual(self.command("apply", digest, "--test", "true", "--test", "''"), 2)
        self.assertEqual(self.a.read_bytes(), self.originals[self.a])
        self.assertEqual(self.command("apply", digest, "--test", "true", "--test", "false",
                                      "--test", "touch unexpected"), 1)
        self.assertFalse((self.root / "unexpected").exists())
        self.assertEqual(self.a.read_bytes(), self.changed[self.a])
        self.assertEqual(self.command("undo", digest), 0)
        with self.assertRaises(ValueError):
            proposals.parse_tests(["true"] * 6)

    def test_copyable_commands_point_to_the_installed_launcher(self):
        with patch.object(Path, "cwd", return_value=self.root):
            self.save()
            self.assertIn(str(proposals.ROOT / "axiom"), self.stdout.getvalue())

    def test_new_file_requires_opt_in_and_never_replaces_existing_paths(self):
        for name in ("../x.py", ".git/x.py", "secrets.json", ".github/actions.yaml",
                     "local/x.py", "Unknown.bin", "x//y.py", "x\n.py", "price.py"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                proposals.new_target(self.root, name)
        edit = [{"path": "pkg/data/rate.py", "old": "", "new": "rate = 0.2\n"}]
        with self.assertRaises(ValueError):
            agent.apply_edits(self.root, edit)
        with self.assertRaises(ValueError):
            agent.agent(None, None, None, self.root, "add", allow_create=True, apply=True)
        digest = self.save(new=True)
        (self.root / "pkg").symlink_to(self.root.parent)
        self.assertEqual(self.command("apply", digest), 2)
        (self.root / "pkg").unlink()
        self.new.parent.mkdir(parents=True)
        self.new.write_text("mine")
        self.assertEqual(self.command("apply", digest), 2)
        self.assertEqual(self.new.read_text(), "mine")
        self.assertEqual(self.a.read_bytes(), self.originals[self.a])

    def test_undo_requires_match_and_leaves_user_files_intact(self):
        digest = self.save(new=True)
        self.assertEqual(self.command("apply", digest), 0)
        self.new.write_bytes(b"modified")
        self.assertEqual(self.command("undo", digest), 2)
        self.assertEqual(self.a.read_bytes(), self.changed[self.a])
        self.new.write_bytes(self.changed[self.new])
        user_file = self.new.parent.parent / "notes.md"
        user_file.write_text("keep")
        self.assertEqual(self.command("undo", digest), 0)
        self.assertFalse(self.new.parent.exists())
        self.assertEqual(user_file.read_text(), "keep")

    def test_identical_user_replacement_is_not_removed_by_undo(self):
        digest = self.save(new=True)
        self.assertEqual(self.command("apply", digest), 0)
        self.new.rename(self.new.with_suffix(".bak"))
        self.new.write_bytes(self.changed[self.new])
        self.new.chmod(0o600)
        self.assertEqual(self.command("undo", digest), 2)
        self.assertEqual(self.new.read_bytes(), self.changed[self.new])
        self.assertIn("replaced", self.stderr.getvalue())

    def test_create_collision_after_staging_rolls_back_earlier_targets(self):
        digest = self.save(new=True)
        link = proposals.os.link

        def race(source, target):
            if target == self.new:
                target.write_text("owner edit")
            return link(source, target)

        with patch.object(proposals.os, "link", side_effect=race):
            self.assertEqual(self.command("apply", digest), 2)
        self.assertEqual(self.new.read_text(), "owner edit")
        self.assertEqual(self.a.read_bytes(), self.originals[self.a])
        self.assertEqual(self.b.read_bytes(), self.originals[self.b])

    def test_failed_receipt_rolls_back_files_and_new_directories(self):
        digest = self.save(new=True)
        with patch.object(proposals, "_publish", side_effect=OSError("disk full")):
            self.assertEqual(self.command("apply", digest), 2)
        self.assertFalse((self.root / "pkg").exists())
        self.assertEqual(self.a.read_bytes(), self.originals[self.a])
        self.assertEqual(self.command("apply", digest), 0)
        original_unlink = Path.unlink
        def fail_receipt(path, *args, **kwargs):
            if path.suffix == ".applied":
                raise OSError("simulated receipt failure")
            return original_unlink(path, *args, **kwargs)
        with patch.object(Path, "unlink", fail_receipt):
            self.assertEqual(self.command("undo", digest), 2)
        self.assertEqual(self.new.read_bytes(), self.changed[self.new])
        self.assertEqual(self.command("undo", digest), 0)

    def test_held_or_unsafe_lock_does_not_block_or_apply(self):
        digest = self.save()
        lock = self.store / ".lock"
        with proposals._private_file(lock, create=True) as fd:
            fcntl.flock(fd, fcntl.LOCK_EX)
            self.assertEqual(self.command("apply", digest), 2)
        lock.unlink()
        lock.symlink_to(self.a)
        self.assertEqual(self.command("apply", digest), 2)
        self.assertEqual(self.a.read_bytes(), self.originals[self.a])

    def test_agent_saves_a_combined_existing_and_new_file_preview(self):
        actions = iter([{"tool": "read", "path": "price.py"}, {"tool": "patch", "edits": [
            {"path": "price.py", "old": "100", "new": "105"},
            {"path": "pkg/data/rate.py", "old": "", "new": "rate = 0.2\n"}]}])
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = [1, 2, 3]
        def generate(*args, **kwargs):
            yield SimpleNamespace(text=json.dumps(next(actions)), finish_reason="stop")
        self.assertEqual(agent.agent(None, tokenizer, generate, self.root, "update price and add rate",
                                     save=True, allow_create=True), 0)
        self.assertFalse(self.new.exists())
        digest = re.search(r"Proposal: ([0-9a-f]{64})", self.stdout.getvalue()).group(1)
        self.assertEqual(self.command("apply", digest), 0)
        self.assertEqual(self.a.read_text(), "price = 105")
        self.assertEqual(self.new.read_text(), "rate = 0.2\n")

    def test_code_does_not_store_a_preview_without_explicit_request(self):
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = [1, 2, 3]
        def generate(*args, **kwargs):
            yield SimpleNamespace(text="\x60\x60\x60py\nprice = 105\n\x60\x60\x60", finish_reason="stop")
        backend = (lambda: (None, tokenizer), None, generate)
        args = ["code", str(self.root), self.a.name, "update price"]
        planner = Mock()
        planner.return_value.check.return_value = SimpleNamespace(status="ok", prefill_step_size=128)
        for options in ([], ["--save-proposal"]):
            with patch.object(sys, "argv", [*args, *options]), \
                    patch.object(code, "model_session", return_value=nullcontext()), \
                    patch.object(code, "Planner", return_value=planner), \
                    patch("axiom_models.resolve_model_path", return_value=("demo", self.root, {"max_context": 8192})), \
                    patch("axiom.runtime.backend.make_mlx_backend", return_value=backend):
                self.assertEqual(code.main(), 0, self.stderr.getvalue())
            self.assertEqual(self.store.exists(), bool(options))
        self.assertEqual(self.a.read_bytes(), self.originals[self.a])
        digest = re.search(r"Proposal: ([0-9a-f]{64})", self.stdout.getvalue()).group(1)
        self.assertEqual(self.command("apply", digest), 0)
        self.assertEqual(self.a.read_bytes(), self.changed[self.a])


if __name__ == "__main__":
    unittest.main()
