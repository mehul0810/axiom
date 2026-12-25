"""Dataset integrity, ownership and checkpoint recovery for axiom train."""
from contextlib import ExitStack
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tuning import cli, train, adapters, datasets, session


class TrainingSessionTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(TemporaryDirectory())).resolve()
        stack.enter_context(patch.object(datasets, "ROOT", root / "training"))
        stack.enter_context(patch.object(adapters, "STORAGE", root / "adapters"))
        self.folder = datasets.directory("runs", "trial")
        self.folder.mkdir(parents=True)
        self.state = dict(config=dict(run="trial", dataset="example", steps=3), completed=0)
        self.write_state()

    def write_state(self):
        session._atomic(self.folder / "state.json", datasets.serialize(self.state))

    def test_profile_names_and_recovery(self):
        with self.assertRaisesRegex(ValueError, "prepare --dataset plans-v1"):
            datasets.validate("plans-v1")
        for name, profile in (("plans-v1", "reason-v1"), ("reason-v1", "plans-v1")):
            with self.assertRaisesRegex(ValueError, "matching profile"):
                datasets.prepare(name, profile)
        self.assertEqual(datasets.prepare("plans-v1")["profile"], "plans-v1")
        self.assertEqual(datasets.validate("plans-v1")[1]["profile"], "plans-v1")
        datasets.directory("datasets", "plans-v1").rename(datasets.directory("datasets", "reason-v1"))
        with self.assertRaisesRegex(ValueError, "matching profile"):
            datasets.validate("reason-v1")

    def test_frozen_reason_v1_manifest(self):
        _, manifest = datasets.build()
        self.assertEqual(datasets.digest(datasets.serialize(manifest)),
                         "c7ad2de1b465354709a8700da9260ed93e524545dd56fd47d70eecaf6719a6d0")

    def test_original_snapshot_required_even_if_local_checksums_are_updated(self):
        manifest = datasets.prepare("example")
        splits, verified = datasets.validate("example")
        self.assertEqual(verified, manifest)
        with self.assertRaisesRegex(ValueError, "already exists"):
            datasets.prepare("example")
        folder = datasets.directory("datasets", "example")
        rows = splits["train"]
        rows[0]["answer"] += "changed"
        (folder / "train.json").write_bytes(datasets.serialize(dict(rows=rows)))
        with self.assertRaisesRegex(ValueError, "Changed train"):
            datasets.validate("example")
        manifest["splits"]["train"]["sha256"] = datasets.digest(datasets.serialize(rows))
        (folder / "manifest.json").write_bytes(datasets.serialize(manifest))
        with self.assertRaisesRegex(ValueError, "manifest"):
            datasets.validate("example")

    def test_disjoint_prompts_families_and_templates(self):
        def row(question, family):
            return dict(prompt=question, answer="1", family=family)
        splits = dict(train=[row("Count 12", "one")], valid=[row("Total 4", "two")])
        with patch.object(datasets, "COUNTS", dict(train=1, valid=1)):
            with self.assertRaisesRegex(ValueError, "reserved"):
                datasets.check_splits(splits, ["COUNT 12?"])
            for other in (row("Count 99", "two"), row("Other", "one")):
                with self.assertRaisesRegex(ValueError, "overlap"):
                    datasets.check_splits(dict(splits, valid=[other]), [])

    def test_reject_link_and_traversal(self):
        with self.assertRaisesRegex(ValueError, "dataset name"):
            datasets.prepare("../escape")
        (self.folder.parent / "link").symlink_to(self.folder)
        with self.assertRaisesRegex(ValueError, "linked"):
            session.status("link")

    def test_run_reservation_and_exclusive_writer(self):
        with session._owner(self.folder):
            self.assertEqual(session.status("trial")["status"], "running")
        self.assertEqual(session.status("trial")["status"], "resumable")
        with self.assertRaisesRegex(ValueError, "already exists"):
            session.execute("trial", dataset="example", steps=2)
        with self.assertRaisesRegex(ValueError, "Complete training"):
            cli.dispatch(SimpleNamespace(action="evaluate", run="trial"))
        with patch.object(train, "model_session"), patch.object(train, "plan_model"), patch.object(
                train, "resolve_model_path", return_value=("key", None, dict(pinned_eval=True, revision="a", size=1))):
            with self.assertRaisesRegex(ValueError, "reserved"):
                train.run("trial", "reasoning")

    def test_resume_refuses_drift_before_loading(self):
        with patch.object(datasets, "validate", return_value=({}, {})), patch.object(
                session, "resolve_model_path", return_value=("key", None, dict(pinned_eval=True, revision="a", size=1))
                ), patch.object(session, "_config", return_value=dict(steps=3)), patch.object(
                session, "model_session"), patch.object(session, "plan_model"):
            with self.assertRaisesRegex(ValueError, "settings changed"):
                session.execute("trial")
            with self.assertRaisesRegex(ValueError, "Pause"):
                session.execute("trial", pause_after=3)

    def test_corrupted_checkpoint_or_zeroed_progress(self):
        self.state.update(completed=1, slot=0, checkpoint_sha256=datasets.digest(b"original"),
                          update_seconds=2, validation_before=1, train_loss=1, trainable_parameters=2,
                          encoded_sha256="hash")
        self.write_state()
        path = self.folder / "checkpoint-0.safetensors"
        path.write_bytes(b"original")
        self.assertEqual(session.status("trial")["completed"], 1)
        path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "checksum"):
            session.status("trial")
        self.state.update(completed=0)
        self.write_state()
        with self.assertRaisesRegex(ValueError, "step zero"):
            session.execute("trial")

    @unittest.skipUnless(os.environ.get("AXIOM_TEST_CACHE_GPU") == "1", "needs MLX")
    def test_saved_adam_matches_uninterrupted_next_step(self):
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim

        def pair():
            model = nn.Linear(3, 2)
            adam = optim.Adam(learning_rate=train.LR)
            adam.init(model.trainable_parameters())
            return model, adam

        a, b = pair(), pair()
        a[1].update(a[0], a[0].trainable_parameters())
        buf = io.BytesIO()
        mx.save_safetensors(buf, session._tensors(*a))
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            session._restore(buf.getvalue(), *b, 2)
        session._restore(buf.getvalue(), *b, 1)
        for model, adam in (a, b):
            adam.update(model, model.trainable_parameters())
        left, right = session._tensors(*a), session._tensors(*b)
        self.assertEqual(left.keys(), right.keys())
        for key in left:
            self.assertTrue(mx.array_equal(left[key], right[key]).item(), key)
