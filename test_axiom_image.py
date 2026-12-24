"""Exercise image selection and publication without model weights or a GPU."""

import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import axiom_image
import axiom_image_models


class ImageTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        locks = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch("axiom_resources.ROOT", locks))
        self.enterContext(patch("axiom_resources.memory_sample", return_value=(65, 0)))
        self.enterContext(patch("axiom_resources._power", return_value=("nominal", False)))
        self.enterContext(patch("axiom_resources._load", return_value=0))
        self.output = self.root / "preview.png"
        self.folder = self.root / "snapshot"
        self.folder.mkdir()
        self.resolve = Mock(return_value=("klein-q4", self.folder, {"bits": 4}))
        self.model = Mock(bits=4)
        self.constructor = Mock(return_value=self.model)
        self.saver = Mock()
        self.pixels = self.model.generate_image.return_value.image
        self.pixels.save.side_effect = lambda stream, format: stream.write(b"fixture")
        self.reader = MagicMock()
        self.decoded = self.reader.open.return_value.__enter__.return_value
        self.decoded.size = (512, 512)
        self.modules = {
            "mflux.models.flux2.variants": SimpleNamespace(Flux2Klein=self.constructor),
            "mflux.models.z_image.variants": SimpleNamespace(ZImage=self.constructor),
            "mflux.callbacks.instances.memory_saver": SimpleNamespace(MemorySaver=self.saver),
            "PIL": SimpleNamespace(Image=self.reader),
        }

    def image(self, *args):
        self.out, self.err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(self.out), contextlib.redirect_stderr(self.err), \
             patch.dict(os.environ, HF_HUB_OFFLINE="0"), patch.dict(sys.modules, self.modules), \
             patch.object(axiom_image, "IMAGES", self.root / "images"), \
             patch.object(axiom_image.axiom_models, "resolve_model_path", self.resolve):
            return axiom_image.main(list(args))

    def test_default_resolves_locally_and_records_random_seed(self):
        def load(**kwargs):
            for flag in ("HF_HUB_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "HF_HUB_DISABLE_IMPLICIT_TOKEN"):
                self.assertEqual(os.environ[flag], "1")
            return self.model

        self.constructor.side_effect = load
        with patch.object(axiom_image.secrets, "randbits", return_value=71):
            self.assertEqual(self.image("ink drawing"), 0, self.err.getvalue())
        self.resolve.assert_called_once_with(None, capability="image")
        self.constructor.assert_called_once_with(model_path=str(self.folder))
        self.saver.assert_called_once_with(self.model, keep_transformer=False)
        self.model.callbacks.register.assert_called_once_with(self.saver.return_value)
        self.model.generate_image.assert_called_once_with(
            prompt="ink drawing", seed=71, width=512, height=512, num_inference_steps=4, guidance=1.0,
        )
        self.decoded.verify.assert_called_once()
        self.decoded.load.assert_called_once()
        self.assertEqual((self.root / "images" / "axiom-71.png").read_bytes(), b"fixture")
        self.assertIn("klein-q4", self.out.getvalue())
        self.assertIn("seed 71", self.out.getvalue())

    def test_explicit_model_seed_zero_and_rectangle(self):
        self.resolve.return_value = ("klein-q8", self.folder, {"bits": 8})
        self.model.bits = 8
        self.decoded.size = (768, 384)
        rc = self.image("lake", "--model", "klein-q8", "--seed", "0", "--output", str(self.output),
                        "--width", "768", "--height", "384")
        self.assertEqual(rc, 0, self.err.getvalue())
        self.resolve.assert_called_once_with("klein-q8", capability="image")
        self.model.generate_image.assert_called_once_with(
            prompt="lake", seed=0, width=768, height=384, num_inference_steps=4, guidance=1.0,
        )
        self.assertEqual(self.output.read_bytes(), b"fixture")

    def test_invalid_request_stops_before_model_lookup(self):
        for args in ((" ",), ("a" * 4097,), ("x", "--seed", "-1"), ("x", "--seed", "4294967296"),
                     ("x", "--steps", "0"), ("x", "--steps", "101"), ("x", "--guidance", "nan"),
                     ("x", "--guidance", "21"), ("x", "--guidance", "-1"),
                     ("x", "--width", "240"), ("x", "--height", "1040"), ("x", "--width", "513")):
            with self.subTest(args=args), self.assertRaises(SystemExit) as raised:
                self.image(*args)
            self.assertEqual(raised.exception.code, 2)
        for target in (self.root / "preview.jpg", self.root / "missing" / "preview.png"):
            self.assertNotEqual(self.image("x", "--output", str(target)), 0)
        self.resolve.assert_not_called()

    def test_diffusers_and_command_overrides(self):
        self.resolve.return_value = ("sd15", self.folder, {"repo": "artist/sd", "backend": "diffusers",
                                                          "family": "sd", "size": 3 * 1024**3})
        with patch("axiom_diffusers.generate", return_value=self.pixels) as generate:
            rc = self.image("sunrise", "--seed", "7", "--model", "sd15", "--steps", "6", "--guidance", "0")
            self.assertEqual(rc, 0, self.err.getvalue())
            generate.assert_called_once_with(self.folder, "sd", "sunrise", seed=7, width=512, height=512,
                                             steps=6, guidance=0.0)
        self.constructor.assert_not_called()

    def test_resolution_can_exceed_16_gib_budget_before_loading(self):
        self.resolve.return_value = ("large", self.folder, {"bits": 8, "size": 7 * 1024**3})
        with patch("axiom_resources.unified_memory_gb", return_value=16):
            axiom_image_models.check_memory(7 * 1024**3)
            self.assertEqual(self.image("sunrise", "--width", "1024", "--height", "1024"), 1)
        self.assertIn("12 GiB budget", self.err.getvalue())
        self.constructor.assert_not_called()

    def test_distilled_models_reject_unsupported_guidance_before_loading(self):
        for family in ("flux2-klein-4b", "z-image-turbo"):
            self.resolve.return_value = ("custom", self.folder, {"family": family, "bits": 4})
            with self.subTest(family=family):
                self.assertEqual(self.image("lake", "--guidance", "5"), 1)
                self.assertIn("requires --guidance", self.err.getvalue())
        self.constructor.assert_not_called()
        self.assertEqual(self.image("lake", "--steps", "7"), 0, self.err.getvalue())
        self.assertEqual(self.model.generate_image.call_args.kwargs["num_inference_steps"], 7)

    def test_missing_model_and_wrong_quantization_never_generate(self):
        self.resolve.side_effect = ValueError("Model is not installed.")
        self.assertNotEqual(self.image("x"), 0)
        self.assertIn("not installed", self.err.getvalue())
        self.constructor.assert_not_called()
        self.resolve.side_effect = None
        self.model.bits = 8
        self.assertNotEqual(self.image("x"), 0)
        self.assertIn("4-bit", self.err.getvalue())
        self.model.generate_image.assert_not_called()

    def test_output_cannot_break_an_archived_rollback(self):
        with patch.object(axiom_image.axiom_models, "LOCAL", self.root):
            folder = self.root / "model-archive" / "retained" / "snapshot"
            folder.mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "model directories"):
                axiom_image._destination(folder / "preview.png", 1)

    def test_existing_output_and_dangling_link_are_untouched(self):
        self.output.write_bytes(b"original")
        link = self.root / "link.png"
        link.symlink_to(self.root / "missing")
        for path in (self.output, link):
            self.assertNotEqual(self.image("x", "--output", str(path)), 0)
        self.assertEqual(self.output.read_bytes(), b"original")
        self.assertTrue(link.is_symlink())
        self.assertFalse(link.exists())
        self.resolve.assert_not_called()

    def test_concurrent_writer_keeps_the_name(self):
        def render(**kwargs):
            self.output.write_bytes(b"other writer")
            return SimpleNamespace(image=self.pixels)

        self.model.generate_image.side_effect = render
        self.assertNotEqual(self.image("x", "--output", str(self.output)), 0)
        self.assertEqual(self.output.read_bytes(), b"other writer")
        self.assertEqual(set(self.root.iterdir()), {self.output, self.folder})
        self.assertFalse(self.out.getvalue())

    def test_bad_dimensions_or_decode_error_leaves_no_output(self):
        self.decoded.size = (256, 256)
        self.assertNotEqual(self.image("x", "--output", str(self.output)), 0)
        self.assertIn("512x512", self.err.getvalue())
        self.decoded.size = (512, 512)
        self.decoded.load.side_effect = OSError("invalid PNG")
        self.assertNotEqual(self.image("x", "--output", str(self.output)), 0)
        self.assertIn("invalid PNG", self.err.getvalue())
        self.assertEqual(list(self.root.iterdir()), [self.folder])
        self.assertFalse(self.out.getvalue())

    def test_truncated_png_never_published(self):
        self.decoded.verify.side_effect = OSError("truncated PNG")
        self.assertNotEqual(self.image("x", "--output", str(self.output)), 0)
        self.assertIn("truncated PNG", self.err.getvalue())
        self.assertEqual(list(self.root.iterdir()), [self.folder])


if __name__ == "__main__":
    unittest.main()
