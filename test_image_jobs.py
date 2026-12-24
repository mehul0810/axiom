"""CLI and publication regressions with disposable inputs and no GPU."""

from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
import io
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import axiom_image as cli
from axiom_image_lora import stage_lora
import axiom_image_plan as jobs
from axiom_memory import GIB


class JobTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.dest = self.root / "results"
        self.dest.mkdir()
        self.target = self.dest / "test.png"
        self.spec = {"bits": 4, "family": "flux2-klein-4b", "size": 4 * GIB}
        self.resolve = self.enterContext(patch.object(cli.axiom_models, "resolve_model_path",
                                                      return_value=("test", self.root, self.spec)))
        self.enterContext(patch.dict(os.environ))
        self.enterContext(patch.object(cli, "IMAGES", self.root / "images"))
        self.enterContext(patch("axiom_resources.ROOT", self.root))
        self.memory = self.enterContext(patch("axiom_resources.memory_sample", return_value=(80, 0)))
        self.enterContext(patch("axiom_resources._power", return_value=("nominal", False)))
        self.enterContext(patch("axiom_resources._load", return_value=0))
        self.enterContext(patch("axiom_resources._working_set", return_value=None))
        self.enterContext(patch("axiom_resources.unified_memory_gb", return_value=16))
        self.render = Mock(side_effect=lambda seed: bytes([seed]))
        self.backend = self.enterContext(patch.object(jobs.axiom_mflux, "renderer", return_value=self.render))
        self.encode = self.enterContext(patch("axiom_image_output._stage_png",
                                               side_effect=lambda data, stream, size: stream.write(data)))

    def run_cli(self, *args):
        self.stdout = io.StringIO()
        self.stderr = io.StringIO()
        with redirect_stdout(self.stdout), redirect_stderr(self.stderr):
            return cli.main(list(map(str, args)))

    def batch(self, *options):
        return self.run_cli("lake", "--seed", 9, "--count", 2, "--output", self.target, *options)

    def test_invalid_combinations_stop_before_lookup(self):
        for args in ((), ("--input", "x"), ("lake", "--count", 9), ("lake", "--count", 0),
                     ("lake", "--count", 2, "--seed", 2**32 - 1), ("lake", "--negative-prompt", " "),
                     ("lake", "--lora-scale", 1), ("lake", "--lora", "file", "--lora-scale", "nan"),
                     ("lake", "--mask", "m"), ("lake", "--strength", 0.5), ("lake", "--outpaint"),
                     ("lake", "--input", "x", "--strength", "inf"), ("lake", "--input", "x", "--outpaint"),
                     ("lake", "--input", "x", "--reference", "y"), ("lake", "--upscale", 3),
                     ("--input", "x", "--upscale", 2, "--model", "unneeded"),
                     ("lake", "--reference", "1", "--reference", "2", "--reference", "3")):
            with self.subTest(args=args), self.assertRaises(SystemExit) as error:
                self.run_cli(*args)
            self.assertEqual(error.exception.code, 2)
        self.resolve.assert_not_called()

    def test_batch_loads_once_uses_consecutive_seeds_and_keeps_unrelated_files(self):
        self.target.write_bytes(b"unrelated")
        self.assertEqual(self.batch(), 0, self.stderr.getvalue())
        self.backend.assert_called_once()
        self.assertEqual(self.backend.call_args.kwargs["count"], 2)
        self.assertEqual(self.render.call_args_list, [call(9), call(10)])
        self.assertEqual(self.target.read_bytes(), b"unrelated")
        for index in (1, 2):
            file = self.dest / f"test-0{index}.png"
            self.assertEqual(file.read_bytes(), bytes([8 + index]))
            self.assertIn(str(file), self.stdout.getvalue())
            self.assertEqual(file.stat().st_mode & 0o077, 0)

    def test_preview_and_unsupported_features_never_load_weights(self):
        self.assertEqual(self.batch("--dry-run"), 0, self.stderr.getvalue())
        self.assertIn("12 GiB budget", self.stdout.getvalue())
        self.assertIn("test-02.png", self.stdout.getvalue())
        self.assertEqual(self.batch("--negative-prompt", "fog"), 1)
        self.assertEqual(self.batch("--power", "eco", "--width", 768, "--dry-run"), 1)
        self.assertIn("262144", self.stderr.getvalue())
        self.spec.update(backend="diffusers", family="sd", repo="test/sd")
        self.assertEqual(self.batch("--reference", "test"), 1)
        self.assertIn("Klein", self.stderr.getvalue())
        self.backend.assert_not_called()
        self.assertFalse(list(self.dest.iterdir()))

    def test_reference_and_adapter_memory_count_once_per_image(self):
        job = jobs.Job((512, 512), {}, reference_pixels=512 * 512)
        self.assertEqual(job.budget(self.spec, 1).required, 9 * GIB)
        self.spec["size"] = 7 * GIB
        self.assertEqual(job.budget(self.spec, 1).required, 12 * GIB)
        job.options["lora"] = Mock()
        job.options["lora"].stat.return_value.st_size = 2**20
        with self.assertRaisesRegex(ValueError, "budget"):
            job.budget(self.spec, 1)
        with self.assertRaisesRegex(ValueError, "references"):
            cli._check_plan(SimpleNamespace(profile="low", reason="eco"), job)

    def test_pressure_rise_between_seeds_aborts_unpublished_batch(self):
        self.memory.side_effect = [(65, 10), (65, 150)]
        with patch.object(sys, "platform", "darwin"):
            self.assertEqual(self.batch("--width", 768), 1)
        self.assertIn("swap", self.stderr.getvalue())
        self.render.assert_called_once_with(9)
        self.assertFalse(list(self.dest.iterdir()))

    def test_failure_or_interruption_on_second_seed_keeps_batch_private(self):
        for signal, status in ((ValueError("blocked"), 1), (KeyboardInterrupt(), 130)):
            self.render.side_effect = [b"first", signal]
            self.assertEqual(self.batch(), status)
            self.assertFalse(list(self.dest.iterdir()))
            self.assertFalse(self.stdout.getvalue())

    def test_last_name_collision_stops_batch_before_and_during_render(self):
        other = self.dest / "test-02.png"
        other.write_bytes(b"previous")
        self.assertEqual(self.batch(), 1)
        self.resolve.assert_not_called()
        self.assertEqual(other.read_bytes(), b"previous")
        other.unlink()

        def race(seed):
            if seed == 10:
                other.write_bytes(b"concurrent")
            return b"ok"

        self.render.side_effect = race
        self.assertEqual(self.batch(), 1)
        self.assertEqual(list(self.dest.iterdir()), [other])
        self.assertEqual(other.read_bytes(), b"concurrent")

    def test_staged_file_substitution_never_publishes_or_deletes_replacement(self):
        def race(seed):
            if seed == 10:
                staged, = self.dest.glob(".axiom-*/0.png")
                staged.rename(self.root / "moved")
                staged.write_bytes(b"other")
            return b"ok"

        self.render.side_effect = race
        self.assertEqual(self.batch(), 1)
        self.assertIn("changed", self.stderr.getvalue())
        self.assertFalse(list(self.dest.glob("test*.png")))
        replacement, = self.dest.glob(".axiom-*/0.png")
        self.assertEqual(replacement.read_bytes(), b"other")

    def test_parent_swap_cleans_up_only_original_directory(self):
        moved = self.root / "moved"

        def race(seed):
            if seed == 10:
                self.dest.rename(moved)
                self.dest.mkdir()
                self.target.write_bytes(b"preserve")
            return b"ok"

        self.render.side_effect = race
        self.assertEqual(self.batch(), 1)
        self.assertEqual(self.target.read_bytes(), b"preserve")
        self.assertFalse(list(moved.iterdir()))

    def test_lora_input_rejects_pickle_links_and_oversized_headers(self):
        for suffix, data in ((".pt", b"unsafe"), (".safetensors", (3 * 1024**2).to_bytes(8, "little") + b"{}")):
            file = self.root / ("adapter" + suffix)
            file.write_bytes(data)
            with self.assertRaises(ValueError):
                stage_lora(file, self.dest, "unet")
        link = self.root / "link.safetensors"
        link.symlink_to(file)
        with self.assertRaises(ValueError):
            stage_lora(link, self.dest, "unet")


@unittest.skipUnless(find_spec("PIL"), "needs the image runtime")
class PixelJobs(unittest.TestCase):
    def setUp(self):
        from PIL import Image

        self.image = Image
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.source = self.root / "source.png"
        self.mask = self.root / "select.png"
        self.target = self.root / "out.png"
        Image.new("RGB", (320, 256), "blue").save(self.source)
        mask = Image.new("L", (320, 256))
        mask.paste(255, (0, 0, 160, 256))
        mask.save(self.mask)
        self.enterContext(patch.dict(os.environ))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(io.StringIO()))
        self.enterContext(patch("axiom_resources.ROOT", self.root))
        self.enterContext(patch("axiom_resources.memory_sample", return_value=(80, 0)))
        self.enterContext(patch("axiom_resources._power", return_value=("nominal", False)))
        self.enterContext(patch("axiom_resources._load", return_value=0))
        self.resolve = self.enterContext(patch.object(cli.axiom_models, "resolve_model_path",
                                                      return_value=("klein", self.root, {"bits": 4})))

    def test_standalone_upscale_does_not_open_a_model(self):
        self.assertEqual(cli.main(["--input", str(self.source), "--upscale", "4", "--output", str(self.target)]), 0)
        self.resolve.assert_not_called()
        with self.image.open(self.target) as result:
            self.assertEqual(result.size, (1280, 1024))
            self.assertEqual(result.info, {})

    def test_klein_mask_uses_private_reference_and_protects_black_pixels(self):
        def renderer(*args, references, **options):
            self.path, = references
            self.assertNotEqual(self.path, self.source)
            self.assertTrue(self.path.is_file())
            return lambda seed: self.image.new("RGB", (320, 256), "red")

        with patch.object(jobs.axiom_mflux, "renderer", side_effect=renderer):
            self.assertEqual(cli.main(["edit", "--input", str(self.source), "--mask", str(self.mask),
                                       "--output", str(self.target)]), 0)
        self.assertFalse(self.path.exists())
        with self.image.open(self.target) as result:
            self.assertEqual(result.getpixel((159, 5)), (255, 0, 0))
            self.assertEqual(result.getpixel((160, 5)), (0, 0, 255))

    def test_edit_infers_aspect_and_routes_negative_prompt_and_strength(self):
        self.resolve.return_value = ("sd", self.root, {"family": "sd", "backend": "diffusers", "repo": "a/b"})
        (self.root / "unet").mkdir()
        (self.root / "unet/config.json").write_text("{}")
        with patch("axiom_diffusers.generate", return_value=self.image.new("RGB", (640, 512))) as generate:
            rc = cli.main(["edit", "--input", str(self.source), "--height", "512", "--strength", "0.6",
                           "--negative-prompt", "fog", "--output", str(self.target)])
        self.assertEqual(rc, 0)
        options = generate.call_args.kwargs
        self.assertEqual(options["image"].size, (640, 512))
        self.assertEqual(options["strength"], 0.6)
        self.assertEqual(options["negative_prompt"], "fog")
