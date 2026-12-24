"""File boundaries run anywhere. Use the image environment for pixel checks."""

from importlib.util import find_spec
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import axiom_image_inputs as inputs


class InputFileTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.source = self.root / "source.png"
        self.source.write_bytes(b"original")

    def test_link_directory_pipe_and_oversized_file_never_reach_decoder(self):
        link = self.root / "link"
        link.symlink_to(self.source)
        folder = self.root / "folder"
        folder.symlink_to(self.root)
        pipe = self.root / "pipe"
        os.mkfifo(pipe)
        huge = self.root / "huge"
        with huge.open("wb") as stream:
            stream.truncate(inputs.MAX_BYTES + 1)
        for path in (link, folder / self.source.name, self.root, pipe, huge):
            with self.subTest(path=path), self.assertRaises(ValueError):
                inputs.read_image(path)
        self.assertEqual(self.source.read_bytes(), b"original")

    def test_replacement_after_open_is_rejected_even_at_the_same_size(self):
        replacement = self.root / "replacement"
        replacement.write_bytes(b"replaced")
        real_open = os.open

        def swap(path, flags):
            fd = real_open(path, flags)
            replacement.replace(path)
            return fd

        with patch.object(inputs.os, "open", side_effect=swap), self.assertRaisesRegex(ValueError, "changed"):
            inputs.read_image(self.source)
        self.assertEqual(self.source.read_bytes(), b"replaced")

    def test_both_pixel_count_and_side_are_bounded(self):
        inputs._check_size((4096, 4096))
        for size in ((8193, 1), (4096, 4097), (0, 1)):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "pixels"):
                inputs._check_size(size)


@unittest.skipUnless(find_spec("PIL"), "needs Pillow in local/image-env")
class PixelTests(unittest.TestCase):
    def setUp(self):
        from PIL import Image

        self.image = Image
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve() / "input.png"
        self.source = Image.new("RGB", (2, 2))
        self.source.putdata([(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)])

    def test_orientation_applied_to_source_and_mask_without_metadata(self):
        exif = self.image.Exif()
        exif[274], exif[315] = 6, "private"
        source = self.source.crop((0, 0, 2, 1))
        source.save(self.path, exif=exif, icc_profile=b"private profile")
        rgb = inputs.read_image(self.path)
        mask = inputs.read_image(self.path, mask=True)
        self.path.unlink()
        self.assertEqual(rgb.size, (1, 2))
        self.assertEqual(rgb.tobytes(), source.tobytes())
        self.assertEqual(mask.tobytes(), source.convert("L").tobytes())
        for result in (rgb, mask):
            self.assertEqual(result.info, {})
            self.assertFalse(result.getexif())

    def test_transparency_over_white_but_only_opaque_masks(self):
        rgba = self.source.convert("RGBA")
        rgba.putpixel((0, 0), (0, 0, 255, 0))
        rgba.putpixel((1, 0), (0, 0, 255, 128))
        rgba.save(self.path)
        rgb = inputs.read_image(self.path)
        self.assertEqual(rgb.getpixel((0, 0)), (255, 255, 255))
        self.assertEqual(rgb.getpixel((1, 0)), (127, 127, 255))
        with self.assertRaisesRegex(ValueError, "opaque mask"):
            inputs.read_image(self.path, mask=True)
        self.source.convert("RGBA").save(self.path)
        self.assertEqual(inputs.read_image(self.path, mask=True).mode, "L")

    def test_high_depth_mask_retains_gray_and_scales_to_byte_range(self):
        high = self.image.new("I;16", (3, 1))
        high.putdata([0, 32768, 65535])
        high.save(self.path)
        self.assertEqual(inputs.read_image(self.path, mask=True).tobytes(), bytes([0, 128, 255]))
        high.save(self.path, transparency=32768)
        for mask in (False, True):
            with self.assertRaisesRegex(ValueError, "opaque 16-bit"):
                inputs.read_image(self.path, mask=mask)

    def test_restrict_formats_frames_and_decode_size(self):
        for fmt in ("JPEG", "PNG", "WEBP"):
            with self.subTest(fmt=fmt):
                self.source.save(self.path, format=fmt)
                self.assertEqual(inputs.read_image(self.path).size, self.source.size)
                with patch.object(inputs, "MAX_PIXELS", 3), patch.object(
                        self.image.Image, "load", side_effect=AssertionError("decoded oversized input")
                ), self.assertRaisesRegex(ValueError, "pixels"):
                    inputs.read_image(self.path)
        self.source.save(self.path, format="GIF")
        with self.assertRaisesRegex(ValueError, "PNG"):
            inputs.read_image(self.path)
        self.source.save(self.path, save_all=True, append_images=[self.image.new("RGB", self.source.size)])
        with self.assertRaisesRegex(ValueError, "single"):
            inputs.read_image(self.path)
        self.source.save(self.path)
        self.path.write_bytes(self.path.read_bytes()[:-12])
        with self.assertRaisesRegex(ValueError, "complete"):
            inputs.read_image(self.path)

    def test_resize_alignment_binary_mask_and_empty_selection(self):
        mask = self.image.new("L", self.source.size)
        mask.putpixel((1, 0), 255)
        source, selection = inputs.prepare_edit(self.source, (8, 4), mask=mask)
        self.assertEqual(source.size, (8, 4))
        self.assertEqual(selection.getbbox(), (4, 0, 8, 2))
        self.assertEqual(set(selection.tobytes()), {0, 255})
        mask.putpixel((1, 0), 128)
        _, soft = inputs.prepare_edit(self.source, (8, 4), mask=mask)
        self.assertEqual(soft.getextrema(), (0, 128))
        for bad in (self.image.new("L", (4, 4), 255), self.image.new("L", self.source.size)):
            with self.assertRaises(ValueError):
                inputs.prepare_edit(self.source, (4, 4), mask=bad)

    def test_outpainting_extends_edges_preserving_actual_source_pixels(self):
        for size in ((7, 5), (2, 6), (4, 2), (3, 3)):
            with self.subTest(size=size):
                canvas, mask = inputs.prepare_edit(self.source, size, outpaint=True)
                result = inputs.finish(self.image.new("RGB", size), source=canvas, mask=mask)
                left, top = (size[0] - 2) // 2, (size[1] - 2) // 2
                for x in range(size[0]):
                    for y in range(size[1]):
                        inner = (x - left, y - top)
                        nearest = tuple(max(0, min(n, 1)) for n in inner)
                        edge = self.source.getpixel(nearest)
                        self.assertEqual(canvas.getpixel((x, y)), edge)
                        self.assertEqual(result.getpixel((x, y)), edge if nearest == inner else (0, 0, 0))
        for size in ((2, 2), (3, 1), (1, 4)):
            with self.assertRaisesRegex(ValueError, "larger canvas"):
                inputs.prepare_edit(self.source, size, outpaint=True)
        with self.assertRaisesRegex(ValueError, "own mask"):
            inputs.prepare_edit(self.source, (4, 4), mask=self.source.convert("L"), outpaint=True)

    def test_outpaint_blend_stays_outside_including_odd_margins(self):
        mask = inputs.margin_blend((37, 5), (4, 2))
        self.assertEqual(mask.crop((16, 1, 20, 3)).getextrema(), (0, 0))
        self.assertEqual(mask.getpixel((15, 1)), 16)
        self.assertEqual(mask.getpixel((16, 3)), 128)
        self.assertEqual(mask.getpixel((36, 2)), 255)
        self.assertEqual(mask.getpixel((16, 0)), 255)

    def test_finish_blends_then_scales_and_clears_metadata(self):
        source = self.image.new("RGB", (3, 1), "black")
        generated = self.image.new("RGB", source.size, "white")
        generated.info["exif"] = b"private"
        mask = self.image.frombytes("L", source.size, bytes([0, 128, 255]))
        result = inputs.finish(generated, source=source, mask=mask)
        self.assertEqual(result.tobytes(), bytes([0] * 3 + [128] * 3 + [255] * 3))
        self.assertEqual(result.info, {})
        for factor in (2, 4):
            enlarged = inputs.finish(generated, source=source, mask=mask, upscale=factor)
            expected = result.resize((3 * factor, factor), self.image.Resampling.LANCZOS)
            self.assertEqual(enlarged.tobytes(), expected.tobytes())
        self.assertEqual(inputs.finish(generated, upscale=2).info, {})
        self.assertEqual(generated.info["exif"], b"private")
        for options in (dict(source=self.source), dict(mask=mask), dict(source=source, mask=self.source),
                        dict(upscale=3), dict(upscale=True)):
            with self.assertRaises(ValueError):
                inputs.finish(generated, **options)
        with self.assertRaisesRegex(ValueError, "4096"):
            inputs.finish(self.image.new("RGB", (1025, 1)), upscale=4)
