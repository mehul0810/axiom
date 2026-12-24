"""Decode local still images and protect unselected pixels during editing."""

from io import BytesIO
import os
import stat

from axiom_import import source_path

MAX_BYTES = 32 * 1024**2
MAX_PIXELS = 4096**2
MAX_SIDE = 8192
MAX_OUTPUT = 4096


def _identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_ctime_ns, info.st_mtime_ns


def _read_bytes(path):
    try:
        path = source_path(path)
    except ValueError as error:
        raise ValueError("Choose an image file without symlinks.") from error
    original = path.lstat()
    if not stat.S_ISREG(original.st_mode) or not 0 < original.st_size <= MAX_BYTES:
        raise ValueError("Choose a regular, nonempty image file up to 32 MiB.")
    expected = _identity(original)
    changed = "Image changed during reading. Keep the source in place and retry."
    flags = os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW_ANY", os.O_NOFOLLOW)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        if _identity(os.fstat(stream.fileno())) != expected:
            raise ValueError(changed)
        data = stream.read(original.st_size + 1)
        if (len(data) != original.st_size or _identity(os.fstat(stream.fileno())) != expected
                or _identity(path.lstat()) != expected):
            raise ValueError(changed)
    return data


def _check_size(size):
    width, height = size
    if min(size) < 1 or max(size) > MAX_SIDE or width * height > MAX_PIXELS:
        raise ValueError("Use an image up to 16,777,216 pixels with at most 8192 pixels per side.")


def read_image(path, *, mask=False):
    """Return detached RGB or L pixels in display orientation, without source metadata."""
    data = _read_bytes(path)
    from PIL import Image, ImageOps

    try:
        # Pillow's WebP decoder allocates its canvas during open, before load().
        if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
            from PIL import WebPImagePlugin

            _check_size(WebPImagePlugin._get_size(data[:30]) or (0, 0))
        if data.startswith(b"\x89PNG\r\n\x1a\n"):
            # A successful decode alone can miss a truncated PNG or a bad CRC.
            with Image.open(BytesIO(data), formats=["PNG"]) as check:
                check.verify()
        with Image.open(BytesIO(data), formats=["PNG", "JPEG", "WEBP"]) as image:
            _check_size(image.size)
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("Choose a single still image instead of an animation.")
            ImageOps.exif_transpose(image, in_place=True)
            if image.mode == "I;16" and image.has_transparency_data:
                raise ValueError("Use an opaque 16-bit grayscale PNG or convert it to 8-bit with alpha.")
            if image.has_transparency_data:
                rgba = image.convert("RGBA")
                alpha = rgba.getchannel("A")
                if mask and alpha.getextrema()[0] != 255:
                    raise ValueError("Use an opaque mask. White edits, black protects and gray blends.")
                pixels = Image.new("RGB", image.size, "white")
                pixels.paste(rgba, mask=alpha)
            elif image.mode == "I;16":
                # Plain convert("L") clips every value over 255 to white.
                pixels = image.point(lambda value: value / 257 + 0.5).convert("L")
            else:
                pixels = image
            result = pixels.convert("L" if mask else "RGB")
    except (OSError, SyntaxError, EOFError, Image.DecompressionBombError) as error:
        raise ValueError("Choose a complete PNG, JPEG or WebP still image within the size limits.") from error
    result.info.clear()
    return result


def _extend(source, size):
    from PIL import Image

    width, height = size
    if width < source.width or height < source.height or size == source.size:
        raise ValueError("Outpainting needs a larger canvas without shrinking either dimension.")
    left, top = (width - source.width) // 2, (height - source.height) // 2
    right, bottom = left + source.width, top + source.height
    canvas = Image.new("RGB", size)
    canvas.paste(source, (left, top))
    # Extend the two columns first so the extended rows also fill all four corners.
    for start, end, x in ((0, left, left), (right, width, right - 1)):
        if start < end:
            edge = canvas.crop((x, top, x + 1, bottom))
            canvas.paste(edge.resize((end - start, source.height), Image.Resampling.NEAREST), (start, top))
    for start, end, y in ((0, top, top), (bottom, height, bottom - 1)):
        if start < end:
            edge = canvas.crop((0, y, width, y + 1))
            canvas.paste(edge.resize((width, end - start), Image.Resampling.NEAREST), (0, start))
    mask = Image.new("L", size, 255)
    mask.paste(0, (left, top, right, bottom))
    return canvas, mask


def prepare_edit(source, size, *, mask=None, outpaint=False):
    """Align the input and selection once for inference and final compositing."""
    from PIL import Image

    if outpaint:
        if mask is not None:
            raise ValueError("Outpainting creates its own mask. Omit --mask.")
        return _extend(source, size)
    if mask is not None:
        if mask.mode != "L" or mask.size != source.size:
            raise ValueError("The mask must match the input dimensions after orientation.")
        if mask.size != size:
            binary = not any(mask.histogram()[1:-1])
            mask = mask.resize(size, Image.Resampling.NEAREST if binary else Image.Resampling.BILINEAR)
        if not mask.getbbox():
            raise ValueError("The mask selects no pixels. Paint the area to edit white.")
    if source.size != size:
        source = source.resize(size, Image.Resampling.LANCZOS)
    return source, mask


def margin_blend(size, original):
    """Ease the join over the first 16 new pixels, entirely outside the original."""
    from PIL import Image, ImageChops

    def ramp(length, inner):
        left = (length - inner) // 2
        right = length - inner - left
        values = bytearray(length)
        for margin, start, step in ((left, left, -1), (right, left + inner - 1, 1)):
            for i in range(1, margin + 1):
                values[start + i * step] = min(255, round(i * 255 / min(16, margin)))
        return bytes(values)

    width, height = size
    x = Image.frombytes("L", (width, 1), ramp(width, original[0]))
    y = Image.frombytes("L", (1, height), ramp(height, original[1]))
    return ImageChops.lighter(x.resize(size), y.resize(size))


def finish(image, *, source=None, mask=None, upscale=1):
    """Restore protected pixels before any optional Lanczos enlargement."""
    from PIL import Image

    if type(upscale) is not int or upscale not in (1, 2, 4) or max(image.size) * upscale > MAX_OUTPUT:
        raise ValueError("Use 1x, 2x or 4x scaling with a final size of at most 4096 pixels per side.")
    if source is not None and source.size != image.size:
        raise ValueError("The generated image dimensions differ from the prepared input.")
    result = image.convert("RGB")
    if mask is not None:
        if source is None or mask.mode != "L" or mask.size != image.size:
            raise ValueError("A mask needs a matching source and output size.")
        result = Image.composite(result, source, mask)
    if upscale > 1:
        result = result.resize((image.width * upscale, image.height * upscale), Image.Resampling.LANCZOS)
    result.info.clear()
    return result
