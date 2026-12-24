"""Stage, verify and publish a batch of new PNG files without replacing user files."""

from contextlib import ExitStack
import errno
import os
import secrets


def _stage_png(image, staged, size):
    from PIL import Image

    # Do not propagate prompt, file names, source EXIF or auxiliary data.
    image.info.clear()
    image.save(staged, format="PNG")
    staged.flush()
    with Image.open(staged, formats=["PNG"]) as check:
        if check.size != size:
            raise ValueError(f"Expected a {size[0]}x{size[1]} PNG, got {check.size}.")
        check.verify()
    with Image.open(staged, formats=["PNG"]) as check:
        check.load()


def _cleanup(parent, name, original, *, directory=False):
    # A different program may have replaced a path while inference ran.
    try:
        if os.path.samestat(original, os.stat(name, dir_fd=parent, follow_symlinks=False)):
            (os.rmdir if directory else os.unlink)(name, dir_fd=parent)
    except FileNotFoundError:
        pass
    except OSError as error:
        if not directory or error.errno not in (errno.ENOTEMPTY, errno.EEXIST):
            raise


def _check_file(stage, name, original):
    info = os.stat(name, dir_fd=stage, follow_symlinks=False)
    if (not os.path.samestat(original, info) or info.st_ctime_ns != original.st_ctime_ns
            or info.st_size != original.st_size or info.st_nlink != 1):
        raise ValueError("Staged PNG changed. Retry in a private directory.")


def save_batch(outputs, size, key, render):
    """Render sequentially. Hold the destination directory open through cleanup."""
    parent = outputs[0][1].parent
    flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW_ANY", os.O_NOFOLLOW)
    with ExitStack() as stack:
        dest = os.open(parent, flags)
        stack.callback(os.close, dest)
        original = os.fstat(dest)
        private = ".axiom-" + secrets.token_hex(16)
        os.mkdir(private, mode=0o700, dir_fd=dest)
        stage = os.open(private, flags, dir_fd=dest)
        stack.callback(os.close, stage)
        stack.callback(_cleanup, dest, private, os.fstat(stage), directory=True)
        files = []
        for i, (seed, target) in enumerate(outputs):
            name = f"{i}.png"
            fd = os.open(name, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600, dir_fd=stage)
            stream = stack.enter_context(os.fdopen(fd, "w+b"))
            stack.callback(_cleanup, stage, name, os.fstat(fd))
            _stage_png(render(seed), stream, size)
            files.append((name, os.fstat(fd), seed, target))

        # No published outputs on a render, decode or late preflight failure.
        for name, info, _, target in files:
            _check_file(stage, name, info)
            if target.parent != parent or target.exists() or target.is_symlink():
                raise FileExistsError(f"{target} is unavailable. Choose a new --output.")
        for name, info, seed, target in files:
            if parent.resolve() != parent or not os.path.samestat(original, parent.stat()):
                raise ValueError("Output directory changed. Retry in a private directory.")
            _check_file(stage, name, info)
            # Link each verified file exclusively, even if a concurrent writer
            # claimed the name after preflight. Report only successful links.
            os.link(name, target.name, src_dir_fd=stage, dst_dir_fd=dest, follow_symlinks=False)
            detail = f", seed {seed}" if seed is not None else ""
            print(f"Saved {target} ({key}, {size[0]}x{size[1]}{detail})", flush=True)
