"""Prepare one hash-pinned, isolated copy of the archived Axiom decoder per width."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

REPO = Path(__file__).resolve().parents[2]
ARCHIVE = REPO / "model/v2.4"
CONFIGS = {"65m": [16384, 640, 10, 5, 12, 1728],
           "156m": [16384, 1024, 16, 8, 12, 2752]}
PINS = {
    "model.py": "0a3379175a6c75939185b826d6a860d92f40ff8136ca121a5a4e6c58994b1434",
    "tokenizer.py": "3e4ec54dd662b3cd2f3ef7e952de6726ddf4d8ae2d0bec6680008ab587797615",
    "vocab.json": "5b563e5dd8cec4690ff9ef33830c5cc7040b57bac40666c9b8c62dcbe0820ab8",
    "engine.py": "1531d51beec057ab4b3b720f713c74bab0994b3f6019226c70dff37ea11b50b2",
    "checkpoint.py": "1a3369c7a5b6b9af5d9f22d858afc3b801a33b7c68b54a765d2a284faa1cec0b",
    "generate.py": "fde76da57688b76b43717e29da7bc9651ebe1fc6822abf3e0f6043d1903bc722",
    "paths17.py": "617194d7d6849ced6d866976da8034b3279df3ad157692c83d236ba17189defd",
    "infer.py": "e720865c1d5c5eb5a908fe29785158a5e47713095ba752da78b78a3b19c4c61e",
    "unified.py": "63219738a61bec68772b170a680f163a005f440f6a202d50c789aabf3b8c63c9",
    "train.py": "1438a9fe4c84c6c6fc8399e039f312350468db0ede430f0c562281dc87a34bdf",
    "governor.py": "3379c6178721215314d2181c4f1a9accb061d2c58f242eae95aa0bae180b70f7",
    "train24.py": "42b111f412163f6696fafd0a7040c7e9da4835a5e13b87c00e125a9d3243891f",
}


def parameter_count(size):
    vocab, width, heads, kv, layers, hidden = CONFIGS[size]
    if width != 64*heads or heads != 2*kv or layers % 2:
        raise ValueError("Expected 64-wide heads, 2:1 GQA and centered recall")
    # Tied embedding, final norm, recall norm, four projections, null slot and gate.
    shared = width * (vocab + 2 + 4*128) + 257
    return shared + layers * (3*width**2 + 3*width*hidden + 2*width)


def config_bytes(size):
    return (json.dumps(CONFIGS[size], separators=(",", ":")) + "\n").encode()


def hashes(size):
    return dict(PINS, **{"config.json": hashlib.sha256(config_bytes(size)).hexdigest()})


def verify(path, size):
    expected = hashes(size)
    if path.is_symlink() or not path.is_dir() or {p.name for p in path.iterdir()} - {"__pycache__"} != set(expected):
        raise ValueError(f"Unexpected runtime layout at {path}")
    for name, digest in expected.items():
        p = path / name
        if p.is_symlink() or not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Runtime mismatch: {p}")


def prepare(size):
    parameter_count(size)
    local = REPO / "local"
    folder = local / "pilot-variants"
    dest = folder / size
    if any(p.is_symlink() for p in (local, folder, dest)):
        raise ValueError("Refusing linked runtime directory")
    folder.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        with TemporaryDirectory(dir=folder) as tmp:
            stage = Path(tmp)
            for name in PINS:
                (stage/name).write_bytes((ARCHIVE/name).read_bytes())
            (stage/"config.json").write_bytes(config_bytes(size))
            verify(stage, size)
            try:
                stage.rename(dest)
            except OSError:
                if not dest.is_dir():
                    raise
    verify(dest, size)
    return dest


def activate(size):
    root = prepare(size)
    for name in PINS:
        if name.endswith(".py") and name[:-3] in sys.modules:
            if getattr(sys.modules[name[:-3]], "__file__", None) != str(root/name):
                raise RuntimeError(f"Conflicting {name}. Start a fresh Python process per size.")
    sys.path.insert(0, str(root))
    return importlib.import_module("model")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=CONFIGS)
    size = parser.parse_args().size
    print(prepare(size))
