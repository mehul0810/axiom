"""Recreate the pinned training bundle from earlier verified assets without replacing it."""
import argparse
from pathlib import Path
import json
import os
import tempfile

from . import prepare


def rebuild(restore=False):
    p = prepare
    record = json.loads(p.PIN.read_text())
    if p.sources()!=record["files"]:
        raise ValueError("Unmatched preparation sources")
    p.RUN.mkdir(mode=0o700,parents=True,exist_ok=True)
    p.storage.require_space(p.RUN,128*1024**2)
    groups,summary = p.dataset(p.reserved)
    if (any(record[k]!=v for k,v in summary.items()) or
            record["sizes"]!={k:len(v) for k,v in groups.items()}):
        raise ValueError("Curriculum changed")
    with tempfile.TemporaryDirectory(dir=p.RUN) as d:
        staged = Path(d)/"examples.npz"
        with staged.open("xb") as f:
            p.np.savez(f,**p.pack(groups))
        if p.digest(staged)!=record["sha256"] or p.sources()!=record["files"]:
            raise ValueError("Different packed dataset")
        if restore and not p.DATA.exists():
            os.link(staged,p.DATA)
    if p.DATA.exists():
        p.load()
    print("Matched training bundle",record["sha256"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restore",action="store_true",help="Install only a missing, byte-identical bundle.")
    rebuild(**vars(parser.parse_args()))
