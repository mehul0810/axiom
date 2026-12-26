"""Assemble only reviewed reading lessons and verified prior Axiom rehearsal."""
from collections import Counter
import json
from pathlib import Path
import tempfile

from evals import nano25_controls as controls
from evals.nano12_controls import save
from model.nano.data import BASE,ROOT
from model.nano.tokenizer import ASSISTANT,Tokenizer
from model.nano11.sources import digest,normal
from model.nano16.train import fingerprint
from model.nano21.prepare import Filter
from model.nano24 import prepare as prior
from model.nano_lab.encoding import encode_pairs
from . import development,passages

HERE = Path(__file__).parent
RUN = BASE/"experiment25"
DATA = RUN/"data"
REVIEW = HERE/"review.json"


def sources():
    review = json.loads(REVIEW.read_text())
    if review["passages"]!=digest(Path(passages.__file__)) or not review["accepted"]:
        raise ValueError("Missing review for these training passages")
    paths = [Path(m.__file__) for m in (passages,development,controls,prior)]
    paths += [Path(__file__),REVIEW,controls.PINS,prior.DATA/"manifest.json",HERE/"PLAN.md"]
    return {str(p.relative_to(ROOT)):digest(p) for p in paths}


def inventory(pool):
    tok = Tokenizer()
    seen = set()
    result = {}
    for key,group in pool.items():
        tokens = targets = 0
        for (_,q,a),ids in zip(group,encode_pairs(tok,((q,a) for _,q,a in group)),strict=True):
            if normal(q) in seen or len(ids)>384 or tok.decode(ids[2:ids.tolist().index(ASSISTANT)])!=q:
                raise ValueError("Duplicate or invalid turn")
            seen.add(normal(q))
            tokens += len(ids)
            targets += len(ids)-ids.tolist().index(ASSISTANT)-1
        result[key] = dict(rows=len(group),families=dict(Counter(r[0] for r in group)),
                           unknown=sum(a=="unknown" for _,_,a in group),tokens=tokens,targets=targets)
    return result


def build():
    held = controls.reserve()
    dev = development.development()
    if len(dev)!=60 or any(held.matches(q) for _,q,_ in dev):
        raise ValueError("Development overlaps protected text")
    verified = [(k,q,a) for kind,k,q,a,*_ in prior.read()[0]["train"] if kind=="replay"]
    if len(verified)!=3840:
        raise ValueError("Unexpected rehearsal count")
    # Keep adjacent records together and reserve one block in six for selection.
    guard = [row for i,row in enumerate(verified) if i//2%6==0]
    held = Filter(held.exact | {normal(q) for _,q,_ in dev+guard})
    replay = []
    for i in range(0,len(verified),2):
        unit = verified[i:i+2]
        if i//2%6 and not any(held.matches(x) for row in unit for x in row[1:]):
            replay.extend(unit)
    if len(replay)<2400:
        raise ValueError("Insufficient screened rehearsal")
    held = Filter(held.exact | {normal(q) for _,q,_ in replay})
    incoming = passages.training()
    new = []
    for pair in zip(incoming[::2],incoming[1::2],strict=True):
        if pair[0][0]!=pair[1][0] or pair[0][2]==pair[1][2]:
            raise ValueError("Broken contrast")
        for _,q,a in pair:
            if a!="unknown" and q.count(a)!=1 or a=="unknown" and "unknown" not in q:
                raise ValueError("Ambiguous label or unsupported abstention")
        if not any(held.matches(x) for row in pair for x in row[1:]):
            new.extend(pair)
    if len(new)<3000 or len({r[0] for r in new})<6:
        raise ValueError("Insufficient independent reading data")
    return dict(reading=new,replay=replay,dev=dev,guard=guard),dict(
        protected=len(held.exact),reading_filtered=len(incoming)-len(new),replay_filtered=3200-len(replay))


def read():
    manifest = json.loads((DATA/"manifest.json").read_text())
    pool = json.loads((DATA/"records.json").read_text())
    if (manifest["sources"]!=sources() or manifest["sha256"]!=fingerprint(pool)
            or manifest["inventory"]!=inventory(pool)):
        raise ValueError("Training inputs changed")
    return pool,manifest


def main():
    controls.read()
    RUN.mkdir(exist_ok=True)
    if DATA.exists():
        raise FileExistsError(DATA)
    start = sources()
    pool,screen = build()
    manifest = dict(sources=start,screen=screen,sha256=fingerprint(pool),inventory=inventory(pool))
    if sources()!=start:
        raise ValueError("Preparation inputs changed")
    with tempfile.TemporaryDirectory(dir=RUN) as tmp:
        folder = Path(tmp)/"data"
        folder.mkdir()
        save(folder/"records.json",pool)
        save(folder/"manifest.json",manifest)
        folder.rename(DATA)
    print(read()[1]["inventory"],screen)


if __name__=="__main__":
    main()
