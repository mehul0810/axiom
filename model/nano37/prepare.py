"""Admit screened training prompts and semantic labels. No evaluation prompts are training inputs."""
from collections import Counter
import json
from pathlib import Path

from evals import public, public_worker
from evals.nano12_controls import save
from model.nano.data import BASE, ROOT
from model.nano11.sources import digest, normal
from model.nano21.prepare import Filter
from model.nano26.prepare import files
from model.nano35 import prepare as prior
from model.nano36 import prepare as archive
from . import coding, evidence

HERE = Path(__file__).parent
RUN = BASE/"experiment37"
PIN, PLAN, DATA = HERE/"data.json", HERE/"PLAN.md", RUN/"training.json"
SEED = 3701


def sources():
    return files([Path(__file__), PLAN, Path(archive.__file__), archive.PIN,
                  ROOT/"model/nano36/coding.py", ROOT/"model/nano36/features.py",
                  ROOT/"evals/nano37_panel.py", ROOT/"evals/reading_cases.py", ROOT/"model/nano35/corpus.py",
                  Path(coding.__file__), Path(evidence.__file__), HERE/"features.py",
                  Path(prior.__file__), prior.PIN, ROOT/"model/nano34/lessons.py",
                  ROOT/"model/nano32/coding.py", ROOT/"model/nano34/coding.py",
                  ROOT/"model/nano35/coding.py", ROOT/"model/nano20/verify_code.py",
                  ROOT/"model/nano35/features.py", ROOT/"evals/nano36_panel.py",
                  ROOT/"evals/nano35_blind.py", ROOT/"model/nano21/prepare.py"])


def examples(parent):
    conflicts = set()
    pairs = list(evidence.article_pairs(parent["paragraphs"], conflicts))
    for k,q,a in archive.load():
        if k == "code" or (k == "article" and any(p in q for p in conflicts)):
            continue
        yield k,q,a
    yield from pairs
    yield from evidence.chains()
    for q in coding.unsupported():
        yield "unsupported",q,None
    for q,slots in coding.examples():
        yield "code",q,list(slots)


def protect(rows, parent):
    from evals import nano35_blind, nano36_panel, nano37_panel
    from model.nano16.prepare import shape
    fresh, missing = nano37_panel.rows(), nano37_panel.missing()
    hold = nano35_blind.rows()+nano36_panel.rows()
    if len(fresh)!=160 or len(missing)!=40:
        raise ValueError("Incomplete independent evaluation")
    protected = {normal(r[k]) for r in hold for k in ("prompt","passage")}
    protected.update(normal(q) for pair in [*missing,*nano36_panel.missing()] for q,_ in pair)
    protected.update(normal(q) for _,q,_ in parent["articles"])
    past_code = coding.filters.development_cases()+coding.prior.development_cases()
    programs = Filter({shape(r["prompt"]) for r in past_code})
    blocked = Filter(protected)
    dev = [("code",r["prompt"],r["expected"]) for r in coding.development_cases()]
    for group in prior.prior.load("dev")+prior.prior.load("calibration"):
        dev.extend((k,q,a) for k,q,a,_ in group)
    # Retain all earlier exclusions. The learner receives categorical slots,
    # but also check their compiled programs against held-out Python solutions.
    compiled = [(k,q,coding.render(a) if k=="code" else a) for k,q,a in rows]
    held = {normal(r["expected"]) for r in past_code}
    for k,q,a in compiled:
        if blocked.matches(q) or (k=="code" and (programs.matches(shape(q)) or normal(a) in held)):
            raise ValueError("Training collision in "+k)
    checks = prior.separated(compiled, dev, fresh)
    return dict(screens=checks, reserved=public.digest(sorted(protected)), held=public.digest((fresh,missing)))


def freeze():
    from . import features
    initial = sources()
    parent = prior.load()
    rows = list(examples(parent))
    counts = dict(Counter(k for k,_,_ in rows))
    if (counts["code"] != 20296 or counts["missing"] != 4928 or counts["article"] != 2592
            or counts["article_pair"] != 750 or counts["unsupported"] != 96
            or counts["path2"] != 2304 or counts["path3"] != 2304
            or counts["order"] != 4608 or len({normal(q) for _,q,_ in rows}) != len(rows)):
        raise ValueError("Incomplete contrasts or duplicate training data")
    print("Admitting",len(rows),counts,flush=True)
    checks = protect(rows,parent)
    print("Verified protected sets",flush=True)
    features.encode(rows,features.lexicon(rows))
    execution = coding.verify()
    if execution["checks"] != 13070 or sources()!=initial:
        raise ValueError("Changed checks")
    RUN.mkdir(parents=True,exist_ok=True,mode=0o700)
    if not DATA.exists():
        save(DATA,rows)
    record = dict(sources=initial, counts=counts, execution=execution, **checks,
                  sha256=digest(DATA), content=public.digest(rows))
    if not PIN.exists():
        save(PIN,record)
    if json.loads(PIN.read_text()) != record or public.digest(load()) != record["content"]:
        raise ValueError("Changed admission")
    print("Verified",len(rows),execution)


def load():
    record = json.loads(PIN.read_text())
    if record["sources"] != sources():
        raise ValueError("Changed preparation sources")
    rows = json.loads(public_worker.verified(DATA,record["sha256"]))
    if record["content"] != public.digest(rows):
        raise ValueError("Changed training data")
    return rows


if __name__ == "__main__":
    freeze()
