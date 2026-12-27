"""Build and hash the two training stages. Test content is only used to reject overlaps."""
from collections import Counter
import json
from pathlib import Path

from evals import public, public_worker
from evals.nano12_controls import save
from model.nano.data import BASE, ROOT
from model.nano11.prepare import Screen
from model.nano11.sources import digest, normal
from model.nano21.prepare import Filter
from model.nano26.prepare import files
from model.nano34 import prepare as prior
from . import accounts, coding, corpus

HERE = Path(__file__).parent
RUN = BASE / "experiment35"
PIN, PLAN = HERE / "data.json", HERE / "PLAN.md"
DATA = RUN / "admitted.json"
SEED = 3501


def sources():
    return files([Path(__file__), PLAN, Path(accounts.__file__), Path(corpus.__file__), HERE/"features.py",
                  Path(coding.__file__), Path(coding.programs.__file__), Path(coding.prior.__file__),
                  Path(prior.__file__), prior.PIN, ROOT/"model/nano29/data.json",
                  ROOT/"model/nano33/prepare.py", ROOT/"model/nano20/verify_code.py",
                  ROOT/"model/nano21/prepare.py", ROOT/"model/nano/tokenizer.py",
                  ROOT/"model/nano/vocab.json", ROOT/"evals/nano35_blind.py"])


def separated(train, dev, fresh):
    from evals import nano32_confirm_code
    earlier = prior.held() + prior.prior.held()
    protected = Filter({normal(row[k]) for row in earlier for k in ("passage", "prompt")})
    programs = {normal(r["expected"]) for r in nano32_confirm_code.held()}
    # 3.4 held out operand combinations within the same syntax. The
    # historical shape filter removes all digits, including that distinction.
    combinations = Screen({normal(a) for _, a in coding.prior.development()})
    blocked = Filter(programs)
    if any(protected.matches(row[k]) for row in fresh for k in ("passage", "prompt")):
        raise ValueError("Repeated assessment content")
    for k, q, a in train + dev:
        if protected.matches(q) or (k == "code" and (blocked.matches(a) or combinations.matches(normal(a)))):
            raise ValueError("Historical overlap in " + k)
    if len({normal(q) for _, q, _ in train+dev}) != len(train)+len(dev):
        raise ValueError("Non-unique input")
    if {normal(a) for k, _, a in train if k == "code"} & {normal(a) for k, _, a in dev if k == "code"}:
        raise ValueError("Development program trained")
    seen = Filter({normal(q) for _, q, _ in train})
    if any(seen.matches(q) for _, q, _ in dev):
        raise ValueError("Shared training and development fragment")
    def groups(rows):
        return [[(k, q, a, None)] for k, q, a in rows]
    return prior.prior.screens(groups(train), groups(dev), fresh)


def freeze():
    from evals import nano35_blind
    stamp = sources()
    fresh = nano35_blind.rows()
    if len(fresh) != 160 or len({r["prompt"] for r in fresh}) != 160:
        raise ValueError("Unmatched test panel")
    paragraphs, questions, article_dev, book = corpus.build()
    rows = [(k, q, a) for group in prior.load() for k, q, a, _ in group]
    rows.extend(accounts.contrasts())
    rows.extend(questions)
    rows.extend(("code", q, a) for q, a in coding.training())
    development = [("code", r["prompt"], r["expected"]) for r in coding.development_cases()]
    development.extend(article_dev)
    development.extend((k, q, a) for g in prior.load("dev") + prior.load("calibration") for k, q, a, _ in g)
    counts = dict(Counter(k for k, _, _ in rows))
    print("Parsed", book, counts, flush=True)
    if (counts["code"] != 11712 or counts["account"] != 6912 or counts["prior"] < 5000
            or len(paragraphs) < 8000 or len(article_dev) != 128):
        raise ValueError("Wrong curriculum")
    checks = separated(rows + [("prose", p, None) for p in paragraphs], development, fresh)
    print("Overlap checks complete", flush=True)
    execution = coding.verify()
    data = dict(paragraphs=paragraphs, train=rows, articles=article_dev)
    if stamp != sources():
        raise ValueError("Sources changed during screening")
    if not DATA.exists():
        save(DATA, data)
    record = dict(sources=stamp, source=corpus.URL, source_sha256=corpus.SHA,
                  counts=counts, language=book, screens=checks, execution=execution, held=public.digest(fresh),
                  content=public.digest(data), sha256=digest(DATA))
    if not PIN.exists():
        save(PIN, record)
    if record != json.loads(PIN.read_text()) or public.digest(data) != public.digest(load()):
        raise ValueError("Changed admission")
    print("Admitted", len(rows), "prompts and", len(paragraphs), "paragraphs", execution)


def load():
    pin = json.loads(PIN.read_text())
    if pin["sources"] != sources() or pin["source_sha256"] != corpus.SHA:
        raise ValueError("Changed admission sources")
    data = json.loads(public_worker.verified(DATA, pin["sha256"]))
    if public.digest(data) != pin["content"]:
        raise ValueError("Changed records")
    return data


if __name__ == "__main__":
    freeze()
