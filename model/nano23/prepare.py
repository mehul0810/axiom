"""Admit complete, independently checked contrast pairs before any fitting."""
from collections import Counter
import json
from pathlib import Path
from random import Random
import tempfile

from evals import nano23_controls as controls, nano23_everyday
from evals.nano12_controls import save
from model.nano.data import ROOT, BASE
from model.nano.tokenizer import Tokenizer, ASSISTANT
from model.nano11.sources import digest, normal
from model.nano16.train import fingerprint
from model.nano20 import verify_code
from model.nano21 import coding
from model.nano21.prepare import Filter
from model.nano22 import balanced_data
from model.nano_lab.encoding import encode_pairs
from . import reading_data, program_data, transform_data, writing_data

RUN = BASE/"experiment23"
DATA = RUN/"data"
SOURCES = dict(reading=reading_data, program=program_data, transform=transform_data, writing=writing_data)
# Known failures from the earlier human review, never counted as new evidence.
REVIEW = (
    "Rewrite this as a friendly one-sentence reminder for a neighbor. Keep the time, date and location exactly as written. The book swap is at 4:15 pm on June 9 in Room B.",
    "Write a Python function named label(name: str) -> str that trims whitespace from both ends of the name and then converts it to uppercase. Return the resulting string.",
    "Please implement net(total, fee). Given total of type int and fee of type int, subtract fee from it, then square it. Return the result.",
    "Write the Python function adjusted(points: int, bonus: int) -> int. Starting with points, add bonus, then double the result. Return the final value.",
)


def inputs():
    paths = [Path(m.__file__) for m in (*SOURCES.values(), controls, nano23_everyday, balanced_data, verify_code)]
    paths.extend([Path(__file__), controls.PINS, balanced_data.DATA/"manifest.json"])
    return {str(p.relative_to(ROOT)):digest(p) for p in paths}


def exclude():
    held = controls.reserve()
    extra = [normal(r["prompt"]) for r in nano23_everyday.cases()]
    if len(set(extra)) != 12 or any(held.matches(q) for q in extra):
        raise ValueError("Incomplete or overlapping supplementary packet")
    return Filter(held.exact | set(extra) | set(map(normal,REVIEW)))


def admissible(pair, held, seen):
    first, second = pair
    if (first[0] != second[0] or first[2] == second[2] or normal(first[1]) == normal(second[1])):
        raise ValueError("Missing contrast")
    return not any(normal(q) in seen or held.matches(q) or held.matches(a) for _,q,a,*_ in pair)


def select(held):
    rows = {"train":{}, "dev":{}}
    rng = Random(230227)
    seen, programs, dropped = set(), [], Counter()
    for route, generator in SOURCES.items():
        generated = generator.training()
        pairs = []
        for pair in zip(generated[::2], generated[1::2], strict=True):
            if not admissible(pair,held,seen):
                dropped[route] += 1
                continue
            for lesson in pair:
                kind,q,a = lesson[:3]
                if route=="program":
                    probes = lesson[3]
                    if not coding.valid(a,a.splitlines()[0]) or len({fingerprint(args) for args,_ in probes}) != 10:
                        raise ValueError("Unsafe program or repeated probe")
                    programs.append((a,probes))
                elif route in ("writing","reading"):
                    generator.verify(kind,q,a)
                # Sequence targets use a separate insertion-sort and filtering oracle.
                seen.add(normal(q))
            pairs.append([r[:3] for r in pair])
        rng.shuffle(pairs)
        cut = len(pairs)//10
        if not cut or len(pairs) < len(generated)*0.45:
            raise ValueError("Insufficient distinct contrasts")
        for split,units in (("dev",pairs[:cut]),("train",pairs[cut:])):
            rows[split][route] = [r for pair in units for r in pair]
    # Earlier prompts teach only when to defer. No previous answer is a target.
    old = balanced_data.read()[0]["arms"]["balanced"]["earlier"]
    rng.shuffle(old)
    negatives = []
    for _,q,a in old:
        if normal(q) in seen or held.matches(q) or held.matches(a):
            continue
        seen.add(normal(q))
        negatives.append(q)
        if len(negatives)==1500:
            break
    if len(negatives)!=1500:
        raise ValueError("Insufficient independent deferrals")
    rows["train"]["inherit"],rows["dev"]["inherit"] = negatives[150:], negatives[:150]
    return rows, programs, dict(dropped)


def inspect(rows):
    tok = Tokenizer()
    pairs = [(q,a) for group in rows.values() for k in SOURCES for _,q,a in group[k]]
    total = 0
    for ids in encode_pairs(tok,pairs):
        pivot = ids.tolist().index(ASSISTANT)+1
        if pivot>1664 or len(ids)-pivot>384:
            raise ValueError("Lesson too long")
        total += len(ids)
    for group in rows.values():
        for q in group["inherit"]:
            ids = tok.encode(q)
            if not ids or len(ids)>1661 or tok.decode(ids)!=q:
                raise ValueError("Invalid prior prompt")
    return dict(rows={k:{route:len(v) for route,v in group.items()} for k,group in rows.items()},
                lesson_tokens=total)


def read():
    meta = json.loads((DATA/"manifest.json").read_text())
    rows = json.loads((DATA/"records.json").read_text())
    if (meta["sources"]!=inputs() or meta["records"]!=fingerprint(rows)
            or meta["inventory"]!=inspect(rows) or meta["oracle"]["functions"]*10!=meta["oracle"]["checks"]):
        raise ValueError("Data or provenance changed")
    return rows,meta


def main():
    RUN.mkdir(exist_ok=True)
    if DATA.exists():
        raise FileExistsError(DATA)
    original = inputs()
    held = exclude()
    rows, code, removed = select(held)
    inventory = inspect(rows)
    print(inventory, "removed pairs",removed, "protected",len(held.exact),flush=True)
    oracle = verify_code.check(code)
    print(oracle,flush=True)
    if original!=inputs():
        raise ValueError("Inputs changed during preparation")
    meta = dict(sources=original,records=fingerprint(rows),inventory=inventory,oracle=oracle,
                protected=len(held.exact),removed_pairs=removed)
    with tempfile.TemporaryDirectory(dir=RUN) as folder:
        root = Path(folder)/"data"
        root.mkdir()
        save(root/"records.json",rows)
        save(root/"manifest.json",meta)
        root.rename(DATA)
    read()


if __name__=="__main__":
    main()
