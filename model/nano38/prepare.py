"""Build one shared schedule from verified training partitions, with no model completions."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from random import Random

import numpy as np
from evals import public, public_worker
from evals.nano12_controls import save
from model.nano.data import BASE, ROOT
from model.nano.tokenizer import ASSISTANT, BOS, EOS, Tokenizer
from model.nano11.sources import digest, normal
from model.nano21.prepare import Filter
from model.nano26.prepare import files
from model.nano29 import prepare as material
from model.nano35 import prepare as natural
from model.nano37 import prepare as previous, coding
from model.nano_lab import encoding, storage

HERE = Path(__file__).parent
RUN = BASE/"experiment38"
PLAN, PIN = HERE/"PLAN.md", HERE/"data.json"
DATA = RUN/"examples.npz"
SEED = 3801
MIX = dict(prose=35, reading=20, code=15, arithmetic=10, reasoning=10, missing=5, rehearsal=5)
BUDGET = 5_000_000


def sources():
    return files([PLAN, Path(__file__), Path(encoding.__file__), ROOT/"model/nano/tokenizer.py",
                  ROOT/"model/nano/vocab.json", ROOT/"model/nano21/prepare.py",
                  *(Path(m.__file__) for m in (material, natural, previous, coding)),
                  material.PIN, natural.PIN, previous.PIN, ROOT/"evals/nano38_panel.py",
                  ROOT/"evals/reading_cases.py", ROOT/"evals/nano37_panel.py",
                  ROOT/"evals/nano37_history_first.json", ROOT/"evals/nano37_history.py",
                  ROOT/"evals/nano36_panel.py", ROOT/"evals/nano35_blind.py"])


def reserved(old, articles):
    from evals import nano38_panel, nano37_panel, nano36_panel, nano35_blind, nano37_history
    rows = nano38_panel.rows()
    missing = nano38_panel.missing()
    if len(rows) != 160 or len(missing) != 40:
        raise ValueError("Incomplete evaluation panel")
    held = set(old["text_dev"] + old["text_test"])
    for group in (old["guard"], old["dev"], old["code_dev"], articles):
        held.update(q for _,q,_ in group)
    for panel in (nano35_blind, nano36_panel, nano37_panel, nano38_panel):
        held.update(r[k] for r in panel.rows() for k in ("passage","prompt"))
        if hasattr(panel, "missing"):
            held.update(q for pair in panel.missing() for q,_ in pair)
    _, history = nano37_history.prior.repeat.original.packets()
    history += nano37_history.prior.transfer.cases()
    if public.digest(history) != json.loads(nano37_history.PIN.read_text())["identity"]["tasks"]:
        raise ValueError("Historical examples changed")
    held.update(row["prompt"] for row in history)
    for split in ("dev","calibration"):
        held.update(q for group in natural.prior.load(split) for _,q,_,_ in group)
    for module in (coding, coding.prior, coding.filters):
        held.update(r["prompt"] for r in module.development_cases())
    return {normal(s) for s in held}


def rename(q, slots, i):
    """Change only the declared function name. Preserve the entire checked body."""
    name = ("map_values", "transform_items", "convert", "apply_rule", "revise",
            "modify_numbers", "adjust", "compute_result", "process")[i % 9]
    code = coding.render(slots)
    if not code.startswith("def process(values):") or code.count("process") != 1:
        raise ValueError("Unexpected declaration or recursion")
    if q.count("process") != 1 or "process(values)" not in q:
        return None
    return q.replace("process(values)",name+"(values)"), code.replace("process",name)


def pool(old, book, prior):
    result = defaultdict(list)
    result["prose"] = [(p,None) for p in book["paragraphs"]]
    for k,q,a in prior:
        if a is None:
            continue  # a preserve label is never an answer
        if k == "code":
            example = rename(q,a,len(result["code"]))
            if example:
                result["code"].append(example)
            continue
        group = ("missing" if k == "missing" else "reasoning" if k in
                 ("path2","path3","order","join") else "reading")
        result[group].append((q," "+a))
    for name, group in (("replay","rehearsal"), ("train_code","code"), ("arithmetic","arithmetic")):
        result[group].extend((q,a) for _,q,a in old[name])
    return result


def documents(tok, rows):
    for text,_ in rows:
        ids = tok.encode(text)
        if not ids or tok.decode(ids) != text:
            raise ValueError("Invalid text")
        yield np.asarray([BOS,*ids,EOS],dtype=np.uint16)


def targets(row):
    """Only lexical tokens and EOS are charged. Count response tokens separately."""
    markers = np.flatnonzero(row == ASSISTANT)
    if len(markers) == 0:
        return len(row)-1, 0
    return len(row)-3, len(row)-1-int(markers.item())


def take(rows, minimum):
    total = answers = 0
    result = []
    for _ in range(2):
        for row in rows:
            n,m = targets(row)
            if n <= 0 or not 0 <= m <= n:
                raise ValueError("Empty example")
            result.append(row)
            total += n
            answers += m
            if total >= minimum:
                return result,dict(targets=total,answer_targets=answers,records=len(result),
                                   unique=min(len(result),len(rows)))
    raise ValueError(f"Too few screened examples for {minimum} targets, found {total//2}")


def dataset(exclude):
    old, book, prior = material.read(), natural.load(), previous.load()
    choices = pool(old,book,prior)
    held = exclude(old,book["articles"])
    screen = Filter(held)
    tok, rng = Tokenizer(), Random(SEED)
    stats, seen, train = {}, set(), []
    for group, percent in MIX.items():
        options = choices[group]
        rng.shuffle(options)
        # Prefer human article questions and diverse algorithm families.
        # Randomize within each priority group.
        if group == "reading":
            articles = {q for kind,q,_ in prior if kind in ("article","article_pair")}
            options.sort(key=lambda pair: pair[0] not in articles)
        if group == "code":
            varied = {q for _,q,_ in old["train_code"]}
            options.sort(key=lambda pair: pair[0] not in varied)
        approved = []
        rejected = Counter()
        for q,a in options:
            if normal(q) in seen:
                rejected["duplicate"] += 1
            elif screen.matches(q) or (a and screen.matches(a)):
                rejected["reserved"] += 1
            else:
                approved.append((q,a))
                seen.add(normal(q))
        encode = documents if group == "prose" else encoding.encode_pairs
        available = [r for r in encode(tok,approved) if len(r) <= 385]
        batch, counts = take(available, BUDGET*percent//100)
        stats[group] = dict(counts, excluded=dict(rejected), too_long=len(approved)-len(available))
        if group in ("reading", "code"):
            if len(available)!=len(approved):
                raise ValueError("Changed priority coverage")
            priority = articles if group=="reading" else varied
            stats[group]["priority_rows"] = sum(q in priority for q,_ in approved[:counts["unique"]])
            if stats[group]["priority_rows"] < (3000 if group=="reading" else 1000):
                raise ValueError("Too few human questions or checked algorithms")
        print(group,stats[group],flush=True)
        train.extend(batch)
    groups = dict(article=[(q," "+a) for _,q,a in book["articles"]],
                  tasks=[(q,a) for _,q,a in old["dev"]], guard=[(q,a) for _,q,a in old["guard"]])
    dev = {key:list(encoding.encode_pairs(tok,pairs)) for key,pairs in groups.items()}
    dev["text"] = list(documents(tok,[(p,None) for p in old["text_dev"]]))
    return dict(train=train, **dev), dict(groups=stats, protected=public.digest(sorted(held)))


def pack(groups):
    result = {}
    for name,rows in groups.items():
        result[name] = np.concatenate(rows)
        result[name+"_lengths"] = np.asarray(list(map(len,rows)),np.int32)
    return result


def load():
    pin = json.loads(PIN.read_text())
    if sources()!=pin["files"] or digest(DATA)!=pin["sha256"]:
        raise ValueError("Changed curriculum")
    with np.load(DATA,allow_pickle=False) as z:
        rows = {k:list(np.split(z[k],z[k+"_lengths"].cumsum()[:-1]))
                for k in ("train","article","tasks","guard","text")}
    if (digest(DATA)!=pin["sha256"] or {k:len(v) for k,v in rows.items()}!=pin["sizes"]):
        raise ValueError("Changed inputs")
    return rows


def freeze():
    before = sources()
    if PIN.exists():
        load()
        return
    storage.require_space(RUN,128*1024**2)
    groups, summary = dataset(reserved)
    arrays = pack(groups)
    if not DATA.exists():
        with DATA.open("xb") as stream:
            np.savez(stream, **arrays)
    with np.load(DATA,allow_pickle=False) as z:
        if set(z)!=set(arrays) or any(not np.array_equal(z[k],v) for k,v in arrays.items()):
            raise ValueError("Different input on rebuild")
    if sources()!=before:
        raise ValueError("Sources changed")
    save(PIN,dict(files=before,sha256=digest(DATA),sizes={k:len(v) for k,v in groups.items()},**summary))
    load()


if __name__=="__main__":
    freeze()
