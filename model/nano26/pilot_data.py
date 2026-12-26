"""Offline, matched continuation pools. Count all next tokens except BOS."""
import ast
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re
from urllib.parse import unquote

import numpy as np

from model.nano.data import ROOT
from model.nano.tokenizer import ASSISTANT, BOS, EOS, Tokenizer
from model.nano11 import prepare as original
from model.nano11.sources import digest, normal
from model.nano12 import prepare as replay
from model.nano16.prepare import shape
from model.nano16.train import fingerprint
from model.nano20 import corpus, prepare as old
from model.nano21 import prepare as curated, prose
from model.nano22 import balanced_data as balanced
from model.nano_lab.encoding import encode_pairs
from . import lessons

BUDGET = 1_000_000
MIX = {
    "control": dict(prose=30, code=25, instruction=25, reasoning=5, earlier=15),
    "rich": dict(prose=50, code=20, instruction=15, reasoning=5, earlier=10),
}
MAX_ROW = 257
# Exclude common signals of procedural chemistry, health advice, TV
# summaries, speculation and malformed prose in the old encyclopedia sample.
_REJECT = re.compile(
    r" - |\b(?:including|such as|consisting of),|"
    r"\bmost of (?!the |these |those |its |their )[a-z]+s\b|"
    r"\b(?:chemical|reacting|synthesis|toxic|poison|explosive|bomb|weapon|guns?|rifle|"
    r"medicines?|drugs?|treatments?|symptoms?|patients?|diagnosis|cure|therapy|"
    r"television|fictional|cartoon|comic|fans|episodes?|believe[sd]?|"
    r"rumou?rs?|probably|not been not|by [^,.]{1,35} by|"
    r"now|currently|today|presently|still|latest|upcoming|soon|modern.day|at present|"
    r"cast|shows?|series|movies?|films?|songs?|remix(?:es)?|celebrities|players?|"
    r"app|apps|company|corporation|political party|politicians?|president|minister|"
    r"one of the (?:most|best|worst|fastest|largest|smallest|richest)|"
    r"very (?:important|popular|famous|good|bad)|everyone|every person|always|"
    r"(is|are|were|was|a|the|an|and|of|for|in|on) \1)\b", re.I)


def _articles(urls, rows, development):
    """Locate every development paragraph before accepting any of its siblings."""
    reserved = set()
    for window in development:
        start = 0
        for end in np.flatnonzero(window == EOS):
            row = window[start:end+1]
            if len(row) < 3 or row[0] != BOS or BOS in row[1:]:
                raise ValueError("Broken packed article")
            reserved.add(row.tobytes())
            start = end+1
        if np.any(window[start:] != BOS):
            raise ValueError("Incomplete development article")
    blocked = set()
    for url, row in zip(urls, rows, strict=True):
        if not url:
            raise ValueError("Missing article identity")
        if row.tobytes() in reserved:
            blocked.add(url)
            reserved.remove(row.tobytes())
    if reserved or not blocked:
        raise ValueError("Unaligned development articles")
    return blocked


def _education(tok, protected, meta):
    pin = ROOT/"model/nano11/experiment.json"
    spec = json.loads(pin.read_text())
    pool = original.load_pool("education")
    path = original.RUN/"education"
    if pool != spec["pools"]["education"] or digest(path/"articles.txt") != pool["files"]["articles.txt"]:
        raise ValueError("Unverified education rows or article map")
    files = {k:v for k,v in spec["files"].items() if k.startswith("dev-")}
    if any(digest(original.DATA/k) != v for k,v in files.items()):
        raise ValueError("Changed 1.1 development split")
    dev = {k[:-4]:np.load(original.DATA/k, allow_pickle=False) for k in files}
    for name,windows in dev.items():
        if name == "dev-education":
            continue
        count = 0
        for window in windows:
            for start,end in zip(np.flatnonzero(window == original.USER),
                                 np.flatnonzero(window == ASSISTANT),strict=True):
                protected.add(normal(tok.decode(window[start+1:end].tolist())))
                count += 1
        if count != 128:
            raise ValueError("Incomplete prior rehearsal exclusions")
    urls = (path/"articles.txt").read_text().splitlines()
    rows = list(original.read_rows(path/"education"))
    blocked = _articles(urls, rows, dev["dev-education"])
    if len(rows) != pool["stats"]["education"]["rows"]:
        raise ValueError("Incomplete education split")
    meta["education"] = dict(pin=digest(pin), files=pool["files"], development=files,
                             excluded_articles=len(blocked), rows=len(rows))
    for url, row in zip(urls, rows, strict=True):
        if url in blocked:
            text = tok.decode(row[1:-1].tolist())
            protected.update((normal(text),shape(text)))
    return ((url,row) for url,row in zip(urls, rows, strict=True) if url not in blocked)


def _opening(url, text):
    """Require an explicit topic. Partial title overlap admits context fragments."""
    title = unquote(url.rsplit("/",1)[-1]).replace("_"," ").split(" (")[0].casefold()
    sentence = text[:100].split(". ")[0].casefold()
    tokens = re.sub(r"[,.:;()]", " ", sentence)
    return bool(title) and f" {title} " in f" {tokens} " and not _REJECT.search(text)


def _paragraphs(tok, education, held, meta):
    # Both sources pass through the same global numeric-normalized 12-gram
    # set and four-paragraph article cap. No fragments or token truncation.
    counts = Counter()
    def candidates():
        for url, row in education:
            if len(row) <= 226:
                yield url, tok.decode(row[1:-1].tolist())
        with (corpus.DATA/corpus.FILES[0]).open() as f:
            for line in f:
                url, ids = json.loads(line)
                if corpus.partition(url):
                    raise ValueError("Development article in training file")
                yield url, tok.decode(ids)

    def screened():
        for url, text in candidates():
            if (_opening(url,text) and corpus.eligible(text) and prose.eligible(url,text)
                    and not held.matches(shape(text))):
                yield url, text

    rows = []
    for url,ids in corpus.select(screened(), set(), tok, held):
        rows.append(np.asarray([BOS,*ids,EOS], dtype=np.uint16))
        counts[url] += 1
    meta["articles"] = len(counts)
    return rows


def _readings(rows):
    """Check the two questions per passage and both versions of the evidence."""
    for unit in curated.units(rows,4):
        bodies = []
        for _,q,a in unit:
            cue,body,question = q.split("\n\n")
            if not question or "unknown" not in cue or (a != "unknown" and body.count(a) != 1):
                raise ValueError("Unverified reading span")
            bodies.append(body)
        if (len({k for k,q,a in unit}) != 1 or bodies[0] != bodies[1] or bodies[2] != bodies[3]
                or bodies[0] == bodies[2] or any(unit[i][2] == unit[i+1][2] for i in (0,2))):
            raise ValueError("Broken reading contrast")
        for left,right in zip(unit[:2],unit[2:],strict=True):
            if (left[1].split("\n\n")[-1] != right[1].split("\n\n")[-1] or
                    (left[2] == "unknown") != (right[2] == "unknown") or
                    left[2] == right[2] != "unknown"):
                raise ValueError("Misaligned counterfactual")
    return rows


def _program_body(source):
    """Ignore signature spelling, preserving argument order, builtins and constants."""
    tree = ast.parse(source)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError("Expected one checked function")
    fn = tree.body[0]
    args = fn.args
    if (fn.decorator_list or args.defaults or args.kwonlyargs or args.vararg or args.kwarg):
        raise ValueError("Expected an undecorated function with positional arguments")
    # The pinned renderers avoid shadowing arguments. These placeholders cannot
    # collide with a real identifier. No code is executed during comparison.
    names = {a.arg:f"${i}" for i,a in enumerate(args.posonlyargs + args.args)}
    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and node.id in names:
            node.id = names[node.id]
    return tuple(ast.dump(node) for node in fn.body)


def _verified(meta, protected, tok):
    """Use pinned executable checks, and restore pairs shuffled by the 2.0 fit."""
    records, proof = curated.read()
    extra, evidence = balanced.read()
    _,dev,manifest = old.load()
    _,dev_text,articles = corpus.load()
    parents = [ROOT/"model"/name for name in
               ("nano20/candidate.json","nano21/candidate.json","nano22/balanced_fits.json")]
    base, prior, trial = (json.loads(p.read_text()) for p in parents)
    if (manifest != base["training"]["lessons"] or articles != base["training"]["prose"]["data"]
            or proof != prior["lessons"] or evidence != trial["data"]):
        raise ValueError("Changed historical lessons or verification records")
    checks = proof["checks"] + [evidence["checks"]["programs"]]
    if any(c["checks"] != 10*c["functions"] or c["functions"] <= 0 for c in checks):
        raise ValueError("Incomplete program probes")
    protected.update(normal(q) for _,q,a in dev + records["dev"])
    protected.update(normal(row[1]) for group in extra["dev"].values() for row in group)
    # The pilot diagnoses code loss on these 2.1 programs. A 2.2b exercise
    # can have a new prompt, function name and annotations but the same body.
    blocked = {_program_body(a) for k,_,a in records["dev"] if k == "program"}
    if len(blocked) != 128:
        raise ValueError("Incomplete or repeated development program bodies")
    meta["development_program_bodies"] = len(blocked)
    for row in dev_text:
        text = tok.decode(row[1:-1].tolist())
        protected.update((normal(text),shape(text)))

    original_filter = corpus.screen()
    language = old.grounding.build(original_filter)[0]
    reasoning = [pair for make in (old.sequence.links,old.sequence.arithmetic)
                 for pair in old.sequence.pairs(make,original_filter,2063,512,False)]
    turns = json.loads((old.DATA/"train.json").read_text())
    for kind,rows in (("instruction", language), ("reasoning", reasoning)):
        if sorted(rows) != sorted((q,a) for k,q,a in turns if k == kind):
            raise ValueError("Unverified 2.0 " + kind)
    groups = defaultdict(list)
    for _,stage in records["stages"]:
        for row in stage:
            groups[row[0]].append(row)
    earlier = {(q,a):k for k,q,a in replay.load()}
    # Rehearse constructed keys and checked extraction, leaving legacy
    # implementation and execution examples outside the checked code quota.
    practice = [r for r in groups["earlier"] if earlier[r[1],r[2]] not in
                ("implementation","execution","trace")]
    current = extra["arms"]["balanced"]
    for row in current["instruction"]:
        balanced.writing.verify(*row)
    fresh = _readings(lessons.training())
    meta.update(pins={str(p.relative_to(ROOT)):digest(p) for p in parents},
                checks=checks, corpus=articles["files"], replay=digest(replay.HERE/"curriculum.json"),
                lessons=digest(Path(lessons.__file__)), readings=fingerprint(fresh))
    return [
        ("code", "21", 2, groups["program"]),
        ("code", "22b", 2, current["program"]),
        ("instruction", "26", 4, fresh),
        ("instruction", "22b", 2, current["instruction"]),
        ("instruction", "21", 2, groups["instruction"]),
        ("instruction", "20", 2, [("instruction",q,a) for q,a in language]),
        ("reasoning", "21", 2, groups["reasoning"]),
        ("reasoning", "20", 2, [("reasoning",q,a) for q,a in reasoning]),
        ("earlier", "21", 1, practice),
    ], blocked


def _admit(sources, tok, held, meta, blocked):
    seen = set()
    groups = defaultdict(list)
    for kind, origin, size, rows in sources:
        encoded = encode_pairs(tok, ((q,a) for _,q,a in rows))
        stats = Counter()
        if kind == "code" and (size != 2 or not blocked):
            raise ValueError("Code admission needs paired exercises and reserved bodies")
        for unit in curated.units(rows,size):
            ids = [next(encoded) for row in unit]
            forms = {normal(q) for _,q,a in unit}
            if size == 2 and (unit[0][0] != unit[1][0] or unit[0][2] == unit[1][2]):
                raise ValueError("Invalid paired supervision")
            if kind == "code":
                hits = sum(_program_body(a) in blocked for _,_,a in unit)
                if hits:
                    stats["body_matches"] += hits
                    stats["excluded_pairs"] += 1
                    continue
            if len(forms) != size or seen & forms:
                stats["duplicate"] += size
            elif max(map(len,ids)) > MAX_ROW:
                stats["oversized"] += size
            elif any(held.matches(s) for _,q,a in unit for s in (q,a)):
                stats["reserved"] += size
            else:
                seen.update(forms)
                groups[kind].append(ids)
                stats["rows"] += size
                stats["targets"] += sum(len(r)-1 for r in ids)
        meta[f"{kind}_{origin}"] = dict(stats)
    return groups


def _check_programs(rows, tok, blocked):
    """Recheck the exact selected answer tokens, including any repeated rows."""
    count = 0
    for kind,row in rows:
        if kind != "code":
            continue
        ids = row.tolist()
        if ids.count(ASSISTANT) != 1 or ids[-1] != EOS:
            raise ValueError("Invalid encoded program")
        if _program_body(tok.decode(ids[ids.index(ASSISTANT)+1:-1])) in blocked:
            raise ValueError("Development program body in selected training data")
        count += 1
    return count


def _summary(rows, limit):
    uses = Counter(r.tobytes() for r in rows)
    if not uses or max(uses.values()) > limit:
        raise ValueError("Empty or over-repeated source")
    return dict(rows=len(rows), targets=sum(len(r)-1 for r in rows), unique=len(uses),
                exposures={str(n):count for n,count in sorted(Counter(uses.values()).items())},
                unique_targets=sum(len(k)//2-1 for k in uses))


def _arm(mix, groups, paragraphs):
    if sum(mix.values()) != 100:
        raise ValueError("Wrong mixture")
    result, stats = [], {}
    for kind, pct in mix.items():
        if kind == "prose":
            continue
        units = groups[kind]
        want = BUDGET*pct//100
        if 4*sum(len(r)-1 for unit in units for r in unit) < want:
            raise ValueError(f"Insufficient verified {kind} within four passes")
        rows = curated.select(list(reversed(units))*4, want, lambda unit:sum(len(r)-1 for r in unit))
        stats[kind] = _summary(rows,4)
        stats[kind]["answer_targets"] = sum(len(r)-r.tolist().index(ASSISTANT)-1 for r in rows)
        result.extend((kind,r) for r in rows)
    remaining = BUDGET - sum(v["targets"] for v in stats.values())
    sizes = [len(r)-1 for r in paragraphs]
    if 2*sum(sizes) < remaining:
        raise ValueError("Insufficient verified prose within two passes")
    # Distinct pass indices so exact-fill backtracking never removes the
    # wrong occurrence from the second pass.
    order = list(reversed(range(2*len(sizes))))
    ids = curated.fill(order,remaining,sizes*2)
    rows = [paragraphs[i%len(sizes)] for i in ids]
    stats["prose"] = _summary(rows,2)
    result.extend(("prose",r) for r in rows)
    if sum(len(r)-1 for k,r in result) != BUDGET:
        raise ValueError("Unmatched prediction budget")
    h = sha256()
    for kind,row in result:
        h.update(kind.encode()+b"\0"+row.astype("<u2",copy=False).tobytes())
    return result, dict(groups=stats, targets=BUDGET, sha256=h.hexdigest())


def audit(held):
    """Reproduce the excluded encyclopedia screen without admitting it to a fit."""
    tok, meta, protected = Tokenizer(), {}, set(held.exact)
    _verified(meta,protected,tok)
    candidates = _education(tok,protected,meta)
    rows = _paragraphs(tok,candidates,curated.Filter(protected),meta)
    return _summary(rows,1)


def narratives(sources, tok, screen):
    """Partition paired scenes first so reading prompts do not duplicate prose."""
    pool, paragraphs, seen = [], [], set()
    for kind, origin, size, rows in sources:
        if origin == "26":
            units = curated.units(rows,4)
            Random(26109).shuffle(units)
            for unit in units[384:]:
                bodies = [q.split("\n\n")[1] for _,q,_ in unit[::2]]
                if any(screen.matches(b) or screen.matches(shape(b)) for b in bodies):
                    continue
                for body in bodies:
                    if normal(body) in seen or len(tok.encode(body)) > 224:
                        raise ValueError("Duplicate or overlong reviewed scene")
                    seen.add(normal(body))
                    ids = tok.encode(body)
                    if tok.decode(ids) != body:
                        raise ValueError("Narrative encoding changed")
                    paragraphs.append(np.asarray([BOS,*ids,EOS], dtype=np.uint16))
            rows = [r for unit in units[:384] for r in unit]
            if any(normal(q.split("\n\n")[1]) in seen for _,q,_ in rows):
                raise ValueError("Scene reused in two categories")
        pool.append((kind,origin,size,rows))
    return pool, paragraphs


def build(held):
    """Prepare both arms in memory only. Training performs the final batch shuffle."""
    tok = Tokenizer()
    meta = dict(builder=digest(Path(__file__)), sources={}, inventory={}, arms={})
    protected = set(held.exact)
    sources, blocked = _verified(meta["sources"],protected,tok)
    # Preserve all early development exclusions, including articles.
    _education(tok,protected,meta["sources"])
    screen = curated.Filter(protected)
    sources, paragraphs = narratives(sources,tok,screen)
    meta.update(reserved=len(protected), exclusions=fingerprint(sorted(protected)))
    groups = _admit(sources,tok,screen,meta["inventory"],blocked)
    meta["inventory"]["prose"] = _summary(paragraphs,1)
    # A common order gives matching prefixes within each category.
    rng = Random(260041)
    for units in groups.values():
        rng.shuffle(units)
    rng.shuffle(paragraphs)
    pools = {}
    for arm,mix in MIX.items():
        pools[arm],meta["arms"][arm] = _arm(mix,groups,paragraphs)
        checked = _check_programs(pools[arm],tok,blocked)
        if not checked or checked != meta["arms"][arm]["groups"]["code"]["rows"]:
            raise ValueError("Incomplete selected program check")
        meta["arms"][arm]["program_bodies_checked"] = checked
    if digest(Path(__file__)) != meta["builder"] or digest(Path(lessons.__file__)) != meta["sources"]["lessons"]:
        raise ValueError("Builder or training source changed during selection")
    return pools,meta
