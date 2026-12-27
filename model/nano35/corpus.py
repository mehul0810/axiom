"""Select article-disjoint English paragraphs and human-aligned single-word questions."""
from collections import Counter
from hashlib import sha256
import json
from random import Random
import re

from model.nano.data import BASE
from model.nano11.sources import digest, normal
from model.nano29.prepare import read

SOURCE = BASE / "experiment35/train-v2.0.json"
SHA = "68dcfbb971bd3e96d5b46c7177b16c1a4e7d4bdef19fb204502738552dede002"
URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json"
WORDS = re.compile(r"\w+|[^\w\s]")
BAD = re.compile(r"[\x00-\x1f<>{}\[\]|\\#@]|https?://|www\.|citation needed|\.{3}|�", re.I)
STYLES = (
    "{p}\n{q}\nAnswer in one word.",
    "{q}\nUse this passage to answer in a single word.\n{p}",
    "Read the account and give a one-word answer.\n{p}\n{q}",
    "One word, please.\n{q}\n\n{p}",
)


def quality(p):
    if not 165 <= len(p) <= 900 or BAD.search(p) or p[-1] not in '.!"”' or "?" in p:
        return False
    tokens = WORDS.findall(p)
    words = [w.casefold() for w in tokens if w.isalpha()]
    return (32 <= len(words) and len(tokens) <= 138 and len(set(words)) >= .52 * len(words)
            and len(words) >= .68 * len(tokens) and len(re.findall(r"[.!]", p)) >= 2
            and max(map(len, tokens)) <= 24 and sum(c.isascii() for c in p) >= .97 * len(p))


def aligned(p, qa):
    if qa["is_impossible"] or len(qa["answers"]) != 1:
        return
    label = qa["answers"][0]
    a, start = label["text"], label["answer_start"]
    q = qa["question"].strip()
    if (not re.fullmatch(r"[A-Za-z]{3,19}", a) or BAD.search(q) or not q.endswith("?")
            or q.count("?") != 1 or not 5 <= len(q.split()) <= 22 or q[0].islower()
            or not re.match(r"^(Who|What|Which|Where|When|How)\b", q)
            or len(WORDS.findall(q)) > 24):
        return
    if type(start) is not int or start < 0 or p[start:start+len(a)] != a:
        raise ValueError("Incorrect source offset")
    match = list(re.finditer(r"(?<![\w'-])" + a + r"(?![\w'-])", p, re.I))
    if len(match) != 1 or match[0].start() != start or p.casefold().count(a.casefold()) != 1:
        return
    anchors = set(w.casefold() for w in WORDS.findall(q) if len(w) > 3)
    if a.casefold() in q.casefold() or not (anchors & set(WORDS.findall(p.casefold()))):
        return
    if len(set(q.casefold().split())) < .76 * len(q.split()):
        return
    return q, a


def articles(source=SOURCE):
    if digest(source) != SHA:
        raise ValueError("Expected the pinned Stanford SQuAD 2.0 training file")
    raw = json.loads(source.read_text())
    if raw["version"] != "v2.0" or len(raw["data"]) != 442:
        raise ValueError("Wrong article inventory")
    for article in raw["data"]:
        key = normal(article["title"])
        part = "dev" if int(sha256(key.encode()).hexdigest(), 16) % 10 == 0 else "train"
        for item in article["paragraphs"]:
            p = item["context"]
            if quality(p):
                yield part, key, p, item["qas"]


def build():
    from model.nano11.prepare import Screen
    from .features import words
    rng = Random(3501)
    prose, rows, dev, titles, questions = [], [], [], {}, set()
    # Admit at most one question per paragraph. Hold back whole articles,
    # including unlabelled text, before fitting word counts or embeddings.
    candidates = list(articles())
    rng.shuffle(candidates)
    held = Screen({normal(p) for part, _, p, _ in candidates if part == "dev"})
    seen = set()
    for part, title, p, qas in candidates:
        if normal(p) in seen or (part == "train" and held.matches(normal(p))):
            continue
        seen.add(normal(p))
        if part == "train":
            prose.append(p)
        rng.shuffle(qas)
        for qa in qas:
            pair = aligned(p, qa)
            if not pair or normal(pair[0]) in questions:
                continue
            q, a = pair
            prompt = rng.choice(STYLES).format(p=p, q=q)
            raw, _, shape = words(prompt, {})
            if len(raw) > 180 or raw.count(a) != 1 or not shape[raw.index(a)+1, 0]:
                continue
            questions.add(normal(q))
            if part == "train":
                rows.append(("article", prompt, a))
            elif len(dev) < 128:
                dev.append(("article", prompt, a))
            titles[title] = part
            break
    n = len(prose)
    for p in read()["prose"]:
        if quality(p) and normal(p) not in seen and not held.matches(normal(p)):
            seen.add(normal(p))
            prose.append(p)
    # A question or instruction can complete a shared 12-word span
    # even when the two source paragraphs have distinct article titles.
    reserve = Screen({normal(q) for _, q, _ in dev})
    removed = sum(reserve.matches(normal(q)) for _, q, _ in rows)
    rows = [r for r in rows if not reserve.matches(normal(r[1]))]
    if len(dev) != 128 or n < 4000 or len(rows) < 1000:
        raise ValueError("Insufficient verified article coverage")
    return prose, rows, dev, dict(article_texts=n, books=len(prose)-n, questions=len(rows), overlaps=removed,
                                  question_articles=dict(Counter(titles.values())), held_questions=len(dev))
