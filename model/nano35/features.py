"""Word representations and supervision. Predictions never receive gold candidates."""
from collections import Counter, defaultdict
import re

import numpy as np
from .corpus import WORDS

PAD, CLS, MASK, UNK, START = range(5)
OFFSET = 5
LIMIT = 192
MAX_CODE = 64
PRESERVE, READ, WRITE = range(3)
NUM = {s:str(i) for i,s in enumerate("zero one two three four five six seven eight nine".split())}
LEX = re.compile(r"\w+| +|[^\w ]")
WIDTH = 20


def key(word):
    lower = word.casefold()
    return NUM.get(lower, lower)


def lexicon(data):
    counts = Counter()
    symbols = set()
    for text in data["paragraphs"]:
        counts.update(map(key, WORDS.findall(text)))
    for kind, q, a in data["train"]:
        counts.update(map(key, WORDS.findall(q)))
        if kind == "code":
            symbols.update(LEX.findall(a))
    common = [s for s, n in sorted(counts.items(), key=lambda p:(-p[1], p[0]))[:8192] if n >= 4]
    return dict(vocab={w:i+OFFSET for i,w in enumerate(common)}, symbols=sorted(symbols))


def words(text, vocab):
    """Features of each mention relative to the question and to repeated context."""
    raw = WORDS.findall(text)
    if not raw or len(raw)+1 > LIMIT:
        return
    spans, question, sentence, end = [], set(), 0, 0
    for match in re.finditer(r"[^.?!;\n]+[.?!;]?|[.?!;]", text):
        length = len(WORDS.findall(match[0]))
        if match[0].endswith("?"):
            question.update(range(end, end+length))
        end += length
        spans.extend([sentence]*length)
        sentence += 1
    if len(spans) != len(raw):
        raise ValueError("Inconsistent lexical segmentation")
    keys = list(map(key, raw))
    query = {keys[i] for i in question}
    hits = Counter(keys)
    locations = defaultdict(set)
    weight = [0.]*sentence
    for i, k in enumerate(keys):
        if i not in question and len(k) > 1:
            locations[k].add(spans[i])
            if k in query:
                weight[spans[i]] += min(1., vocab.get(k, 1024)/256.)/hits[k]
    links = [0.]*sentence
    for k, places in locations.items():
        if len(places) == 2:
            a, b = sorted(places)
            ratio = min(1., vocab.get(k, 1024)/256.)
            links[a] = max(links[a], weight[b]*ratio)
            links[b] = max(links[b], weight[a]*ratio)
    numbers, shape = 0, [[0.]*WIDTH]
    for i, (s, k, j) in enumerate(zip(raw, keys, spans, strict=True)):
        eligible = i not in question and s.isalpha() and k not in query and hits[k] == 1
        number = k.isdigit()
        numbers += number
        shape.append([eligible, i in question, k in query, s.isalpha(), s.istitle(),
                      s.isupper(), s.islower(), number, number and numbers == 1,
                      number and numbers == 2, min(1., len(k)/10), min(1., hits[k]/4),
                      hits[k] == 1, i == 0 or spans[i-1] != j, i/len(keys), j/sentence,
                      min(1., weight[j]), min(1., links[j]), min(1., vocab.get(k, 1024)/256.),
                      len(locations[k]) == 2])
    ids = np.array([CLS]+[vocab.get(k, UNK) for k in keys], np.int32)
    return raw, ids, np.array(shape, np.float32)


def examples(data, spec):
    vocab = spec["vocab"]
    symbols = {s:i+1 for i,s in enumerate(spec["symbols"])}
    language = []
    for p in data["paragraphs"]:
        ids = [CLS]+[vocab.get(key(w), UNK) for w in WORDS.findall(p)]
        if not 2 <= len(ids) <= LIMIT:
            raise ValueError("Invalid pretraining paragraph")
        language.append(np.asarray(ids, np.int32))
    tasks, omitted = [], Counter()
    for kind, q, a in data["train"]:
        row = words(q, vocab)
        if row is None:
            if kind == "code":
                raise ValueError("Unsupported program request")
            omitted[kind] += 1
            continue
        raw, ids, shape = row
        mode, target, code = PRESERVE, 0, []
        if kind == "code":
            parts = LEX.findall(a)
            if "".join(parts) != a or len(parts) >= MAX_CODE:
                raise ValueError("Program tokenization did not round-trip")
            mode, code = WRITE, [symbols[s] for s in parts]+[0]
        elif a is not None and kind != "missing":
            if raw.count(a) != 1 or not shape[raw.index(a)+1, 0]:
                omitted[kind] += 1
                continue
            mode, target = READ, raw.index(a)+1
        tasks.append((ids, shape, mode, target, code))
    if set(omitted).intersection(("article", "account", "code")):
        raise ValueError("Unrepresentable new labels "+str(omitted))
    return language, tasks, dict(omitted)
