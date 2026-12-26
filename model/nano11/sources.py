"""Deterministic, offline source selection. No model-generated labels."""
from collections import Counter
import hashlib
import re
import unicodedata

WIKI_SHA = "31bded16768a47c286becd292079122f5d7d4397a17b87d4250a00ccd581e6f0"
SKIP = re.compile(r'https?://|www\.|\[|\]|\{\{|\}\}|\||\ufffd|\(\s*\)|@|<[^>]+>|'
                  r'\b(?:qwen|chatgpt|benchmark|redirect|disambiguation|may refer to|isbn|'
                  r'penis|sex|sexual|naked|pornography|rape|fuck|shit|suicide|billboard|movie|thriller|single chart|lyrics|copyright|citation needed|external links|references|see also)\b', re.I)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def normal(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def education(path):
    import pyarrow.parquet as pq
    if digest(path) != WIKI_SHA:
        raise ValueError("Expected the pinned Wikimedia 20231101.simple shard")
    seen = set()
    for batch in pq.ParquetFile(path).iter_batches(2048):
        for doc in batch.to_pylist():
            if not doc["title"] or doc["title"].startswith("List of "):
                continue
            for line in doc["text"].splitlines():
                line = " ".join(line.split())
                if not 110 <= len(line) <= 3000 or SKIP.search(line):
                    continue
                if not line[0].isupper() or line[-1] not in '.!?' or '"' in line or line.count("(") != line.count(")"):
                    continue
                words = normal(line).split()
                if (len(words)<20 or len(set(words))<len(words)*.43 or
                        sum(c.isalpha() for c in line)<len(line)*.68 or
                        sum(c.isdigit() for c in line)>len(line)*.05 or
                        Counter(words).most_common(1)[0][1] > len(words)*.18):
                    continue
                # Collapse repeated passages, including date and population variants.
                key = hashlib.sha256(re.sub(r'\d+', '#', ' '.join(words)).encode()).digest()
                if key in seen:
                    continue
                seen.add(key)
                yield doc["url"], line
