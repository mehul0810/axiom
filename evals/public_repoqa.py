"""Compact RepoQA Python function identification, not the long-context SNF metric."""
import hashlib
import json
from urllib.request import urlopen

FILE = "repoqa-2024-06-23.json"
URL = "https://github.com/evalplus/repoqa/releases/download/dev-dataset/" + FILE
SHA = "bd3f7cab47283cdeccee20daea31af587b680cf8f9db192ab4da1037730cd6e2"
# Three snippets from the same repository. Vary the target position.
PICKS = ((0, (4, 2, 5)), (1, (1, 8, 7)), (2, (1, 2, 7)))


def _read(data):
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("RepoQA dataset hash mismatch")
    return json.loads(data)["python"]


def prepare(cache):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / FILE
    if not path.exists():
        with urlopen(URL, timeout=90) as response:
            data = response.read(72_000_001)
        _read(data)
        with path.open("xb") as out:
            out.write(data)


def cases(cache, expanded=False):
    with (cache / FILE).open("rb") as stream:
        repos = _read(stream.read(72_000_001))
    result = []
    picks = PICKS
    if expanded:
        picks += ((3, (3, 8, 0)), (4, (8, 9, 4)), (5, (9, 8, 2)), (6, (4, 3, 7)),
                  (7, (7, 8, 2)), (8, (8, 0, 5)), (0, (6, 4, 2)))
    for position, (index, choices) in enumerate(picks):
        target = position % 3
        repo = repos[index]
        snippets = []
        for i in choices:
            fn = repo["needles"][i]
            code = repo["content"][fn["path"]].encode()[fn["start_byte"]:fn["end_byte"]].decode()
            if not code.startswith("def " + fn["name"] + "("):
                raise ValueError("RepoQA source offsets changed")
            snippets.append(code)
        needle = repo["needles"][choices[target]]
        prompt = ("Identify the Python function described below. Return only its exact name.\n"
                  + needle["description"] + "\n\n".join(snippets))
        result.append(dict(suite="repoqa", id=repo["repo"] + "/" + needle["name"],
                           prompt=prompt, expected=needle["name"], source=repo["commit_sha"]))
    return result


def grade(case, answer):
    return answer.strip() == case["expected"]
