"""Short public pilots, not full leaderboard protocols. No inference or tool dispatch.

IFEval checks only the requested formatting or keyword constraint. GSM8K
requests a bare integer. BFCL v4 simple Python uses a compact signature
and a single keyword call, scored as data without executing any expression.
These are fictional benchmark signatures, including the two math examples.
Their keyword conventions are not those of the Python standard library.
The selected IDs are fixed before generation. Only prepare() uses the network.
"""
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.request import urlopen


_RAW = "https://raw.githubusercontent.com/"
_BFCL = ("ShishirPatil/gorilla/58f57e9124ea981403792dd51e00a6577e621fae/"
         "berkeley-function-call-leaderboard/bfcl_eval/data/")
_FILE = "BFCL_v4_simple_python.json"
_SOURCES = {
    "input_data.jsonl": (
        "google-research/google-research/26d8ccdab6fec61b5c83ad6327ea8bda9e580288/"
        "instruction_following_eval/data/input_data.jsonl",
        "67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49"),
    "test.jsonl": (
        "openai/grade-school-math/b0bb162abedc65e1fdd8e93ed090fd7598ee68bc/"
        "grade_school_math/data/test.jsonl",
        "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"),
    _FILE: (_BFCL + _FILE,
            "82dd63ba502eb2520c6b5d1d9a5c4b590e03ff261565175561f6228a367d1991"),
    "answers_" + _FILE: (_BFCL + "possible_answer/" + _FILE,
                         "38b1bc7469d1de73a812ffce9e2b10a1d8812425fd090ed314066ccec76d0ceb"),
}


def _verified(name, stream):
    data = stream.read(1_000_001)
    if sha256(data).hexdigest() != _SOURCES[name][1]:
        raise ValueError(f"Unexpected public dataset checksum for {name}")
    return data


def _cached(cache, name):
    path = cache / name
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or invalid public dataset: {name}. Prepare public data first.")
    with path.open("rb") as stream:
        return _verified(name, stream)


def prepare(cache: Path):
    cache.mkdir(parents=True, exist_ok=True)
    for name, (source, _) in _SOURCES.items():
        path = cache / name
        if path.is_symlink() or path.exists():
            _cached(cache, name)
            continue
        with urlopen(_RAW + source, timeout=60) as stream:
            data = _verified(name, stream)
        with path.open("xb") as dest:
            dest.write(data)


def _rows(cache, name):
    return [json.loads(line) for line in _cached(cache, name).splitlines()]


def cases(cache: Path, expanded=False):
    selected = []
    instructions = {r["key"]: r for r in _rows(cache, "input_data.jsonl")}
    keys = (2015, 2314, 3091)
    if expanded:
        keys += (102, 122, 1286, 1393, 1498, 1634, 1776)
    for key in keys:
        row = instructions[key]
        selected.append(dict(suite="ifeval", id=f"ifeval_{key}", prompt=row["prompt"],
                             rule=row["instruction_id_list"][0], params=row["kwargs"][0]))

    questions = {r["id"]: r for r in _rows(cache, _FILE)}
    refs = {r["id"]: r for r in _rows(cache, "answers_" + _FILE)}
    indexes = (1, 24, 272)
    if expanded:
        indexes += (4, 11, 18, 27, 140, 259, 336)
    for index in indexes:
        key = f"simple_python_{index}"
        row = questions[key]
        question = row["question"][0][0]["content"]
        function = row["function"][0]
        name = function["name"]
        signature = ", ".join(f"{k}: int" for k in function["parameters"]["required"])
        prompt = f"{question}\nFunction: {name}({signature}). Reply only with a Python call using keyword arguments."
        selected.append(dict(suite="bfcl", id=key, prompt=prompt, function=name,
                             params=refs[key]["ground_truth"][0][name]))

    math = _rows(cache, "test.jsonl")
    indexes = (462, 305, 595)
    if expanded:
        indexes += tuple(range(7))
    for index in indexes:
        row = math[index]
        prompt = row["question"] + "\nReply only with the final integer."
        selected.append(dict(suite="gsm8k", id=f"gsm8k_{index}", prompt=prompt,
                             expected=row["answer"].split("#### ")[-1].strip()))
    return selected


def _call_matches(answer, name, params):
    match = re.fullmatch(re.escape(name) + r"\s*\(([^()]*)\)", answer)
    if not match:
        return False
    seen = set()
    for item in match[1].split(","):
        arg = re.fullmatch(r"([a-z][a-z0-9_]*)\s*=\s*(0|[1-9][0-9]{0,8})", item.strip())
        if not arg or arg[1] in seen or int(arg[2]) not in params.get(arg[1], ()):
            return False
        seen.add(arg[1])
    return seen == params.keys()


def grade(case, answer: str) -> bool:
    answer = answer.strip()
    if not answer:
        return False
    if case["suite"] == "gsm8k":
        return answer == case["expected"]
    if case["suite"] == "bfcl":
        return _call_matches(answer, case["function"], case["params"])
    if case["suite"] == "ifeval":
        params = case["params"]
        if case["rule"] == "startend:quotation":
            return len(answer) > 1 and answer[0] == answer[-1] == '"'
        if case["rule"] == "detectable_format:number_bullet_lists":
            stars = re.findall(r"^\s*\*[^*].*$", answer, re.M)
            dashes = re.findall(r"^\s*-.*$", answer, re.M)
            return len(stars) + len(dashes) == params["num_bullets"]
        if case["rule"] == "keywords:frequency" and params["relation"] == "at least":
            return len(re.findall(re.escape(params["keyword"]), answer, re.I)) >= params["frequency"]
    raise ValueError("Unsupported pilot scoring rule")
