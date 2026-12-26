"""Disjoint public pilot using the expanded packet's templates and strict graders.

Selection before inference, after excluding the expanded IDs and RepoQA snippets:
rank by SHA-256 of 'axiom-holdout18:' + str(key). Take 16 supported single-rule
IFEval keys and 16 bare-integer GSM8K row indices. Keep all required-only BFCL
integer signatures with unique supported values, excluding repeated reference
calls. In RepoQA file order, greedily take the first ranked unused valid triple
(key = (repo_index, i, j, k)) fitting 4500 characters and 1661 Nano tokens,
up to three triples per repo. Rotate target positions as in the public pilot.
No model outputs, canonical solutions or network access are used for selection.
"""
from hashlib import sha256
import json
from pathlib import Path
import re

from evals import public_repoqa, public_tasks

PACKET = Path(__file__).with_name("holdout18_manifest.json")
SHA256 = "50f3104c90489f440869231107d676d93da382fa581466b467a61116686f0ee9"
SUITES = ("repoqa", "ifeval", "bfcl", "gsm8k")
CACHE = PACKET.resolve().parents[1] / "local/public"


def _repoqa(picks):
    path = CACHE / public_repoqa.FILE
    if path.is_symlink() or not path.is_file():
        raise ValueError("Invalid RepoQA cache")
    with path.open("rb") as stream:
        repos = public_repoqa._read(stream.read(72_000_001))
    for position, (index, *choices) in enumerate(picks):
        repo = repos[index]
        needles = [repo["needles"][i] for i in choices]
        snippets = []
        for fn in needles:
            code = repo["content"][fn["path"]].encode()[fn["start_byte"]:fn["end_byte"]].decode()
            if not code.startswith("def " + fn["name"] + "("):
                raise ValueError("RepoQA source offsets changed")
            snippets.append(code)
        needle = needles[position % 3]
        prompt = ("Identify the Python function described below. Return only its exact name.\n"
                  + needle["description"] + "\n\n".join(snippets))
        yield dict(suite="repoqa", id=repo["repo"] + "/" + needle["name"],
                   prompt=prompt, expected=needle["name"], source=repo["commit_sha"])


def _bfcl(keys):
    questions = {r["id"]: r for r in public_tasks._rows(CACHE, public_tasks._FILE)}
    refs = {r["id"]: r for r in public_tasks._rows(CACHE, "answers_" + public_tasks._FILE)}
    for key in keys:
        row = questions[key]
        (function,) = row["function"]
        name = function["name"]
        spec = function["parameters"]
        props = spec["properties"]
        (reference,) = refs[key]["ground_truth"]
        params = reference[name]
        if (set(spec["required"]) != props.keys() or props.keys() != params.keys()
                or any(p["type"] != "integer" for p in props.values())
                or any(len(v) != 1 or type(v[0]) is not int for v in params.values())):
            raise ValueError("Unsupported BFCL reference")
        signature = ", ".join(f"{k}: int" for k in spec["required"])
        question = row["question"][0][0]["content"]
        prompt = f"{question}\nFunction: {name}({signature}). Reply only with a Python call using keyword arguments."
        case = dict(suite="bfcl", id=key, prompt=prompt, function=name, params=params)
        call = ", ".join(f"{k}={v[0]}" for k, v in params.items())
        if not public_tasks.grade(case, f"{name}({call})"):
            raise ValueError("Unscorable BFCL reference")
        yield case


def cases():
    data = PACKET.read_bytes()
    if sha256(data).hexdigest() != SHA256:
        raise ValueError("Holdout manifest hash mismatch")
    picks = json.loads(data)
    result = list(_repoqa(picks["repoqa"]))
    instructions = {r["key"]: r for r in public_tasks._rows(CACHE, "input_data.jsonl")}
    for key in picks["ifeval"]:
        row = instructions[key]
        (rule,) = row["instruction_id_list"]
        (params,) = row["kwargs"]
        if (rule not in ("startend:quotation", "detectable_format:number_bullet_lists")
                and not (rule == "keywords:frequency" and params["relation"] == "at least")):
            raise ValueError("Unsupported IFEval instruction")
        result.append(dict(suite="ifeval", id=f"ifeval_{key}", prompt=row["prompt"],
                           rule=rule, params=params))
    result.extend(_bfcl(picks["bfcl"]))
    math = public_tasks._rows(CACHE, "test.jsonl")
    for index in picks["gsm8k"]:
        row = math[index]
        expected = row["answer"].split("#### ")[-1].strip()
        if not re.fullmatch(r"-?[0-9]+", expected):
            raise ValueError("Expected an integer")
        prompt = row["question"] + "\nReply only with the final integer."
        result.append(dict(suite="gsm8k", id=f"gsm8k_{index}", prompt=prompt, expected=expected))
    return result


def grade(case, answer):
    if case["suite"] == "repoqa":
        return public_repoqa.grade(case, answer)
    return public_tasks.grade(case, answer)
