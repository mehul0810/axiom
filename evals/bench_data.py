"""Offline first-response prompts. No submissions are run or official scores inferred.

For additional suites place UTF-8 upstream JSONL exports in local/public:
livecodebench.jsonl (question_id, question_content, optional starter_code),
ruler.jsonl (one task/length, index, input, optional answer_prefix), or
mmlu_pro.jsonl (question_id, question, options, answer letter).
These owner-supplied exports may be subsets. Record source revision and
selection separately. Only the six built-in datasets have upstream checksums.
"""
import gzip
import json
from io import BytesIO
from zipfile import ZipFile

from evals import public_code, public_tasks
from evals.public import CACHE


def _polyglot():
    with ZipFile(BytesIO(public_code._archive(CACHE, "polyglot"))) as archive:
        for path in sorted(archive.namelist()):
            if not path.endswith("/.meta/config.json"):
                continue
            root = path.removesuffix(".meta/config.json")
            _, language, _, _, name, _ = root.split("/")
            files = json.loads(archive.read(path))["files"]["solution"]
            sections = [f"Implement this {language} exercise. Return each filename "
                        "followed by its complete replacement in a fenced code block."]
            for doc in ("introduction", "instructions", "instructions.append"):
                key = root + ".docs/" + doc + ".md"
                if doc == "instructions" or key in archive.NameToInfo:
                    sections.append(archive.read(key).decode())
            for filename in files:
                sections.append(f"{filename}\n```\n{archive.read(root + filename).decode()}\n```")
            yield dict(id=f"{language}/{name}", prompt="\n\n".join(sections))


def _text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected non-empty benchmark text")
    return value


def _export(suite):
    path = CACHE / (suite + ".jsonl")
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 256 * 1024**2:
        raise ValueError(f"Missing or invalid {path.name} in local/public (256 MiB limit)")
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                key = row["index" if suite == "ruler" else "question_id"]
                if type(key) not in (str, int):
                    raise ValueError
                item = dict(id=_text(str(key)))
                if suite == "mmlu_pro":
                    options = row["options"]
                    if not isinstance(options, list) or not 2 <= len(options) <= 10:
                        raise ValueError
                    letters = "ABCDEFGHIJ"[:len(options)]
                    if row["answer"] not in list(letters):
                        raise ValueError
                    choices = [f"{k}. {_text(v)}" for k, v in zip(letters, options)]
                    item["prompt"] = "\n".join([_text(row["question"]), *choices,
                                                  "Reply with only the correct letter."])
                    item["target"] = row["answer"]
                elif suite == "ruler":
                    item["prompt"] = _text(row["input"]) + row.get("answer_prefix", "")
                else:
                    starter = row.get("starter_code", "")
                    instruction = ("Complete the following starter code:\n" + starter if starter
                                   else "Read standard input and write to standard output.")
                    item["prompt"] = (_text(row["question_content"]) + "\nReturn only a Python 3 "
                                      "solution. " + instruction)
            except (TypeError, ValueError, KeyError) as exc:
                raise ValueError(f"Invalid {suite} row {number}") from exc
            yield item


def _items(suite):
    if suite == "polyglot":
        yield from _polyglot()
    elif suite in ("humanevalplus", "mbppplus"):
        for line in gzip.decompress(public_code._archive(CACHE, suite)).splitlines():
            row = json.loads(line)
            yield dict(id=row["task_id"], prompt=public_code._PREFIX + row["prompt"])
    elif suite == "gsm8k":
        for index, row in enumerate(public_tasks._rows(CACHE, "test.jsonl")):
            target = row["answer"].split("#### ")[1].replace(",", "")
            yield dict(id=str(index), target=target, prompt=row["question"] +
                       "\nEnd with a final line in the form #### <integer>.")
    elif suite == "ifeval":
        for row in public_tasks._rows(CACHE, "input_data.jsonl"):
            yield dict(id=str(row["key"]), prompt=row["prompt"])
    elif suite == "bfcl":
        for row in public_tasks._rows(CACHE, public_tasks._FILE):
            specs = json.dumps(row["function"], ensure_ascii=False, sort_keys=True)
            yield dict(id=row["id"], prompt=f"Available functions: {specs}\n" +
                       row["question"][0][0]["content"] +
                       "\nReply only with one Python call using keyword arguments.")
    elif suite in ("livecodebench", "ruler", "mmlu_pro"):
        yield from _export(suite)
    else:
        raise ValueError(f"Unknown benchmark suite: {suite}")


def cases(suite):
    rows = list(_items(suite))
    if not rows or len({_text(row["id"]) for row in rows}) != len(rows):
        raise ValueError(f"Empty or duplicate {suite} cases")
    for row in rows:
        _text(row["prompt"])
    return rows
