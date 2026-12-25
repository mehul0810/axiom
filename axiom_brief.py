"""Run local AI on Apple Silicon, manage models and work with project files."""

import argparse
from collections import Counter, OrderedDict
from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
from urllib.parse import quote

MAX_FILES = 200
MAX_FILE_BYTES = 128 * 1024
MAX_REQUIREMENT = 500
MAX_TOPICS = 8
STOP_WORDS = set(
    "a about actually also an and are as at be brief by can change could for from "
    "give has have i in include instead is it its make me my notes of on only or "
    "our please project rather should show summarize than that the their this to "
    "use using was we what when which will with would you your focus".split()
)
WORD = re.compile(r"[^\W_]+", re.UNICODE)
HEADING = re.compile(r"^ {0,3}#{1,6}\s+(.+)$")
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
TOPIC_PREFIX = re.compile(
    r"^(?:actually[, ]+)?(?:please\s+)?(?:focus\s+on\s+|cover\s+)", re.I
)
# Remove terminal control characters while preserving tabs and line boundaries.
CONTROLS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


@dataclass(frozen=True)
class Passage:
    path: Path
    first: int
    last: int
    body: str
    terms: frozenset[str]


def keyword(word):
    if word in STOP_WORDS:
        return None
    return word[:-1] if len(word) > 4 and word.endswith("s") and not word.endswith("ss") else word


def terms(value):
    return frozenset(term for word in WORD.findall(value.casefold()) if (term := keyword(word)))


def whole_words(words):
    # Pad both ends so a phrase cannot match inside a longer word.
    return " " + " ".join(words) + " "


def body_rank(body, phrase, keywords):
    words = WORD.findall(body.casefold())
    if phrase in whole_words(words):
        return (0, 0, 0)

    # The oldest last occurrence starts the shortest window ending here.
    latest = OrderedDict()
    span = math.inf
    for index, word in enumerate(words):
        term = keyword(word)
        if term not in keywords:
            continue
        latest[term] = index
        latest.move_to_end(term)
        if len(latest) == len(keywords):
            span = min(span, index - next(iter(latest.values())))
    return (1, -len(latest), span)


def passages(path, source):
    start = 0
    lines = []
    heading = ""
    fence = None

    def current():
        body = "\n".join(lines)
        return Passage(path, start, start + len(lines) - 1, body, terms(heading + " " + body))

    for number, line in enumerate(CONTROLS.sub("", source).splitlines(), 1):
        marker = FENCE.match(line)
        title = HEADING.match(line) if fence is None else None
        if marker or title or not line.strip() or fence is not None:
            if lines:
                yield current()
                lines = []
            if fence is not None:
                if marker and marker[1][0] == fence[0] and len(marker[1]) >= len(fence) and not marker[2].strip():
                    fence = None
            elif marker:
                fence = marker[1]
            elif title:
                heading = title[1]
            continue
        if len(lines) == 3:
            yield current()
            lines = []
        if not lines:
            start = number
        lines.append(line.strip())
    if lines:
        yield current()


def load_notes(root, output):
    corpus = []
    count = 0

    def raise_scan_error(error):
        raise error

    for directory, dirs, filenames in os.walk(root, onerror=raise_scan_error):
        dirs[:] = sorted(name for name in dirs if not name.startswith("."))
        for name in sorted(filenames):
            path = Path(directory) / name
            if name.startswith(".") or path.suffix.lower() not in {".md", ".txt"}:
                continue
            if path == output or path.is_symlink() or not path.is_file():
                continue
            count += 1
            if count > MAX_FILES:
                raise ValueError(f"Choose a folder with at most {MAX_FILES} notes.")
            with path.open("rb") as stream:
                data = stream.read(MAX_FILE_BYTES + 1)
            if len(data) > MAX_FILE_BYTES:
                raise ValueError(f"Note exceeds {MAX_FILE_BYTES} bytes: {path.relative_to(root)}")
            try:
                source = data.decode("utf-8-sig")
            except UnicodeDecodeError as error:
                raise ValueError(f"Convert this note to UTF-8: {path.relative_to(root)}") from error
            corpus.extend(passages(path, source))
    if not corpus:
        raise ValueError("No usable text found in the notes folder.")
    return corpus


def topics(requirement):
    if not requirement or len(requirement) > MAX_REQUIREMENT:
        raise ValueError(f"Enter a requirement between 1 and {MAX_REQUIREMENT} characters.")
    focus = TOPIC_PREFIX.sub("", requirement)
    focus = re.sub(r"\s+instead[.!]?$", "", focus, flags=re.I)
    result = [part.strip(" .") for part in re.split(r",|\s+and\s+", focus, flags=re.I)]
    result = list(dict.fromkeys(part for part in result if terms(part)))
    if not result or len(result) > MAX_TOPICS:
        raise ValueError(f"Enter between 1 and {MAX_TOPICS} topics, separated by commas.")
    return result


def render(root, output, requirement):
    corpus = load_notes(root, output)
    note_terms = {}
    for passage in corpus:
        note_terms.setdefault(passage.path, set()).update(passage.terms)
    frequency = Counter(word for words in note_terms.values() for word in words)
    lines = ["# Project brief", "", "**Current requirement**", "", f"> {requirement}", ""]

    for topic in topics(requirement):
        keywords = terms(topic)
        phrase = whole_words(WORD.findall(topic.casefold()))
        # Downweight words that occur in many notes. Require evidence for most
        # of a multiword topic so a shared generic word cannot carry a result.
        weights = {
            word: 1 + math.log((len(note_terms) + 1) / (frequency[word] + 1))
            for word in keywords
        }
        ranked = []
        for passage in corpus:
            matched = keywords & passage.terms
            if len(matched) >= max(1, math.ceil(len(keywords) * 0.6)):
                score = math.fsum(weights[word] for word in matched)
                ranked.append((score, passage))
        # Break ties without changing which competing evidence clears the cutoff.
        ranked.sort(key=lambda item: (
            -item[0], body_rank(item[1].body, phrase, keywords), item[1].path, item[1].first,
        ))

        lines.extend([f"## {topic}", ""])
        if not ranked:
            lines.extend(["No matching evidence in the indexed notes.", ""])
            continue
        seen = set()
        for score, passage in ranked:
            if score < ranked[0][0] * 0.75:
                break
            if passage.body in seen:
                continue
            seen.add(passage.body)
            relative = passage.path.relative_to(root).as_posix()
            anchor = f"L{passage.first}" if passage.first == passage.last else f"L{passage.first}-L{passage.last}"
            target = Path(os.path.relpath(passage.path, output.parent)).as_posix()
            label = relative.replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")
            excerpt = ["> " + re.sub(r"([\\\x60*_{}\[\]<>#|!~])", r"\\\1", line)
                       for line in passage.body.splitlines()]
            lines.extend([*excerpt, "", f"Source: [{label}#{anchor}]({quote(target)}#{anchor})", ""])
            if len(seen) == 2:
                break
    return "\n".join(lines)


def save_new(output, content):
    # The exclusive link publishes the fully written file in one operation
    # and prevents two sessions from overwriting each other's brief.
    with tempfile.NamedTemporaryFile(dir=output.parent, mode="w", encoding="utf-8") as draft:
        draft.write(content)
        draft.flush()
        os.fsync(draft.fileno())
        os.link(draft.name, output)


def run_brief(root, output):
    notes = root.resolve(strict=True)
    output = output.parent.resolve(strict=True) / output.name
    if not notes.is_dir():
        raise ValueError("Provide a folder of Markdown or text notes.")
    if output.suffix.lower() != ".md":
        raise ValueError("Use a .md output filename.")
    if os.path.lexists(output):
        raise ValueError(f"Output already exists: {output}")

    print("Enter the brief's focus as a list of topics. Enter a new focus to replace it.")
    print("Commands: /preview, /save, /quit")
    requirement = ""
    draft = None
    while True:
        try:
            line = CONTROLS.sub("", input("brief> ")).strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExited without saving.")
            return 1
        if line == "/quit":
            return 0
        if not line:
            continue

        try:
            if line == "/save":
                if draft is None:
                    print("Set a focus and preview the brief before saving.")
                    continue
                updated = render(notes, output, requirement)
                if updated != draft:
                    draft = updated
                    print("The evidence changed. Review the updated draft before saving.\n")
                    print(draft)
                    continue
                save_new(output, draft)
                print(f"Saved {output}")
                return 0
            if line == "/preview":
                draft = render(notes, output, requirement)
                print(draft)
                continue
            if line.startswith("/"):
                print("Unknown command. Use /preview, /save, or /quit.")
                continue
            updated = render(notes, output, line)
            requirement, draft = line, updated
            print(draft)
        except (OSError, ValueError) as error:
            print(f"Brief error: {error}")


def check_python(path):
    # Nonblocking open keeps a named pipe from waiting for a writer.
    with open(path, "rb", opener=lambda name, flags: os.open(name, flags | os.O_NONBLOCK)) as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError(f"{path}: provide a regular Python source file.")
        source = stream.read(1024 * 1024 + 1)
    if len(source) > 1024 * 1024:
        raise ValueError(f"{path}: choose a Python source file of at most 1 MiB.")
    # Different Python versions raise ValueError or SyntaxError for NUL.
    null = source.find(b"\0")
    if null >= 0:
        line = 1 + source.count(b"\n", 0, null)
        print(f"{path}:{line}: SyntaxError: remove the null byte from the source.", file=sys.stderr)
        return 1
    try:
        # Bytes preserve Python's encoding declaration and BOM handling.
        # Discard the code object without evaluating it or writing a .pyc.
        compile(source, str(path), "exec", dont_inherit=True)
    except SyntaxError as error:
        line = error.lineno or 1
        column = f":{error.offset}" if error.offset and error.offset > 0 else ""
        print(f"{path}:{line}{column}: {type(error).__name__}: {error.msg}", file=sys.stderr)
        return 1
    except RecursionError:
        raise ValueError(f"{path}: simplify deeply nested expressions and retry.") from None
    print(f"{path}: syntax OK")
    return 0


def main():
    parser = argparse.ArgumentParser(prog="axiom", description=__doc__)
    version = Path(__file__).with_name("VERSION").read_text(encoding="utf-8").strip()
    parser.add_argument("--version", action="version", version=f"Axiom {version}")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("models", help="discover, download, import and manage local models")
    commands.add_parser("chat", help="chat with a local model")
    commands.add_parser("code", help="propose a single-file edit")
    commands.add_parser("agent", help="work on a coding task in a project")
    commands.add_parser("patch", help="show, apply, undo or reconcile a saved proposal without inference")
    commands.add_parser("nano", help="run the standalone Axiom Nano research checkpoint")
    commands.add_parser("bench", help="run the offline model benchmarks")
    commands.add_parser("train", help="manage local Axiom Reason datasets, runs and comparisons")
    commands.add_parser("tune", help="train a local experimental LoRA adapter")
    commands.add_parser("image", help="generate, edit or upscale images offline")
    commands.add_parser("vision", help="ask a question about a local image")
    commands.add_parser("daemon", help="serve a shared local chat model")
    commands.add_parser("doctor", help="check hardware and memory")
    brief = commands.add_parser("brief", help="draft a cited project brief from local notes")
    brief.add_argument("notes", type=Path)
    brief.add_argument("--output", "-o", type=Path, required=True, help="new Markdown file")
    check = commands.add_parser("check-python", help="check Python syntax without running the file")
    check.add_argument("source", type=Path, help="Python source file (up to 1 MiB)")
    args = parser.parse_args()
    try:
        if args.command not in ("brief", "check-python"):
            parser.exit(2, f"Use ./axiom {args.command} for this command.\n")
        if args.command == "check-python":
            return check_python(args.source)
        return run_brief(args.notes, args.output)
    except (OSError, ValueError) as error:
        parser.exit(2, f"axiom: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
