"""Structured JSON tool calling with schema validation and permission gates."""

import json
import os
from pathlib import Path
import re
import stat
import sys
import tempfile

_SRC = str(Path(__file__).resolve().parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from axiom.tools.checks import check_python_file as _shared_check_python, run_blender_script as _shared_run_blender
from axiom.tools.safety import SKIP_DIRS, SKIP_NAMES, safe_target as _safe_target

MAX_TOOL_STEPS = 4
MAX_READ_BYTES = 16384
MAX_SEARCH_HITS = 16
TOOL_FENCE = re.compile(r"```(?:json)?\s*\n(\{.*?\})\s*\n```", re.DOTALL | re.IGNORECASE)

TOOL_SPEC_TEXT = (
    "When a task requires reading, saving, checking, or running code, emit ONLY one JSON object "
    "with a \"tool\" key and wait for the tool result:\n"
    '- {"tool":"search_files","query":"text"}\n'
    '- {"tool":"read_file","path":"relative/path.py","start_line":1,"end_line":120}\n'
    '- {"tool":"save_script","path":"local/script.py","content":"python code"}\n'
    '- {"tool":"check_python","path":"local/script.py"}\n'
    '- {"tool":"run_blender","path":"local/script.py"}\n'
    '- {"tool":"inspect_image","path":"relative/image.png","prompt":"what looks wrong?"}\n'
    "For a new Blender render, inspect only the Preview path reported by run_blender. "
    "If no preview was produced, report that instead.\n"
    '- {"tool":"ask_user","question":"short clarifying question"}\n'
    "Otherwise reply normally with concise text."
)

ALLOWED_TOOLS = {
    "search_files",
    "read_file",
    "save_script",
    "check_python",
    "run_blender",
    "inspect_image",
    "ask_user",
}

SIDE_EFFECT_TOOLS = {"save_script", "run_blender"}


def parse_tool_call(text):
    """Extract and validate a single structured JSON tool call, or return None."""
    raw = (text or "").strip()
    if not raw:
        return None
    candidate = None
    if raw.startswith("{") and raw.endswith("}"):
        candidate = raw
    else:
        match = TOOL_FENCE.fullmatch(raw)
        if match:
            candidate = match.group(1)
    if candidate is None:
        return None
    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    tool = obj.get("tool")
    if not isinstance(tool, str) or tool not in ALLOWED_TOOLS:
        return None
    if tool == "search_files":
        if not isinstance(obj.get("query"), str) or not obj["query"].strip():
            raise ValueError("search_files requires non-empty string 'query'.")
    elif tool == "read_file":
        if not isinstance(obj.get("path"), str) or not obj["path"].strip():
            raise ValueError("read_file requires non-empty string 'path'.")
    elif tool == "save_script":
        if not isinstance(obj.get("path"), str) or not obj["path"].strip():
            raise ValueError("save_script requires non-empty string 'path'.")
        if not isinstance(obj.get("content"), str) or not obj["content"].strip():
            raise ValueError("save_script requires non-empty string 'content'.")
    elif tool in ("check_python", "run_blender"):
        if not isinstance(obj.get("path"), str) or not obj["path"].strip():
            raise ValueError(f"{tool} requires non-empty string 'path'.")
    elif tool == "inspect_image":
        if not isinstance(obj.get("path"), str) or not isinstance(obj.get("prompt"), str):
            raise ValueError("inspect_image requires string 'path' and 'prompt'.")
    elif tool == "ask_user":
        if not isinstance(obj.get("question"), str) or not obj["question"].strip():
            raise ValueError("ask_user requires non-empty string 'question'.")
    return obj


def script_content(call):
    """Return the exact UTF-8 source used by save_script and its thread selection."""
    text = call["content"]
    return text if text.endswith("\n") else text + "\n"


def write_script(target, content):
    """Stage next to the destination so failed writes leave its previous bytes intact."""
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        previous = target.lstat()
    except FileNotFoundError:
        previous = None
    if previous and (not stat.S_ISREG(previous.st_mode) or not os.access(target, os.W_OK)):
        raise ValueError("Choose a writable regular script file.")
    staged = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".axiom-save-", delete=False) as output:
            staged = Path(output.name)
            output.write(content.encode("utf-8"))
            if previous:
                os.fchmod(output.fileno(), previous.st_mode & 0o777)
        if previous is None:
            os.link(staged, target)
        else:
            current = target.lstat()
            if not os.path.samestat(current, previous) or current.st_ctime_ns != previous.st_ctime_ns:
                raise ValueError("Script changed during save. Review it and retry.")
            os.replace(staged, target)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def execute_tool(call, root, permission_mode="ask", confirm=None, vision_fn=None, save_fn=write_script):
    """Validate permission and execute one structured tool call."""
    tool = call["tool"]
    if tool == "ask_user":
        return {"ok": True, "ask_user": call["question"]}

    if tool in SIDE_EFFECT_TOOLS and permission_mode != "auto":
        if confirm is None:
            return {"ok": False, "error": f"Permission required to run {tool}."}
        if not confirm(call):
            return {"ok": False, "error": f"User declined {tool}."}

    if tool == "search_files":
        needle = call["query"].casefold()
        root_path = Path(root).resolve()
        hits = []
        for dirpath, dirnames, filenames in os.walk(root_path):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
            for fname in sorted(filenames):
                if fname.lower() in SKIP_NAMES:
                    continue
                fpath = Path(dirpath) / fname
                if fpath.is_symlink() or fpath.suffix.lower() not in {".py", ".php", ".md", ".js", ".ts", ".tsx", ".jsx", ".swift", ".json", ".sh", ".txt"}:
                    continue
                try:
                    if fpath.stat().st_size > 128 * 1024:
                        continue
                    lines = fpath.read_text(encoding="utf-8", errors="ignore").splitlines()
                except OSError:
                    continue
                for idx, line in enumerate(lines, 1):
                    if needle in line.casefold():
                        rel = fpath.relative_to(root_path).as_posix()
                        hits.append(f"{rel}:{idx}: {line.strip()[:120]}")
                        if len(hits) >= MAX_SEARCH_HITS:
                            return {"ok": True, "output": "\n".join(hits)}
        return {"ok": True, "output": "\n".join(hits) if hits else "No matches found."}

    if tool == "read_file":
        target = _safe_target(root, call["path"], allow_local=True)
        if not target.is_file():
            return {"ok": False, "error": f"File not found: {call['path']}"}
        start = max(1, int(call.get("start_line") or 1))
        end = max(start, int(call.get("end_line") or (start + 120)))
        text = target.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()[start - 1 : end]
        numbered = "\n".join(f"{start + i}: {line}" for i, line in enumerate(lines))
        return {"ok": True, "output": numbered[:MAX_READ_BYTES]}

    if tool == "save_script":
        target = _safe_target(root, call["path"], allow_local=True)
        content = script_content(call)
        save_fn(target, content)
        return {"ok": True, "output": f"Saved {len(content.splitlines())} lines to {call['path']}"}

    if tool == "check_python":
        target = _safe_target(root, call["path"], allow_local=True)
        if not target.is_file():
            return {"ok": False, "error": f"Script not found: {call['path']}"}
        ok, msg = _shared_check_python(target)
        return {"ok": ok, "output" if ok else "error": msg}

    if tool == "run_blender":
        target = _safe_target(root, call["path"], allow_local=True)
        if not target.is_file():
            return {"ok": False, "error": f"Script not found: {call['path']}"}
        ok, msg = _shared_run_blender(target, project_root=root)
        return {"ok": ok, "output" if ok else "error": msg}

    if tool == "inspect_image":
        target = _safe_target(root, call["path"], allow_local=True)
        if vision_fn is None:
            from axiom_vision import inspect_image
            vision_fn = inspect_image
        ok, msg = vision_fn(target, call["prompt"])
        return {"ok": ok, "output" if ok else "error": msg}

    return {"ok": False, "error": f"Unsupported tool: {tool}"}
