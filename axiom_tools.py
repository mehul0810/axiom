"""Structured JSON tool calling with schema validation and permission gates."""

import json
import os
from pathlib import Path
import py_compile
import re
import shutil
import subprocess

MAX_TOOL_STEPS = 4
MAX_READ_BYTES = 16384
MAX_SEARCH_HITS = 16
SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "local", "__pycache__", "dist", "build"}
SKIP_NAMES = {".env", ".env.local", "credentials.json", "secrets.json", "id_rsa", "id_ed25519"}
TOOL_FENCE = re.compile(r"```(?:json)?\s*\n(\{.*?\})\s*\n```", re.DOTALL | re.IGNORECASE)

TOOL_SPEC_TEXT = (
    "When a task requires reading, saving, checking, or running code, emit ONLY one JSON object "
    "with a \"tool\" key and wait for the tool result:\n"
    '- {"tool":"search_files","query":"text"}\n'
    '- {"tool":"read_file","path":"relative/path.py","start_line":1,"end_line":120}\n'
    '- {"tool":"save_script","path":"local/script.py","content":"python code"}\n'
    '- {"tool":"check_python","path":"local/script.py"}\n'
    '- {"tool":"run_blender","path":"local/script.py"}\n'
    '- {"tool":"inspect_image","path":"local/preview.png","prompt":"what looks wrong?"}\n'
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


def _safe_target(root, raw_path, allow_local=False):
    root = Path(root).resolve()
    rel = Path(raw_path)
    if rel.is_absolute() or any(part == ".." or part.lower() == ".git" for part in rel.parts):
        raise ValueError("Path must be relative and stay inside the workspace.")
    if rel.name.lower() in SKIP_NAMES:
        raise ValueError("Refusing to access credential file.")
    if not allow_local and any(part in SKIP_DIRS for part in rel.parts[:-1]):
        raise ValueError("Path is inside an excluded directory.")
    current = root
    for part in rel.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("Symlink paths are not allowed.")
    resolved_parent = current.parent.resolve()
    if resolved_parent != root and root not in resolved_parent.parents:
        raise ValueError("Resolved path escapes the workspace.")
    return current


def _find_blender():
    found = shutil.which("blender")
    if found:
        return found
    mac_app = Path("/Applications/Blender.app/Contents/MacOS/Blender")
    if mac_app.is_file() and os.access(mac_app, os.X_OK):
        return str(mac_app)
    return None


def execute_tool(call, root, permission_mode="ask", confirm=None, vision_fn=None):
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
        target.parent.mkdir(parents=True, exist_ok=True)
        content = call["content"] if call["content"].endswith("\n") else call["content"] + "\n"
        target.write_text(content, encoding="utf-8")
        return {"ok": True, "output": f"Saved {len(content.splitlines())} lines to {call['path']}"}

    if tool == "check_python":
        target = _safe_target(root, call["path"], allow_local=True)
        if not target.is_file():
            return {"ok": False, "error": f"Script not found: {call['path']}"}
        try:
            py_compile.compile(str(target), doraise=True)
            return {"ok": True, "output": f"Syntax OK: {call['path']}"}
        except py_compile.PyCompileError as error:
            return {"ok": False, "error": f"Syntax error: {error.msg}"}

    if tool == "run_blender":
        target = _safe_target(root, call["path"], allow_local=True)
        if not target.is_file():
            return {"ok": False, "error": f"Script not found: {call['path']}"}
        blender = _find_blender()
        if not blender:
            return {"ok": False, "error": "Blender not found on PATH or /Applications/Blender.app."}
        try:
            res = subprocess.run(
                [blender, "--background", "--python", str(target), "--python-exit-code", "1"],
                capture_output=True, text=True, timeout=60, check=False,
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": "Blender timed out after 60s."}
        tail = "\n".join(((res.stderr or "") + "\n" + (res.stdout or "")).strip().splitlines()[-25:])
        if res.returncode == 0:
            return {"ok": True, "output": f"Blender OK ({call['path']}).\n{tail}".strip()}
        return {"ok": False, "error": f"Blender failed (exit {res.returncode}).\n{tail}".strip()}

    if tool == "inspect_image":
        target = _safe_target(root, call["path"], allow_local=True)
        if vision_fn is None:
            from axiom_vision import inspect_image
            vision_fn = inspect_image
        ok, msg = vision_fn(target, call["prompt"])
        return {"ok": ok, "output" if ok else "error": msg}

    return {"ok": False, "error": f"Unsupported tool: {tool}"}
