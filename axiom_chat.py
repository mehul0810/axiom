"""Local interactive chat with Axiom's Qwen3.5 4B backend."""

import argparse
import gc
import os
import select
from pathlib import Path
import re
import shutil
import json
import subprocess
import sys

_SRC = str(Path(__file__).resolve().parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from axiom.runtime.backend import configure_offline_env, make_mlx_backend, make_repetition_processors
from axiom.tools.checks import check_python_file, find_blender, run_blender_script
from axiom_models import list_models, resolve_model_path
from axiom_profiles import select_context_profile
from axiom_reasoning import choose_thinking
from axiom_tools import MAX_TOOL_STEPS, TOOL_SPEC_TEXT, execute_tool, parse_tool_call

ROOT = Path(__file__).resolve().parent
SKILLS_DIR = ROOT / "skills"
THREADS_DB = ROOT / "local" / "threads.db"
CONTEXT = 8192
DEFAULT_MAX_TOKENS = 1024
MAX_OUTPUT_TOKENS = 4096
MAX_AGENTS_CHARS = 2000
MAX_SUMMARY_CHARS = 900
MAX_REPAIRS = 2
CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
ROLE_MARKERS = ("<|im_start|>", "<|im_end|>")
MAX_MESSAGE_CHARS = 65536
CONTINUE_PROMPT = "Continue exactly where you stopped without repeating previous text."
PYTHON_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

BASE_SYSTEM_PROMPT = (
    "You are Axiom, a local offline text assistant running Qwen3.5 4B on Apple Silicon. "
    "In chat mode you have NO sandbox, NO automatic code execution, NO web search, and NO automatic file access. "
    "Never claim to run code, search a knowledge base, or modify files automatically. "
    "Users can manually run /save, /check, /blender, and /threads here, or use "
    "./axiom agent, ./axiom code, ./axiom brief, and ./axiom check-python in the terminal. "
    "Be concise and direct. Skip filler preambles; put working code or answers first. "
    "Keep code comments minimal and one-line. Do not invent CLI flags, APIs, or keyboard shortcuts. "
    "Ask one brief clarifying question if a request is ambiguous or destructive. "
    "If you are unsure of an API or shortcut, say so instead of guessing."
)

SKILL_TRIGGERS = {
    "blender-bpy.md": ("blender", "bpy", "3d", "mesh", "shader", "cycles", "eevee", "principled bsdf"),
    "wordpress.md": ("wordpress", "wp_", "wpdb", "gutenberg", "woocommerce", "php"),
    "swiftui.md": ("swift", "swiftui", "appkit", "uikit", "xcode", "macos", "ios"),
    "react-ts.md": ("react", "typescript", "tsx", "jsx", "useeffect", "usestate", "javascript"),
}


def _read_bounded_file(path, limit=MAX_AGENTS_CHARS):
    if not path.is_file() or path.is_symlink():
        return ""
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""
    if not text:
        return ""
    return text[:limit]


def load_agents_instructions(cwd=None):
    """Load universal AGENTS.md (fallback CLAUDE.md) and ~/.axiom/AGENTS.md."""
    base = Path(cwd) if cwd is not None else ROOT
    sections = []
    global_path = Path.home() / ".axiom" / "AGENTS.md"
    global_text = _read_bounded_file(global_path)
    if global_text:
        sections.append(f"Global instructions ({global_path.name}):\n{global_text}")
    for candidate in (base / "AGENTS.md", base / "CLAUDE.md"):
        local_text = _read_bounded_file(candidate)
        if local_text:
            sections.append(f"Project instructions ({candidate.name}):\n{local_text}")
            break
    return sections


def select_skills(text, history=()):
    """Load only compact Markdown skill sheets relevant to the current thread."""
    parts = [text]
    for msg in history[-4:]:
        if msg.get("role") == "user":
            parts.append(msg.get("content", ""))
    haystack = " ".join(parts).casefold()
    loaded = []
    for filename, keywords in SKILL_TRIGGERS.items():
        if any(word in haystack for word in keywords):
            path = SKILLS_DIR / filename
            if path.is_file():
                loaded.append(path.read_text(encoding="utf-8").strip())
    return loaded


def build_system_prompt(text, history=(), summary="", cwd=None, tools_enabled=False):
    sections = [BASE_SYSTEM_PROMPT]
    if tools_enabled:
        sections.append(TOOL_SPEC_TEXT)
    sections.extend(load_agents_instructions(cwd))
    sections.extend(select_skills(text, history))
    if summary.strip():
        sections.append(f"Earlier thread summary:\n{summary.strip()[:MAX_SUMMARY_CHARS]}")
    return "\n\n".join(sections)


def compact_dropped_turns(existing_summary, dropped_messages):
    """Compress dropped turns into structured Goal / Decisions / Constraints / Artifacts."""
    buckets = {"Goal": [], "Decisions": [], "Constraints": [], "Artifacts": []}
    for line in (existing_summary or "").splitlines():
        for key in buckets:
            prefix = f"{key}: "
            if line.startswith(prefix):
                val = line[len(prefix):].strip()
                if val and val not in buckets[key]:
                    buckets[key].append(val)
    for msg in dropped_messages:
        role = msg.get("role", "")
        text = " ".join(str(msg.get("content", "")).split())
        if not text:
            continue
        lower = text.casefold()
        snippet = text[:120]
        if role == "user":
            if not buckets["Goal"]:
                buckets["Goal"].append(snippet)
            if any(w in lower for w in ("must", "never", "only", "do not", "don't", "without", "keep")):
                if snippet not in buckets["Constraints"]:
                    buckets["Constraints"].append(snippet)
        elif role == "assistant":
            if any(w in lower for w in ("prefer", "use ", "switched", "chose", "decided", "fixed")):
                if snippet not in buckets["Decisions"]:
                    buckets["Decisions"].append(snippet)
        for token in text.split():
            cleaned = token.strip("`',.;:()\"")
            if "/" in cleaned or cleaned.endswith((".py", ".php", ".js", ".ts", ".swift", ".md", ".png")):
                if len(cleaned) <= 80 and cleaned not in buckets["Artifacts"]:
                    buckets["Artifacts"].append(cleaned)
    lines = []
    for key in ("Goal", "Decisions", "Constraints", "Artifacts"):
        if buckets[key]:
            lines.append(f"{key}: " + "; ".join(buckets[key][-3:]))
    return "\n".join(lines)[:MAX_SUMMARY_CHARS]


def is_repetitive(text, min_repeats=4):
    """Return True if a reply ends in a degenerate line-repetition loop."""
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    if len(lines) < min_repeats:
        return False
    tail = lines[-20:]
    counts = {}
    for line in tail:
        if len(line) >= 12:
            counts[line] = counts.get(line, 0) + 1
            if counts[line] >= min_repeats:
                return True
    return False


def has_unclosed_fence(text):
    """Return True if a reply ends inside an unclosed triple-backtick code block."""
    return (text or "").count("```") % 2 == 1


def extract_python_block(answer):
    """Return the last fenced code block from an assistant reply, if any."""
    matches = PYTHON_BLOCK.findall(answer or "")
    for block in reversed(matches):
        code = block.strip()
        if code:
            return code + "\n"
    return None


def resolve_local_script(raw_path, default_name="last_script.py"):
    """Resolve a safe script path inside the repository directory."""
    if not raw_path:
        target = ROOT / "local" / default_name
    else:
        candidate = Path(raw_path).expanduser()
        target = candidate if candidate.is_absolute() else (Path.cwd() / candidate)
    resolved_root = ROOT.resolve()
    resolved_parent = target.parent.resolve()
    if resolved_parent != resolved_root and resolved_root not in resolved_parent.parents:
        raise ValueError(f"Script path must stay inside {resolved_root}.")
    if target.is_symlink():
        raise ValueError("Refusing to use a symlinked script path.")
    return target


def prepare_prompt(tokenizer, history, text, max_tokens, system_prompt=None, context_limit=None, enable_thinking=False):
    """Retain complete recent turns while reserving space for the reply."""
    if not text.strip():
        raise ValueError("Enter a message.")
    if len(text) > MAX_MESSAGE_CHARS:
        raise ValueError(f"Message exceeds {MAX_MESSAGE_CHARS} characters.")
    if any(marker in text for marker in ROLE_MARKERS):
        raise ValueError("Message contains a reserved chat role marker. Remove it and retry.")
    if text.strip().startswith("<tool_response>") and text.strip().endswith("</tool_response>"):
        raise ValueError("Add a question around the tool response text and retry.")
    sys_msg = {"role": "system", "content": system_prompt} if system_prompt else None
    current = {"role": "user", "content": text}
    kept = list(history)
    removed = 0
    while True:
        convo = ([sys_msg] if sys_msg else []) + [*kept, current]
        try:
            ids = tokenizer.apply_chat_template(
                convo,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except Exception as error:
            raise ValueError(f"Could not format the conversation: {error}") from error
        limit = CONTEXT if context_limit is None else int(context_limit)
        if len(ids) + max_tokens <= limit:
            return ids, kept, removed
        if not kept:
            raise ValueError(
                f"Message is too long for the {limit}-token context with "
                f"{max_tokens} tokens reserved for the response."
            )
        del kept[:2]
        removed += 1


def print_help():
    print(
        "Commands:\n"
        "  /continue         Continue the previous response if it hit the token limit\n"
        "  /save [path]      Save the last fenced Python block (default: local/last_script.py)\n"
        "  /check [path]     Syntax-check the last saved script without running it\n"
        "  /blender [path]   Run the last saved script in headless Blender (offers auto-repair on error)\n"
        "  /threads          List saved SQLite task threads\n"
        "  /thread <id>      Switch to a saved thread (or '/thread new')\n"
        "  /status           Show resource readings\n"
        "  /models           List models from models.json registry\n"
        "  /mode ask|auto    Set tool permission mode for this thread\n"
        "  /unload           Unload the model now to free memory (reloads on next message)\n"
        "  /clear            Clear this thread and prompt cache\n"
        "  /help             Show this help\n"
        "  /quit             Exit"
    )


def _stream_reply(
    model, tokenizer, generate, history, text, max_tokens, summary, cache, planner,
    profile_mode="auto", model_max_context=CONTEXT, thinking_mode="off",
    tools_enabled=False, cwd=None,
):
    plan = planner(max_tokens) if planner is not None else None
    chosen = select_context_profile(profile_mode, resource_plan=plan, model_max_context=model_max_context)
    if plan is not None and plan.reason:
        print(f"Resource-aware prompt processing: {plan.reason} (profile={chosen['profile']}, {chosen['context']} tokens).")
    enable_thinking = choose_thinking(text, thinking_mode)
    system_prompt = build_system_prompt(text, history, summary=summary, cwd=cwd, tools_enabled=tools_enabled)
    clean_history = [{"role": m["role"], "content": m["content"]} for m in history]
    ids, retained, removed = prepare_prompt(
        tokenizer, clean_history, text, max_tokens,
        system_prompt=system_prompt,
        context_limit=chosen["context"],
        enable_thinking=enable_thinking,
    )
    compacted_upto = None
    if removed:
        dropped = history[: removed * 2]
        summary = compact_dropped_turns(summary, dropped)
        last_dropped_id = dropped[-1].get("id")
        if last_dropped_id:
            compacted_upto = last_dropped_id
        print(f"Context limit: compacted {removed} older conversation turn(s) into thread summary.")
    print("axiom > ", end="", flush=True)
    pieces = []
    finish = None
    logits_processors = None
    if not getattr(generate, "_axiom_daemon", False):
        try:
            logits_processors = make_repetition_processors(1.08)
        except Exception:
            logits_processors = None
    if cache is None:
        options = {"prefill_step_size": plan.prefill_step_size} if plan is not None else {}
        if logits_processors is not None and not getattr(generate, "_axiom_daemon", False):
            options["logits_processors"] = logits_processors
        if getattr(generate, "_axiom_daemon", False):
            options["messages"] = [
                {"role": "system", "content": system_prompt},
                *retained,
                {"role": "user", "content": text},
            ]
            options["enable_thinking"] = enable_thinking
        stream = generate(model, tokenizer, prompt=ids, max_tokens=max_tokens, **options)
    else:
        messages = [
            {"role": "system", "content": system_prompt},
            *retained,
            {"role": "user", "content": text},
        ]
        stream = cache.stream(
            model, tokenizer, generate, ids, max_tokens, messages,
            trimmed=bool(removed),
            prefill_step_size=plan.prefill_step_size if plan is not None else 2048,
        )
    try:
        for response in stream:
            piece = CONTROL.sub("", response.text)
            pieces.append(piece)
            print(piece, end="", flush=True)
            finish = response.finish_reason
    finally:
        stream.close()
    print()
    answer = "".join(pieces).strip()
    return answer, finish, retained, summary, compacted_upto


def _read_input(prompt, timeout=0):
    """Read a line from stdin, returning None if idle timeout expires on a TTY."""
    if timeout and timeout > 0 and sys.stdin.isatty():
        sys.stdout.write(prompt)
        sys.stdout.flush()
        ready, _, _ = select.select([sys.stdin], [], [], timeout)
        if not ready:
            return None
        line = sys.stdin.readline()
        if line == "":
            raise EOFError
        return line.rstrip("\r\n")
    return input(prompt)


def chat(
    model,
    tokenizer,
    generate,
    max_tokens,
    cache=None,
    planner=None,
    store=None,
    thread_id=None,
    auto_continue=True,
    loader=None,
    unloader=None,
    idle_timeout=0,
    profile_mode="auto",
    model_max_context=CONTEXT,
    thinking_mode="off",
    tools_enabled=False,
    permission_mode="ask",
    model_key="qwen35-4b",
):
    history = []
    summary = ""
    if store is not None:
        if thread_id is None:
            thread_id = store.create("New task", cwd=str(Path.cwd()))
        elif not store.exists(thread_id):
            raise ValueError(f"Thread not found: {thread_id}")
        loaded = store.load(thread_id)
        history = loaded["messages"]
        summary = loaded["summary"]
        permission_mode = loaded.get("permission_mode") or permission_mode
        thread_cwd = Path(loaded["cwd"]) if loaded.get("cwd") else Path.cwd()
    else:
        thread_cwd = Path.cwd()

    last_answer = history[-1]["content"] if history and history[-1]["role"] == "assistant" else ""
    last_truncated = False
    last_script = None
    thread_label = f" · thread {thread_id}" if thread_id else ""
    mem_label = "Persistent SQLite threads" if store is not None else "Session memory only"
    print(f"Axiom chat · {model_key} · profile={profile_mode} · thinking={thinking_mode} · tools={'on' if tools_enabled else 'off'} · {max_tokens}-token cap{thread_label}")
    print(f"{mem_label}. Commands: /continue, /save, /check, /blender, /threads, /status, /unload, /clear, /help, /quit")

    def unload_model(reason="Idle timeout"):
        nonlocal model, tokenizer
        if model is None and tokenizer is None:
            return
        if cache is not None:
            cache.clear()
        model = None
        tokenizer = None
        if unloader is not None:
            unloader()
        print(f"\n[{reason}: model unloaded to free memory. Send a message to reload.]")

    def ensure_model():
        nonlocal model, tokenizer
        if loader is None or (model is not None and tokenizer is not None):
            return True
        print("[Reloading model...]", flush=True)
        model, tokenizer = loader()
        return True

    def _confirm_tool(call):
        try:
            ans = input(f"Allow tool '{call['tool']}' on {call.get('path', '')}? [y/N] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return False
        return ans in ("y", "yes")

    def run_turn(prompt_text, is_continue=False, allow_auto_continue=False, _tool_step=0):
        nonlocal history, summary, last_answer, last_truncated
        if not ensure_model():
            return False
        answer, finish, retained, new_summary, compacted_upto = _stream_reply(
            model, tokenizer, generate, history, prompt_text, max_tokens, summary, cache, planner,
            profile_mode=profile_mode, model_max_context=model_max_context,
            thinking_mode=thinking_mode, tools_enabled=tools_enabled, cwd=thread_cwd,
        )
        if finish not in ("stop", "length"):
            print("Generation stopped unexpectedly. The turn was not saved.")
            return False
        if not answer:
            print("No response was generated. The turn was not saved.")
            return False
        if any(marker in answer for marker in ROLE_MARKERS):
            print("The response contained a reserved chat marker. The turn was not saved.")
            return False
        combined = (last_answer + "\n" + answer) if is_continue else answer
        last_answer = combined
        last_truncated = finish == "length"
        if cache is not None:
            cache.commit()
        summary = new_summary
        history = [
            *retained,
            {"role": "user", "content": prompt_text},
            {"role": "assistant", "content": answer},
        ]
        if store is not None and thread_id is not None:
            store.append_turn(thread_id, prompt_text, answer, summary=summary, compacted_upto_id=compacted_upto)
        if is_repetitive(combined):
            print("[Stopped: detected repetitive generation loop. Try rephrasing or switching models with /models.]")
            last_truncated = False
            return True
        if last_truncated and allow_auto_continue and auto_continue and has_unclosed_fence(combined):
            print("[Auto-continuing unclosed code block...]")
            return run_turn(CONTINUE_PROMPT, is_continue=True, allow_auto_continue=False)
        if tools_enabled and _tool_step < MAX_TOOL_STEPS:
            try:
                call = parse_tool_call(answer)
            except ValueError as err:
                print(f"[Invalid tool call: {err}]")
                call = None
            if call is not None:
                if call["tool"] == "ask_user":
                    print(f"Axiom asks: {call['question']}")
                    return True
                print(f"[Tool: {call['tool']} {call.get('path', call.get('query', ''))}]")
                outcome = execute_tool(call, thread_cwd, permission_mode=permission_mode, confirm=_confirm_tool)
                print(outcome.get("output") or outcome.get("error") or "")
                tool_feedback = f"Tool result ({call['tool']}): {json.dumps(outcome, ensure_ascii=True)[:2000]}"
                return run_turn(tool_feedback, is_continue=False, allow_auto_continue=False, _tool_step=_tool_step + 1)
        if last_truncated:
            print("[Response reached the token limit. Type /continue to keep generating.]")
        return True

    def repair_loop(target, runner, label):
        nonlocal last_script
        for attempt in range(MAX_REPAIRS):
            ok, message = runner(target)
            print(message)
            if ok:
                return
            try:
                choice = input(f"Ask Axiom to fix this {label} error (attempt {attempt + 1}/{MAX_REPAIRS})? [y/N] ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                print()
                return
            if choice not in ("y", "yes"):
                return
            repair_prompt = (
                f"The script failed {label} with this error:\n{message}\n\n"
                "Return the complete fixed Python script in one ```python``` block only."
            )
            if not run_turn(repair_prompt, is_continue=False, allow_auto_continue=True):
                return
            code = extract_python_block(last_answer)
            if not code:
                print("No fenced Python code block found in the repair reply.")
                return
            target.write_text(code, encoding="utf-8")
            last_script = target
            print(f"Updated {target} ({len(code.splitlines())} lines). Re-running {label}...")
        ok, message = runner(target)
        print(message)

    while True:
        try:
            wait = idle_timeout if (model is not None and loader is not None and idle_timeout > 0) else 0
            raw = _read_input("you > ", timeout=wait)
            if raw is None:
                unload_model("Idle timeout")
                continue
            text = raw.strip()
        except EOFError:
            print()
            return 0
        except KeyboardInterrupt:
            print("\nExited.")
            return 0

        if not text:
            continue
        if text == "/quit":
            return 0
        if text == "/clear":
            history.clear()
            summary = ""
            last_answer = ""
            last_truncated = False
            last_script = None
            if store is not None and thread_id is not None:
                store.clear_thread(thread_id)
            if cache is not None:
                cache.clear()
            print("Conversation cleared.")
            continue
        if text == "/help":
            print_help()
            continue
        if text == "/models":
            for m in list_models():
                flag = "*" if m["key"] == model_key else " "
                state = "installed" if m["installed"] else "not downloaded"
                print(f"{flag} {m['key']}  ({m['approx_gb']} GB, {m['active_params']})  [{state}]  {m['repo']}")
            continue
        if text.startswith("/mode "):
            new_mode = text[len("/mode "):].strip()
            if new_mode not in ("ask", "auto"):
                print("Usage: /mode ask|auto")
                continue
            permission_mode = new_mode
            if store is not None and thread_id is not None:
                store.set_permission_mode(thread_id, new_mode)
            print(f"Permission mode set to: {permission_mode}")
            continue
        if text == "/threads":
            if store is None:
                print("Persistent threads are not enabled in this session.")
                continue
            rows = store.list_threads()
            if not rows:
                print("No saved threads.")
            for row in rows:
                marker = "*" if row["id"] == thread_id else " "
                print(f"{marker} {row['id']}  ({row['message_count']} msgs)  {row['title']}")
            continue
        if text.startswith("/thread "):
            if store is None:
                print("Persistent threads are not enabled in this session.")
                continue
            target_id = text[len("/thread "):].strip()
            try:
                if target_id == "new":
                    thread_id = store.create("New task", cwd=str(Path.cwd()))
                else:
                    store.load(target_id)
                    thread_id = target_id
                loaded = store.load(thread_id)
                history = loaded["messages"]
                summary = loaded["summary"]
                last_answer = history[-1]["content"] if history and history[-1]["role"] == "assistant" else ""
                last_truncated = False
                last_script = None
                thread_cwd = Path(loaded["cwd"]) if loaded.get("cwd") else Path.cwd()
                if cache is not None:
                    cache.clear()
                print(f"Switched to thread {thread_id} ({len(history)} messages).")
            except ValueError as error:
                print(error)
            continue
        if text == "/status":
            try:
                state = "loaded" if model is not None else "unloaded (idle)"
                reading = planner(max_tokens).status if planner is not None else "Resource monitor unavailable."
                print(f"Model: {state} · {reading}")
            except KeyboardInterrupt:
                print("\nResource check stopped.")
            continue
        if text == "/unload":
            if loader is None:
                print("Unload requires a reloadable backend.")
                continue
            unload_model("Requested")
            continue
        if text.startswith("/save"):
            arg = text[len("/save"):].strip()
            code = extract_python_block(last_answer)
            if not code:
                print("No fenced Python code block found in the last reply.")
                continue
            try:
                target = resolve_local_script(arg, default_name=f"thread_{thread_id}_script.py" if thread_id else "last_script.py")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(code, encoding="utf-8")
                last_script = target
                print(f"Saved {len(code.splitlines())} lines to {target}")
            except (OSError, ValueError) as error:
                print(f"Save failed: {error}")
            continue
        if text.startswith("/check"):
            arg = text[len("/check"):].strip()
            try:
                target = resolve_local_script(arg, default_name=f"thread_{thread_id}_script.py" if thread_id else "last_script.py") if arg else (last_script or resolve_local_script(""))
                if not target.is_file():
                    print(f"Script not found: {target}. Use /save first.")
                    continue
                repair_loop(target, check_python_file, "syntax check")
            except ValueError as error:
                print(f"Check failed: {error}")
            continue
        if text.startswith("/blender"):
            arg = text[len("/blender"):].strip()
            try:
                target = resolve_local_script(arg, default_name=f"thread_{thread_id}_script.py" if thread_id else "last_script.py") if arg else (last_script or resolve_local_script(""))
                print(f"Running headless Blender on {target} ...")
                repair_loop(target, run_blender_script, "Blender")
            except ValueError as error:
                print(f"Blender failed: {error}")
            continue

        is_continue = text == "/continue"
        if is_continue:
            if not last_truncated:
                print("The last reply did not hit the token limit.")
                continue
            text = CONTINUE_PROMPT

        try:
            run_turn(text, is_continue=is_continue, allow_auto_continue=not is_continue)
        except KeyboardInterrupt:
            print("\nGeneration stopped. The turn was not saved.")
        except (OSError, RuntimeError, ValueError) as error:
            print(f"\nAxiom: {error}", file=sys.stderr)
        finally:
            if cache is not None:
                cache.discard()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--thread", help="Resume an existing saved thread ID")
    parser.add_argument("--project", default=None, help="Active project directory for AGENTS.md scope (default: current directory)")
    parser.add_argument("--no-auto-continue", action="store_true", help="Disable auto-continue for unclosed code fences")
    parser.add_argument("--model", default=None, help="Model key from models.json registry")
    parser.add_argument("--profile", choices=("auto", "low", "normal", "high"), default="auto", help="Context ceiling profile (4K/8K/16K)")
    parser.add_argument("--thinking", choices=("off", "on", "auto"), default="off", help="Adaptive reasoning effort toggle")
    parser.add_argument("--tools", action="store_true", help="Enable structured JSON tool calling")
    parser.add_argument("--auto", action="store_true", help="Auto-approve save_script/run_blender tool calls")
    parser.add_argument("--idle-timeout", type=int, default=120, help="Seconds idle before unloading model weights (0 disables)")
    parser.add_argument("--use-daemon", action="store_true", help="Share one model instance across sessions via axiom daemon")
    args = parser.parse_args()
    if not 1 <= args.max_tokens <= MAX_OUTPUT_TOKENS:
        parser.error(f"--max-tokens must be between 1 and {MAX_OUTPUT_TOKENS}.")

    configure_offline_env()
    sys.path.insert(0, str(ROOT / "model" / "qwen_eval"))
    try:
        from axiom_cache import PromptCache
        from axiom_resources import plan_turn
        from axiom_threads import ThreadStore

        model_key, model_path, model_spec = resolve_model_path(args.model)
        model_max_ctx = int(model_spec.get("max_context", CONTEXT))
        store = ThreadStore(THREADS_DB)
        if args.use_daemon:
            from axiom_daemon import ensure_daemon, make_daemon_generate
            from transformers import AutoTokenizer
            if not ensure_daemon(model=model_key, device=args.device, idle_timeout=max(0, args.idle_timeout)):
                parser.exit(2, "Axiom chat: could not start shared daemon.\n")
            tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True, trust_remote_code=False)
            daemon_gen = make_daemon_generate()
            daemon_gen._axiom_daemon = True
            return chat(
                None, tokenizer, daemon_gen, args.max_tokens,
                cache=None, planner=plan_turn, store=store, thread_id=args.thread,
                auto_continue=not args.no_auto_continue,
                profile_mode=args.profile, model_max_context=model_max_ctx,
                thinking_mode=args.thinking, tools_enabled=args.tools,
                permission_mode="auto" if args.auto else "ask",
                model_key=f"{model_key} (daemon)",
            )
        load_backend, release_backend, stream_generate = make_mlx_backend(model_path, device=args.device)
        return chat(
            *load_backend(),
            stream_generate,
            args.max_tokens,
            PromptCache(context=CONTEXT),
            plan_turn,
            store=store,
            thread_id=args.thread,
            auto_continue=not args.no_auto_continue,
            loader=load_backend,
            unloader=release_backend,
            idle_timeout=max(0, args.idle_timeout),
            profile_mode=args.profile,
            model_max_context=model_max_ctx,
            thinking_mode=args.thinking,
            tools_enabled=args.tools,
            permission_mode="auto" if args.auto else "ask",
            model_key=model_key,
        )
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"Axiom chat: {error}\nSee SETUP.md for local setup.\n")


if __name__ == "__main__":
    raise SystemExit(main())
