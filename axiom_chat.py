"""Local interactive chat with Axiom's Qwen3.5 4B backend."""

import argparse
import gc
import os
import select
from pathlib import Path
import py_compile
import re
import shutil
import subprocess
import sys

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


def build_system_prompt(text, history=(), summary="", cwd=None):
    sections = [BASE_SYSTEM_PROMPT]
    sections.extend(load_agents_instructions(cwd))
    sections.extend(select_skills(text, history))
    if summary.strip():
        sections.append(f"Earlier thread summary:\n{summary.strip()[:MAX_SUMMARY_CHARS]}")
    return "\n\n".join(sections)


def compact_dropped_turns(existing_summary, dropped_messages):
    """Deterministically compress dropped turns into a compact rolling summary."""
    lines = []
    if existing_summary.strip():
        lines.extend(line for line in existing_summary.splitlines() if line.strip())
    for i in range(0, len(dropped_messages), 2):
        user_msg = dropped_messages[i].get("content", "")
        asst_msg = dropped_messages[i + 1].get("content", "") if i + 1 < len(dropped_messages) else ""
        u_short = " ".join(user_msg.split())[:100]
        a_short = " ".join(asst_msg.split())[:100]
        if u_short:
            entry = f"- Asked: {u_short}"
            if a_short:
                entry += f" -> {a_short}"
            lines.append(entry)
    compacted = "\n".join(lines)
    if len(compacted) > MAX_SUMMARY_CHARS:
        compacted = "\n".join(lines[-6:])[:MAX_SUMMARY_CHARS]
    return compacted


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


def find_blender():
    found = shutil.which("blender")
    if found:
        return found
    mac_app = Path("/Applications/Blender.app/Contents/MacOS/Blender")
    if mac_app.is_file() and os.access(mac_app, os.X_OK):
        return str(mac_app)
    return None


def check_python_file(path):
    """Compile a Python file without executing it or writing bytecode."""
    try:
        py_compile.compile(str(path), doraise=True)
        return True, f"Syntax OK: {path}"
    except py_compile.PyCompileError as error:
        return False, f"Syntax error: {error.msg}"
    except OSError as error:
        return False, f"Could not check {path}: {error}"


def run_blender_script(path, timeout=60):
    """Run a saved Python script in headless Blender with no shell."""
    blender = find_blender()
    if not blender:
        return False, "Blender was not found (checked PATH and /Applications/Blender.app)."
    if not path.is_file():
        return False, f"Script not found: {path}"
    cmd = [blender, "--background", "--python", str(path), "--python-exit-code", "1"]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, f"Blender timed out after {timeout} seconds."
    except OSError as error:
        return False, f"Could not launch Blender: {error}"
    output = (result.stderr or "") + ("\n" + result.stdout if result.stdout else "")
    tail = "\n".join(output.strip().splitlines()[-25:])
    if result.returncode == 0:
        return True, f"Blender OK ({path})." + (f"\n{tail}" if tail else "")
    return False, f"Blender failed (exit {result.returncode})." + (f"\n{tail}" if tail else "")


def prepare_prompt(tokenizer, history, text, max_tokens, system_prompt=None):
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
                enable_thinking=False,
            )
        except Exception as error:
            raise ValueError(f"Could not format the conversation: {error}") from error
        if len(ids) + max_tokens <= CONTEXT:
            return ids, kept, removed
        if not kept:
            raise ValueError(
                f"Message is too long for the {CONTEXT}-token context with "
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
        "  /unload           Unload the model now to free memory (reloads on next message)\n"
        "  /clear            Clear this thread and prompt cache\n"
        "  /help             Show this help\n"
        "  /quit             Exit"
    )


def _stream_reply(model, tokenizer, generate, history, text, max_tokens, summary, cache, planner):
    plan = planner(max_tokens) if planner is not None else None
    if plan is not None and plan.reason:
        print(f"Resource-aware prompt processing: {plan.reason}.")
    system_prompt = build_system_prompt(text, history, summary=summary)
    ids, retained, removed = prepare_prompt(
        tokenizer, history, text, max_tokens, system_prompt=system_prompt
    )
    if removed:
        dropped = history[: removed * 2]
        summary = compact_dropped_turns(summary, dropped)
        print(f"Context limit: compacted {removed} older conversation turn(s) into thread summary.")
    print("axiom > ", end="", flush=True)
    pieces = []
    finish = None
    if cache is None:
        options = {"prefill_step_size": plan.prefill_step_size} if plan is not None else {}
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
    return answer, finish, retained, summary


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
):
    history = []
    summary = ""
    if store is not None:
        if thread_id is None:
            thread_id = store.create("New task")
        elif not store.exists(thread_id):
            raise ValueError(f"Thread not found: {thread_id}")
        loaded = store.load(thread_id)
        history = loaded["messages"]
        summary = loaded["summary"]

    last_answer = history[-1]["content"] if history and history[-1]["role"] == "assistant" else ""
    last_truncated = False
    last_script = None
    thread_label = f" · thread {thread_id}" if thread_id else ""
    mem_label = "Persistent SQLite threads" if store is not None else "Session memory only"
    print(f"Axiom chat · Qwen3.5 4B · {CONTEXT}-token context · {max_tokens}-token reply cap{thread_label}")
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

    def run_turn(prompt_text, is_continue=False, allow_auto_continue=False):
        nonlocal history, summary, last_answer, last_truncated
        if not ensure_model():
            return False
        answer, finish, retained, new_summary = _stream_reply(
            model, tokenizer, generate, history, prompt_text, max_tokens, summary, cache, planner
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
            store.append_turn(thread_id, prompt_text, answer, summary=summary)
        if last_truncated and allow_auto_continue and auto_continue and has_unclosed_fence(combined):
            print("[Auto-continuing unclosed code block...]")
            return run_turn(CONTINUE_PROMPT, is_continue=True, allow_auto_continue=False)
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
                    thread_id = store.create("New task")
                else:
                    store.load(target_id)
                    thread_id = target_id
                loaded = store.load(thread_id)
                history = loaded["messages"]
                summary = loaded["summary"]
                last_answer = history[-1]["content"] if history and history[-1]["role"] == "assistant" else ""
                last_truncated = False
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
                target = resolve_local_script(arg)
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
                target = resolve_local_script(arg) if arg else (last_script or resolve_local_script(""))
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
                target = resolve_local_script(arg) if arg else (last_script or resolve_local_script(""))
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
    parser.add_argument("--no-auto-continue", action="store_true", help="Disable auto-continue for unclosed code fences")
    parser.add_argument("--idle-timeout", type=int, default=120, help="Seconds idle before unloading model weights (0 disables)")
    args = parser.parse_args()
    if not 1 <= args.max_tokens <= MAX_OUTPUT_TOKENS:
        parser.error(f"--max-tokens must be between 1 and {MAX_OUTPUT_TOKENS}.")

    # Set these before importing Hugging Face or MLX-LM.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    sys.path.insert(0, str(ROOT / "model" / "qwen_eval"))
    try:
        from speed import verify_model
        from axiom_cache import PromptCache
        from axiom_resources import plan_turn
        from axiom_threads import ThreadStore
        import mlx.core as mx

        # MLX-LM creates its generation stream when imported. Select the device
        # first so the CPU option does not silently generate on the GPU.
        mx.set_default_device(getattr(mx, args.device))
        from mlx_lm import load, stream_generate

        model_path, _ = verify_model("qwen35-4b")

        def load_backend():
            loaded_model, loaded_tokenizer = load(
                str(model_path),
                lazy=False,
                trust_remote_code=False,
                tokenizer_config={"trust_remote_code": False, "local_files_only": True},
            )
            mx.eval(loaded_model.parameters())
            return loaded_model, loaded_tokenizer

        def release_backend():
            gc.collect()
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()

        model, tokenizer = load_backend()
        store = ThreadStore(THREADS_DB)
        return chat(
            model,
            tokenizer,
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
        )
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"Axiom chat: {error}\nSee SETUP.md for local setup.\n")


if __name__ == "__main__":
    raise SystemExit(main())
