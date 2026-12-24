"""Local interactive chat with Axiom's Qwen3.5 4B backend."""

import argparse
import os
from pathlib import Path
import py_compile
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SKILLS_DIR = ROOT / "skills"
CONTEXT = 8192
DEFAULT_MAX_TOKENS = 1024
MAX_OUTPUT_TOKENS = 4096
CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
ROLE_MARKERS = ("<|im_start|>", "<|im_end|>")
MAX_MESSAGE_CHARS = 65536
CONTINUE_PROMPT = "Continue exactly where you stopped without repeating previous text."
PYTHON_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

BASE_SYSTEM_PROMPT = (
    "You are Axiom, a local offline text assistant running Qwen3.5 4B on Apple Silicon. "
    "In chat mode you have NO sandbox, NO code execution, NO web search, and NO automatic file access. "
    "Never claim to run code, search a knowledge base, or modify files automatically. "
    "Users can manually run /save, /check, and /blender on code blocks here, or use "
    "./axiom agent, ./axiom code, ./axiom brief, and ./axiom check-python in the terminal. "
    "Be concise and direct. Skip filler preambles; put working code or answers first. "
    "Ask one brief clarifying question if a request is ambiguous or destructive. "
    "If you are unsure of an API or shortcut, say so instead of guessing."
)

SKILL_TRIGGERS = {
    "blender-bpy.md": ("blender", "bpy", "3d", "mesh", "shader", "cycles", "eevee", "principled bsdf"),
}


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


def build_system_prompt(text, history=()):
    skills = select_skills(text, history)
    if not skills:
        return BASE_SYSTEM_PROMPT
    return BASE_SYSTEM_PROMPT + "\n\n" + "\n\n".join(skills)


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
        "  /blender [path]   Run the last saved script in headless Blender\n"
        "  /status           Show resource readings\n"
        "  /clear            Clear this session and prompt cache\n"
        "  /help             Show this help\n"
        "  /quit             Exit"
    )


def chat(model, tokenizer, generate, max_tokens, cache=None, planner=None):
    history = []
    last_answer = ""
    last_truncated = False
    last_script = None
    print(f"Axiom chat · Qwen3.5 4B · {CONTEXT}-token context · {max_tokens}-token reply cap")
    print("Session memory only. Commands: /continue, /save, /check, /blender, /status, /clear, /help, /quit")
    while True:
        try:
            text = input("you > ").strip()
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
            last_answer = ""
            last_truncated = False
            last_script = None
            if cache is not None:
                cache.clear()
            print("Conversation cleared.")
            continue
        if text == "/help":
            print_help()
            continue
        if text == "/status":
            try:
                print(planner(max_tokens).status if planner is not None else "Resource monitor unavailable.")
            except KeyboardInterrupt:
                print("\nResource check stopped.")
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
                _, message = check_python_file(target)
                print(message)
            except ValueError as error:
                print(f"Check failed: {error}")
            continue
        if text.startswith("/blender"):
            arg = text[len("/blender"):].strip()
            try:
                target = resolve_local_script(arg) if arg else (last_script or resolve_local_script(""))
                print(f"Running headless Blender on {target} ...")
                _, message = run_blender_script(target)
                print(message)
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
            plan = planner(max_tokens) if planner is not None else None
            if plan is not None and plan.reason:
                print(f"Resource-aware prompt processing: {plan.reason}.")
            system_prompt = build_system_prompt(text, history)
            ids, retained, removed = prepare_prompt(
                tokenizer, history, text, max_tokens, system_prompt=system_prompt
            )
            if removed:
                print(f"Context limit: omitting {removed} older conversation turn(s) from this reply.")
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
            if finish not in ("stop", "length"):
                print("Generation stopped unexpectedly. The turn was not saved.")
                continue
            if not answer:
                print("No response was generated. The turn was not saved.")
                continue
            if any(marker in answer for marker in ROLE_MARKERS):
                print("The response contained a reserved chat marker. The turn was not saved.")
                continue
            last_answer = (last_answer + "\n" + answer) if is_continue else answer
            last_truncated = finish == "length"
            if last_truncated:
                print("[Response reached the token limit. Type /continue to keep generating.]")
            if cache is not None:
                cache.commit()
            history = [
                *retained,
                {"role": "user", "content": text},
                {"role": "assistant", "content": answer},
            ]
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
        import mlx.core as mx

        # MLX-LM creates its generation stream when imported. Select the device
        # first so the CPU option does not silently generate on the GPU.
        mx.set_default_device(getattr(mx, args.device))
        from mlx_lm import load, stream_generate

        model_path, _ = verify_model("qwen35-4b")
        model, tokenizer = load(
            str(model_path),
            lazy=False,
            trust_remote_code=False,
            tokenizer_config={"trust_remote_code": False, "local_files_only": True},
        )
        mx.eval(model.parameters())
        return chat(
            model, tokenizer, stream_generate, args.max_tokens,
            PromptCache(context=CONTEXT), plan_turn,
        )
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"Axiom chat: {error}\nSee SETUP.md for local setup.\n")


if __name__ == "__main__":
    raise SystemExit(main())
