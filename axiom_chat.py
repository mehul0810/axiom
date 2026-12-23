"""Local interactive chat with Axiom's Qwen3.5 4B backend."""

import argparse
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
CONTEXT = 2048
CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
ROLE_MARKERS = ("<|im_start|>", "<|im_end|>")
MAX_MESSAGE_CHARS = 65536


def prepare_prompt(tokenizer, history, text, max_tokens):
    """Retain complete recent turns while reserving space for the reply."""
    if not text.strip():
        raise ValueError("Enter a message.")
    if len(text) > MAX_MESSAGE_CHARS:
        raise ValueError(f"Message exceeds {MAX_MESSAGE_CHARS} characters.")
    if any(marker in text for marker in ROLE_MARKERS):
        raise ValueError("Message contains a reserved chat role marker. Remove it and retry.")
    if text.strip().startswith("<tool_response>") and text.strip().endswith("</tool_response>"):
        raise ValueError("Add a question around the tool response text and retry.")
    current = {"role": "user", "content": text}
    kept = list(history)
    removed = 0
    while True:
        try:
            ids = tokenizer.apply_chat_template(
                [*kept, current],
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


def chat(model, tokenizer, generate, max_tokens, cache=None, planner=None):
    history = []
    print("Axiom chat · Qwen3.5 4B · 2048-token context")
    print("Session memory only. Commands: /clear, /status, /help, /quit")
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
            if cache is not None:
                cache.clear()
            print("Conversation cleared.")
            continue
        if text == "/help":
            print("/clear clears this session. /status shows resource readings. /quit exits.")
            continue
        if text == "/status":
            try:
                print(planner(max_tokens).status if planner is not None else "Resource monitor unavailable.")
            except KeyboardInterrupt:
                print("\nResource check stopped.")
            continue

        try:
            plan = planner(max_tokens) if planner is not None else None
            if plan is not None and plan.reason:
                print(f"Resource-aware prompt processing: {plan.reason}.")
            ids, retained, removed = prepare_prompt(tokenizer, history, text, max_tokens)
            if removed:
                print(f"Context limit: omitting {removed} older conversation turn(s) from this reply.")
            print("axiom > ", end="", flush=True)
            pieces = []
            finish = None
            if cache is None:
                options = {"prefill_step_size": plan.prefill_step_size} if plan is not None else {}
                stream = generate(model, tokenizer, prompt=ids, max_tokens=max_tokens, **options)
            else:
                messages = [*retained, {"role": "user", "content": text}]
                stream = cache.stream(model, tokenizer, generate, ids, max_tokens, messages,
                                      trimmed=bool(removed),
                                      prefill_step_size=plan.prefill_step_size if plan is not None else 2048)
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
            if finish == "length":
                print("[Response reached the token limit.]")
            if any(marker in answer for marker in ROLE_MARKERS):
                print("The response contained a reserved chat marker. The turn was not saved.")
                continue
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
    parser.add_argument("--max-tokens", type=int, default=384)
    args = parser.parse_args()
    if not 1 <= args.max_tokens <= 1024:
        parser.error("--max-tokens must be between 1 and 1024.")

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
        return chat(model, tokenizer, stream_generate, args.max_tokens, PromptCache(), plan_turn)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"Axiom chat: {error}\nSee README.md for local setup.\n")


if __name__ == "__main__":
    raise SystemExit(main())
