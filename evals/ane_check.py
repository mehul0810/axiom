"""Opt-in, offline scorer qualification. Never enables drafting for live users."""
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from axiom.runtime import ane, moe, orchestration, semantic
from axiom.runtime.backend import make_mlx_backend
from axiom.runtime.speculation import ane_stream
from axiom.runtime.draft import candidate_features
from axiom_agent import _project_input, make_prompt
from axiom_models import check_snapshot, resolve_model_path
from axiom_resources import Planner, model_session
from evals.open_public import lifetime_peak_bytes


# Frozen after fitting. Score against Qwen's greedy IDs, never a hand label.
TRANSFER = {
    "shipping": "Complete the shipping log.\nOrder 1: send to Paris.\nOrder 2: send to Paris.\n"
                "Order 3: send to Paris.\nOrder 4: send to Rome.\nOrder 5: send to",
    "round": "Continue the sequence.\nRound 1: take the left path.\nRound 2: take the left path.\n"
             "Round 3: take the right path.\nRound 4: take the right path.\nRound 5: take the",
    "code": 'def pair(row):\n    first  = row.get("first")\n    last = row.get("last")\n'
            '    return first, last\n\ndef reverse_pair(row):\n    last  = row.get("last")\n    first = row.get("',
    "novel": "Supply the missing English color.\nFor a ripe banana the usual color is yellow.\n"
             "For fresh grass the usual color is green.\nFor a ripe tomato the usual color is red.\n"
             "For a clear daytime sky the usual color is",
}


def context_check():
    task = "Change shopping money in dollars and rupees"
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder).resolve()
        topics = ("animals", "bicycle", "camera", "currency", "delivery", "flowers", "garden", "tools")
        for name in topics:
            (root / f"shopping_{name}.py").write_text(f"def {name}(): pass\n")
        files, hints, reranked = _project_input(root, task, "ane")
        if not reranked or "shopping_currency.py" not in reranked.split("Likely files")[-1].splitlines()[1]:
            raise ValueError("Expected Neural Engine context selection")
        q, *rows = semantic.embeddings([task, *topics])
        scores = ane.context_scores(q, rows)
        error = max(abs(score - math.fsum(a*b for a, b in zip(q, row))) for score, row in zip(scores, rows, strict=True))
        if error >= 0.002:
            raise ValueError("Unexpected cosine drift")
        print(json.dumps(dict(context_candidates=len(rows), max_cosine_error=error)), flush=True)
        return task, files, hints, reranked


def check_streams(planner, model, tokenizer):
    import mlx.core as mx
    from mlx_lm import stream_generate

    # Two historical continuations, followed by an ambiguous triple. Include
    # forced hit and miss controls to exercise both fork outcomes independently.
    ids = [1, 2, 3, 4, 5, 1, 2, 3, 4, 8, 1, 2, 3, 9, 7, 1, 2, 3]
    prose = tokenizer.encode("The old map marks the red gate. The new map marks the blue gate. The old map marks the")
    sequence = tokenizer.encode("A B C D E F G H I J K L M N O P Q R S T U V W X Y Z\nX E F G Q\nA B C D E F G")
    list(stream_generate(model, tokenizer, [1, 2, 3], max_tokens=2))
    cases = [("ids", ids, None), ("ids", ids, 4), ("ids", ids, 9), ("prose", prose, None),
             ("sequence", sequence, None)]
    cases.extend((name, tokenizer.encode(text), None) for name, text in TRANSFER.items())
    for name, prompt, forced in cases:
        if len(candidate_features(prompt)) < 2:
            print(json.dumps(dict(prompt=name, skipped="ambiguous triple missing")))
            if name in TRANSFER:
                continue
            raise ValueError("Control fixture no longer produces draft candidates")

        def force(tokens, logits):
            # Force only the initial decision. Let Qwen reveal any corruption
            # of the committed or restored state on the next seven tokens.
            if tokens.size != len(prompt):
                return logits
            return mx.where(mx.arange(logits.shape[-1]) == forced, 0., -float("inf"))[None, :]

        step = planner(8).check().prefill_step_size
        opts = dict(prefill_step_size=step, max_tokens=8, logits_processors=[force] if forced else None)
        print(json.dumps(dict(prompt=name,
                              forced=forced, live_eligible=orchestration.allow_draft(mx, model, step))))
        for enabled in (False, True):
            mx.clear_cache()
            mx.reset_peak_memory()
            started = time.monotonic()
            with orchestration.scratch_budget(mx), ane.DraftScorer() as rank:
                stream = (ane_stream(stream_generate, rank, model, tokenizer, prompt, **opts) if enabled
                          else stream_generate(model, tokenizer, prompt, **opts))
                tokens = [(r.token, r.text, r.finish_reason) for r in stream]
                mx.synchronize()
            stats = model.axiom_lookup_stats if enabled else {}
            print(json.dumps(dict(diagnostic_draft=enabled, seconds=time.monotonic()-started,
                                  peak_mlx=mx.get_peak_memory(), peak_child=rank.peak_bytes,
                                  lifetime_parent=lifetime_peak_bytes(), **stats)), flush=True)
            if not enabled:
                expected = tokens
            elif (tokens != expected or rank.failed or not stats["proposed"]
                  or stats["accepted"] + stats["rejected"] != stats["proposed"]
                  or mx.get_peak_memory() + rank.peak_bytes > orchestration.PEAK_LIMIT):
                raise ValueError("Invalid draft result, output mismatch or budget exceeded")
            if enabled and forced and not stats["accepted" if forced == 4 else "rejected"]:
                raise ValueError("Expected majority continuation in ambiguous forced control")


def main():
    if os.getenv("AXIOM_EXPERT_RESIDENCY") != "adaptive" or os.getenv("AXIOM_SPECULATION") != "ane":
        raise SystemExit("Select adaptive residency and ANE speculation for this diagnostic")
    _, path, spec = resolve_model_path("qwen35-35b-a3b", capability="chat")
    planner = Planner("balanced")
    with model_session("benchmark", planner=planner):
        task, files, hints, proposed = context_check()
        planner.before_load()
        check_snapshot(path, spec)
        load, release, _ = make_mlx_backend(path, **moe.chat_options(spec))
        model, tokenizer = load()
        try:
            old, new = [make_prompt(tokenizer, task, [], project_files=files, hints=hints, proposed_hints=p)[0]
                        for p in (None, proposed)]
            print(json.dumps(dict(original_tokens=len(old), reranked_tokens=len(new), changed=new != old)))
            if new == old or len(new) > len(old):
                raise ValueError("Prompt reranking failed")
            check_streams(planner, model, tokenizer)
        finally:
            model = tokenizer = None
            release()


if __name__ == "__main__":
    main()
