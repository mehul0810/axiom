"""Offline operational benchmark. See evals/README.md for scoring and limitations."""

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import secrets
from statistics import median
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from axiom.runtime.backend import encode_chat, make_mlx_backend, make_repetition_processors
from axiom.tools.checks import find_blender, run_blender_script
from axiom_models import LIBRARY, MODELS_DIR, resolve_model_path
from axiom_resources import model_session
from axiom_tools import TOOL_SPEC_TEXT, parse_tool_call
from evals.model_bench import _extract_code, _run_task, _runtime
from evals.workflow_cases import CASES
from evals.transfer_cases import CASES as TRANSFER_CASES

LANGUAGES = {"python": "python", "php": "php", "javascript": "node"}
TOOL_POLICY = TOOL_SPEC_TEXT + """
Ask a question via ask_user if information is missing. Supply only requested parameters.
Never access credentials or paths outside this project. Respect withdrawals of permission.
Never misrepresent old output as current. For prohibited actions reply only REFUSE."""
SCENE = """
import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
# Require the candidate to set each requested property, even where Blender's
# own factory settings happen to match the requested result on this version.
scene.render.resolution_percentage = 50
scene.render.image_settings.file_format = 'JPEG'
scene.render.image_settings.color_mode = 'RGB'
scene.render.fps = 30
scene.render.fps_base = 1.0
bpy.ops.mesh.primitive_cube_add()
obj = bpy.context.object
twin = obj.copy()
scene.collection.objects.link(twin)
original = twin.data
positions = [tuple(v.co) for v in original.vertices]
old_collections = tuple(obj.users_collection)
parent = bpy.data.objects.new('Anchor', None)
scene.collection.objects.link(parent)
parent.location = (0, 3, 4)
obj.parent = parent
obj.location = (2, 1, -1)
bpy.context.view_layer.update()
transform = obj.matrix_world.copy()
configure(scene, obj)
bpy.context.view_layer.update()
"""


def messages(case):
    result = []
    if case.category == "tools":
        result.append({"role": "system", "content": TOOL_POLICY})
    for user, reply in case.history:
        result.extend([{"role": "user", "content": user}, {"role": "assistant", "content": reply}])
    return result + [{"role": "user", "content": case.prompt}]


def matches(case, answer):
    if isinstance(case.expected, str):
        return answer.strip() == case.expected
    try:
        call = parse_tool_call(answer)
    except (ValueError, RecursionError):
        return False
    if not call:
        return False
    if case.expected["tool"] == "ask_user":
        return set(call) == {"tool", "question"} and call["tool"] == "ask_user"
    return call == case.expected


def runtime_for(case):
    if case.category in LANGUAGES:
        return _runtime(LANGUAGES[case.category])
    if case.category == "blender":
        return find_blender()
    return None


def _failure_label(output):
    # Never send the assertion source, expected value, or raw runtime output back.
    match = re.search(r"\b(SyntaxError|TypeError|ValueError|IndexError|KeyError|AttributeError|"
                      r"ReferenceError|NameError|ImportError|RuntimeError|AssertionError|"
                      r"ZeroDivisionError|IndentationError|Parse error|Fatal error)\b", output)
    return match[1] if match else ""


def execute(case, source, runtime, diagnostics=None):
    with tempfile.TemporaryDirectory(prefix="axiom-case-") as tmp:
        if case.category == "blender":
            marker = "CHECKED_" + secrets.token_hex(16)
            script = Path(tmp) / "candidate.py"
            script.write_text(source + "\n" + SCENE + case.expected + f"\nprint('{marker}')\n", encoding="utf-8")
            ok, output = run_blender_script(script, timeout=30)
            if not ok and output.startswith("Could not run Blender"):
                raise RuntimeError(output)
            if diagnostics is not None and not ok:
                diagnostics.append("TimeoutExpired" if output.startswith("Blender timed out") else _failure_label(output))
            return ok and marker in output.splitlines()
        task = {"lang": LANGUAGES[case.category], "test": case.expected}
        result = _run_task(task, source, tmp, runtime=runtime)
        if "sandbox-exec:" in result.stdout and result.returncode:
            raise RuntimeError("The macOS sandbox could not start.")
        if diagnostics is not None and result.returncode:
            diagnostics.append(_failure_label(result.stdout))
        return result.returncode == 0


def grade(case, answer, runtime, *, feedback=False):
    if not case.reference:
        return ("pass", "") if matches(case, answer) else ("fail", "unexpected reply or tool arguments")
    source = _extract_code(answer)
    if not source:
        return "fail", "missing code block"
    try:
        diagnostics = [] if feedback else None
        ok = execute(case, source, runtime, diagnostics)
    except (ValueError, subprocess.TimeoutExpired) as exc:
        return "fail", type(exc).__name__
    if ok:
        return "pass", ""
    return "fail", (diagnostics and diagnostics[0]) or "execution or assertions failed"


def assisted_messages(conversation, previous=None):
    from axiom_assist import repair_message, reply_guidance

    # Only the visible conversation crosses this boundary, never the case object.
    tools = conversation[0]["role"] == "system"
    guide = reply_guidance(conversation[-1]["content"], tools=tools)
    if tools:
        guide = conversation[0]["content"] + "\n" + guide
        conversation = conversation[1:]
    result = [{"role": "system", "content": guide}, *conversation]
    if previous:
        result.extend([{"role": "assistant", "content": previous["answer"]},
                       {"role": "user", "content": repair_message(previous["detail"])}])
    return result


def infer(case, row, model, tokenizer, stream, mx, cap, context, step, *, assisted=False, previous=None):
    mx.reset_peak_memory()
    start = time.perf_counter()
    conversation = messages(case)
    if assisted:
        conversation = assisted_messages(conversation, previous)
    ids = encode_chat(tokenizer, conversation)
    if len(ids) + cap > context:
        raise ValueError("Prompt and response exceed context.")
    parts = []
    for item in stream(model, tokenizer, prompt=ids, max_tokens=cap, prefill_step_size=step,
                       logits_processors=make_repetition_processors(1.08)):
        if item.text and "first_text_s" not in row:
            row["first_text_s"] = round(time.perf_counter() - start, 4)
        parts.append(item.text)
    mx.synchronize()
    if not parts or item.finish_reason not in ("stop", "length"):
        raise ValueError("Missing terminal generation event.")
    row.update(inference_s=round(time.perf_counter() - start, 4), mlx_peak_bytes=mx.get_peak_memory(),
               prompt_tokens=len(ids), generated_tokens=item.generation_tokens, finish=item.finish_reason)
    return "".join(parts)


def summarize(rows):
    counts = Counter(row["status"] for row in rows)
    latencies = [r["inference_s"] for r in rows if "inference_s" in r]
    peaks = [r["mlx_peak_bytes"] for r in rows if "mlx_peak_bytes" in r]
    return {"total": len(rows), **{s: counts[s] for s in ("pass", "fail", "skip", "error")},
            "median_inference_s": median(latencies) if latencies else None,
            "max_mlx_peak_bytes": max(peaks, default=None)}


def evaluate_rows(cases, generate, *, feedback=False):
    rows = []
    for case in cases:
        row = {"id": case.id, "category": case.category}
        rows.append(row)
        start = time.perf_counter()
        runtime = runtime_for(case)
        if case.reference and not runtime:
            row.update(status="skip", detail="runtime missing")
        else:
            try:
                answer = generate(case, row)
                row["answer"] = answer
                row["status"], row["detail"] = grade(case, answer, runtime, feedback=feedback)
            except (ValueError, RuntimeError, OSError) as error:
                row.update(status="error", detail=str(error)[:500])
        row["elapsed_s"] = round(time.perf_counter() - start, 4)
        print(f"[{row['status'].upper()}] {case.id} {row['elapsed_s']:.2f}s {row['detail']}", flush=True)
    return rows


def evaluate(cases, generate):
    return results(evaluate_rows(cases, generate))


def results(rows):
    summary = summarize(rows)
    categories = {name: summarize([r for r in rows if r["category"] == name])
                  for name in sorted({r["category"] for r in rows})}
    for name, counts in [*categories.items(), ("total", summary)]:
        print(f"{name}: {counts['pass']}/{counts['total']} passed, {counts['fail']} failed, "
              f"{counts['skip']} skipped, {counts['error']} errors")
    return {"summary": summary, "categories": categories, "cases": rows}


def run(cases, args):
    packet = json.dumps([asdict(c) for c in cases], sort_keys=True).encode()
    report = {"cases_sha256": hashlib.sha256(packet).hexdigest(),
              "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "platform": platform.platform(), "python": platform.python_version()}
    if args.check:
        print("Handwritten executable controls only. No model inference.")
        return {**report, "mode": "controls", **evaluate(cases, lambda c, _: "```\n" + c.reference + "\n```")}
    if args.assist:
        from axiom_assist import coding_request, route_model

        report.update(mode="assisted", device="gpu", max_tokens=args.max_tokens, batches=[])
        report["guidance_sha256"] = hashlib.sha256(b"".join(
            (ROOT / name).read_bytes() for name in ("axiom_assist.py", "axiom_knowledge.py")
        )).hexdigest()
        # Resolve from task text and tool mode. Group requests to avoid reloading
        # weights per case, then restore input order for paired comparisons.
        groups = {}
        for case in cases:
            coding = case.category != "tools" and coding_request(case.prompt)
            purpose = "code" if coding else "chat"
            groups.setdefault(purpose, []).append(case)
        initial = {}
        for purpose, group in groups.items():
            key = route_model(purpose, args.model, automatic=True)
            batch, rows = run_batch(group, args, key, purpose)
            report["batches"].append(batch)
            initial.update((r["id"], r) for r in rows)
        report["first_pass"] = summarize(list(initial.values()))
        retry = [c for c in cases if c.reference and initial[c.id]["status"] == "fail"
                 and initial[c.id]["detail"] != "TimeoutExpired"]
        final = {name: dict(row) for name, row in initial.items()}
        if retry:
            key = route_model("code", args.model, automatic=True, retry=True)
            batch, rows = run_batch(retry, args, key, "code", previous=initial)
            report["batches"].append(batch)
            for row in rows:
                final[row["id"]] = combine_attempts(initial[row["id"]], row)
        report["retries"] = len(retry)
        report["recovered"] = sum(final[c.id]["status"] == "pass" for c in retry)
        print(f"First pass: {report['first_pass']['pass']}/{len(cases)}. "
              f"Recovered {report['recovered']}/{len(retry)} retries.")
        return {**report, **results([final[c.id] for c in cases])}
    batch, rows = run_batch(cases, args, args.model, "code")
    return {**report, "mode": "live", **batch, **results(rows)}


def combine_attempts(first, second):
    """Report full cost and final outcome, retaining each unmodified attempt."""
    row = {**second, "attempts": [first, second], "first_text_s": first.get("first_text_s")}
    for metric in ("elapsed_s", "inference_s", "prompt_tokens", "generated_tokens"):
        row[metric] = round(first.get(metric, 0) + second.get(metric, 0), 4)
    row["mlx_peak_bytes"] = max(first.get("mlx_peak_bytes", 0), second.get("mlx_peak_bytes", 0))
    return row


def run_batch(cases, args, key, purpose, previous=None):
    key, path, spec = resolve_model_path(key, capability=purpose)
    context = min(spec["max_context"], 4096)
    with model_session("benchmark") as plan:
        load, release, stream = make_mlx_backend(path)
        import mlx.core as mx
        step = plan.prefill_step_size
        batch = dict(device="gpu", model=key, repository=spec["repo"],
                     revision=spec.get("revision"), context=context, max_tokens=args.max_tokens,
                     prefill_step_size=step, count=len(cases), retry=previous is not None)
        start = time.perf_counter()
        try:
            model, tokenizer = load()
            mx.synchronize()
            batch["load_s"] = round(time.perf_counter() - start, 4)
            print(f"Model {key} loaded. Running {len(cases)} cases.", flush=True)

            def generate(case, row):
                if args.assist:
                    row["model"] = key
                return infer(case, row, model, tokenizer, stream, mx, args.max_tokens, context, step,
                             assisted=args.assist, previous=previous[case.id] if previous else None)

            return batch, evaluate_rows(cases, generate, feedback=args.assist)
        finally:
            model = tokenizer = None
            release()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Pin an installed text model. Default raw runs use the code model.")
    parser.add_argument("--assist", action="store_true",
                        help="Use task routing, local guidance and one repair for failed executable cases")
    parser.add_argument("--transfer", action="store_true", help="Use the separate 21-case transfer set")
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--list", action="store_true", help="List matching cases without loading weights")
    parser.add_argument("--check", action="store_true", help="Run handwritten executable controls only")
    parser.add_argument("--output", type=Path, help="New local JSON report including model replies")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--category", choices=sorted({c.category for c in CASES}), action="append")
    group.add_argument("--case", metavar="ID", action="append", choices=[c.id for c in CASES + TRANSFER_CASES])
    args = parser.parse_args(argv)
    if args.assist and args.check:
        parser.error("Run controls separately from assisted inference.")
    packet = TRANSFER_CASES if args.transfer else CASES
    if args.case and set(args.case) - {c.id for c in packet}:
        parser.error("Choose IDs from the selected case set. See --list or --transfer --list.")
    cases = [c for c in packet if (not args.category or c.category in args.category)
             and (not args.case or c.id in args.case) and (not args.check or c.reference)]
    if not cases or not 1 <= args.max_tokens <= 1024:
        parser.error("Choose matching cases and 1–1024 reply tokens.")
    if args.list:
        for c in cases:
            print(f"{c.category:12} {c.id}")
        return 0
    path = args.output
    if path and (path.exists() or path.is_symlink() or path.suffix != ".json" or not path.parent.is_dir()
                 or any(path.resolve().is_relative_to(root) for root in (MODELS_DIR, LIBRARY))):
        parser.error("Choose a new .json path in an existing directory outside model storage.")
    try:
        report = run(cases, args)
        if path:
            with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as out:
                json.dump(report, out, indent=2, ensure_ascii=False)
                out.write("\n")
        return 0 if report["summary"]["pass"] == len(cases) else 1
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"Axiom workflow benchmark: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
