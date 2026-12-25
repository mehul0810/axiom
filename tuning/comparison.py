"""Paired Axiom Reason evaluation. A result is complete only after both arms pass validation."""

from argparse import Namespace
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile

from axiom_models import get_model, read_object
from evals import workflows
from tuning import adapters, recovery, roles
from tuning.protocols import PROFILES

CAP = 384
DOMAIN = "reasoning"


def _packet(cases):
    if len(cases) != 200 or len({c.id for c in cases}) != 200 or len({
            " ".join(c.prompt.casefold().split()) for c in cases}) != 200:
        raise ValueError("Expected 200 unique Axiom Reason holdout questions.")
    for c in cases:
        if (c.category != DOMAIN or c.history or c.reference or not c.prompt.strip()
                or not isinstance(c.expected, str) or not c.expected.strip()
                or not re.fullmatch(r"[a-z][a-z0-9_-]*_[0-9]{3}", c.id)):
            raise ValueError("Expected single-turn reasoning cases with family_000 identifiers.")
    packet = json.dumps([asdict(c) for c in cases], sort_keys=True).encode()
    return hashlib.sha256(packet).hexdigest()


def _identity(run, cases, profile):
    digest = _packet(cases)
    key, spec = get_model(adapters.BASES[DOMAIN], capability="chat")
    if not spec.get("pinned_eval") or not spec.get("revision"):
        raise ValueError("Axiom Reason evaluation needs a pinned base model.")
    if profile not in (None, *PROFILES):
        raise ValueError("Unknown comparison profile.")
    _, weights = adapters.verified_adapter(run, DOMAIN, key, spec["revision"], profile=profile)
    protocol = dict(profile=profile, protocol_sha256=PROFILES[profile].protocol_digest()) if profile else {}
    return dict(**protocol, run=run, cases_sha256=digest, model=key, revision=spec["revision"],
                repository=spec["repo"], context=min(4096, spec["max_context"]),
                weights_sha256=weights, recipe=adapters.recipe(DOMAIN))


def _metrics(report, cases, identity, *, tuned):
    """Validate all rows against the original keys instead of trusting aggregate scores."""
    run = identity["run"] if tuned else None
    if any(report.get(k) != identity.get(k) for k in ("profile", "protocol_sha256")):
        raise ValueError("Comparison protocol mismatch.")
    if (report["adapter_run"] != run or report["adapter_selection"] != "labelled-first-attempt"
            or report["mode"] != "assisted" or report["device"] != "gpu"
            or report["thinking"] != "off" or report["max_tokens"] != CAP
            or report["cases_sha256"] != identity["cases_sha256"]
            or report["retries"] != 0 or report["recovered"] != 0 or len(report["batches"]) != 1):
        raise ValueError("Mismatched reasoning evaluation settings or case digest.")
    batch = report["batches"][0]
    adapter = DOMAIN if tuned else None
    weights = identity["weights_sha256"] if tuned else None
    if (any(batch[k] != identity[k] for k in ("model", "repository", "revision", "context"))
            or batch.get("adapter") != adapter or batch.get("weights_sha256") != weights
            or batch["retry"] is not False or batch["count"] != len(cases)
            or batch["max_tokens"] != CAP or batch["device"] != "gpu"
            or batch["prefill_step_size"] != 128):
        raise ValueError("Expected matched eco batches on the verified model and adapter.")
    rows = report["cases"]
    if not isinstance(rows, list) or len(rows) != len(cases):
        raise ValueError("Incomplete evaluation packet.")
    for case, row in zip(cases, rows):
        if (row["id"] != case.id or row["category"] != DOMAIN or row["model"] != identity["model"]
                or row.get("adapter") != adapter or row["thinking"] is not False or "attempts" in row
                or row["status"] not in ("pass", "fail") or row["finish"] not in ("stop", "length")
                or not isinstance(row["answer"], str)
                or workflows.matches(case, row["answer"]) != (row["status"] == "pass")):
            raise ValueError(f"Incomplete or mismatched evaluation result for {case.id}.")
        if identity.get("profile") in PROFILES:
            if not isinstance(row.get("plan"), str):
                raise ValueError("Missing plan.")
            answer = PROFILES[identity["profile"]].solve(case.prompt, row["plan"]) if row["finish"] == "stop" else ""
            if row["answer"] != answer:
                raise ValueError("Answer does not match the recorded plan.")
        if (any(type(row[k]) is not int or row[k] <= 0
                for k in ("generated_tokens", "prompt_tokens", "mlx_peak_bytes"))
                or row["generated_tokens"] > CAP or not math.isfinite(row["inference_s"])
                or row["inference_s"] < 0):
            raise ValueError(f"Invalid evaluation metrics for {case.id}.")
    # Reasoning cases have no executable reference and therefore never receive a repair.
    summary = workflows.summarize(rows)
    if report["summary"] != summary or report["first_pass"] != summary or report["categories"] != {DOMAIN: summary}:
        raise ValueError("Recorded scores disagree with the graded replies.")
    diagnostics = {}
    if identity.get("profile") in PROFILES:
        diagnostics["rejected_plans"] = sum(not r["answer"] for r in rows)
    return dict(**diagnostics, first_pass=summary["pass"], final_pass=summary["pass"],
                prompt_tokens=sum(r["prompt_tokens"] for r in rows),
                generated_tokens=sum(r["generated_tokens"] for r in rows),
                inference_s=round(sum(r["inference_s"] for r in rows), 4),
                peak_mlx_bytes=summary["max_mlx_peak_bytes"])


def _summarize(identity, cases, reports):
    try:
        base, adapter = reports["base"], reports["adapter"]
        for key in ("platform", "python", "runner_sha256", "guidance_sha256"):
            if not base[key] or base[key] != adapter[key]:
                raise ValueError(f"Cannot compare mismatched {key}.")
        scores = {arm: _metrics(reports[arm], cases, identity, tuned=arm == "adapter")
                  for arm in ("base", "adapter")}
    except (AttributeError, IndexError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError("Incomplete or malformed reasoning evaluation.") from exc
    families = {}
    for a, b in zip(base["cases"], adapter["cases"]):
        if identity.get("profile") in PROFILES:
            fingerprint = a.get("prompt_sha256")
            if (not isinstance(fingerprint, str) or not re.fullmatch("[a-f0-9]{64}", fingerprint)
                    or fingerprint != b.get("prompt_sha256") or a["prompt_tokens"] != b["prompt_tokens"]):
                raise ValueError("Plan prompts differ between arms.")
        family = a["id"].rsplit("_", 1)[0]
        group = families.setdefault(family, dict(total=0, base=0, adapter=0, gains=0, losses=0))
        group["total"] += 1
        group["base"] += a["status"] == "pass"
        group["adapter"] += b["status"] == "pass"
        if a["status"] != b["status"]:
            group["gains" if b["status"] == "pass" else "losses"] += 1
    gains = sum(g["gains"] for g in families.values())
    losses = sum(g["losses"] for g in families.values())
    return dict(**identity, **scores, total=len(cases), gains=gains, losses=losses,
                delta=gains-losses, families=families)


def evaluate(run, cases, output, *, profile=None):
    """Run both arms, then publish the complete private report without replacing an existing file."""
    output = Path(output)
    if output.is_symlink() or output.exists():
        raise ValueError("An evaluation already exists. Use compare to review it.")
    cases = tuple(cases)
    identity = _identity(run, cases, profile)
    reports = {}
    for arm in ("base", "adapter"):
        args = Namespace(check=False, assist=True, profile=profile, model=None, max_tokens=CAP, thinking="off",
                         domain_bases=arm == "base", adapters=run if arm == "adapter" else None)
        reports[arm] = workflows.run(cases, args)
        if reports[arm].get("summary", {}).get("error") or reports[arm].get("summary", {}).get("skip"):
            raise ValueError(f"Incomplete {arm} evaluation. Check errors and skipped cases.")
    summary = _summarize(identity, cases, reports)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent) as stream:
        json.dump(dict(**reports, summary=summary), stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
        # Keep a failed or unreadable report from occupying the one-shot destination.
        compare(run, cases, Path(stream.name), profile=profile)
        os.link(stream.name, output)
    return summary


def compare(run, cases, output, *, profile=None, recover=False):
    """Read and regrade saved responses without loading the model."""
    cases = tuple(cases)
    report = read_object(Path(output))
    summary = _summarize(_identity(run, cases, profile), cases, report)
    if report.get("summary") != summary:
        raise ValueError("Comparison summary does not match the current adapter, recipe or evaluation.")
    if recover:
        if profile != roles.PROFILE:
            raise ValueError("Recovery is only available for roles-v1.")
        return dict(summary, recovery=recovery.replay(cases, report))
    return summary
