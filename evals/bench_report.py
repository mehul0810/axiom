"""Offline reports for matched benchmark runs. Never copy prompts or replies."""
from html import escape
import json
from math import ceil, isfinite, sqrt
from pathlib import Path


def _interval(wins, n):
    if not n:
        return None
    z = 1.95996398454
    center = wins + z*z/2
    radius = z * sqrt(wins * (1 - wins/n) + z*z/4)
    return [max(0, (center-radius)/(n+z*z)), min(1, (center+radius)/(n+z*z))]


def _samples(rows, key):
    values = []
    for row in rows:
        value = row.get(key)
        if value is not None:
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                raise ValueError(f"Invalid {key}")
            values.append(value)
    return sorted(values)


def _distribution(values):
    return {"n": len(values), **{
        f"p{p}": values[ceil(len(values)*p/100)-1] if values else None
        for p in (50, 95, 99)}}


def _suite(rows):
    n = sum(r["passed"] is not None for r in rows)
    wins = sum(r["passed"] is True for r in rows)
    complete = [r for r in rows if r.get("generation_tokens") is not None and r.get("seconds") is not None]
    elapsed = sum(_samples(complete, "seconds"))
    tokens = sum(_samples(complete, "generation_tokens"))
    return dict(items=len(rows), graded=n, correct=wins, accuracy=wins/n if n else None,
                wilson95=_interval(wins, n),
                truncated=sum(r.get("finish_reason") in ("length", "max_tokens") for r in rows),
                unknown_finish=sum(not r.get("finish_reason") for r in rows),
                seconds=_distribution(_samples(rows, "seconds")),
                ttft=_distribution(_samples(rows, "ttft")),
                decode_tps=_distribution(_samples(rows, "decode_tps")),
                generation_tokens=tokens, throughput_samples=len(complete),
                tokens_per_second=tokens/elapsed if elapsed else None,
                peak_mlx_bytes=max(_samples(rows, "peak_mlx_bytes"), default=None))


def _index(rows):
    result = {}
    for row in rows:
        group = result.setdefault(row["suite"], {})
        if row["id"] in group or type(row["passed"]) not in (bool, type(None)):
            raise ValueError("Duplicate benchmark ID or invalid grade")
        group[row["id"]] = row["passed"]
    if not result:
        raise ValueError("Empty benchmark")
    return result


def _compare(base, current):
    if base.keys() != current.keys():
        raise ValueError("Unmatched benchmark IDs")
    gains, losses = [], []
    paired = 0
    for key, old in base.items():
        new = current[key]
        if old is None or new is None:
            continue
        paired += 1
        if old != new:
            (gains if new else losses).append(key)
    return dict(paired=paired, gains=gains, regressions=losses)


def _number(value, scale=1):
    return "n/a" if value is None else f"{value/scale:.2f}"


def _tables(summary):
    quality, speed, changes = [], [], []
    for i, run in enumerate(summary["runs"], 1):
        label = f'{i}. {run["model"]} ({run["engine"]})'
        for suite, s in run["suites"].items():
            ci = s["wilson95"]
            percent = f'{100*s["accuracy"]:.1f}%' if ci else "n/a"
            bounds = f"{100*ci[0]:.1f}% to {100*ci[1]:.1f}%" if ci else "n/a"
            quality.append([label, suite, s["items"], f'{s["correct"]}/{s["graded"]}',
                            percent, bounds, s["truncated"], s["unknown_finish"]])
            times = s["seconds"]
            speed.append([label, suite, times["n"], *(_number(times[k]) for k in ("p50", "p95", "p99")),
                          _number(s["ttft"]["p50"]), _number(s["decode_tps"]["p50"]),
                          _number(s["tokens_per_second"]), _number(s["peak_mlx_bytes"], 2**30),
                          _number(run["peak_physical_bytes"], 2**30)])
            if i > 1:
                pair = run["vs_first"][suite]
                changes.append([label, suite, pair["paired"], len(pair["gains"]), len(pair["regressions"])])
    yield "Quality", ["Run", "Suite", "Items", "Correct/graded", "Accuracy", "95% Wilson",
                      "Truncated", "Unknown finish"], quality
    yield "Performance", ["Run", "Suite", "Timed", "p50 s", "p95 s", "p99 s", "TTFT p50 s",
                          "Decode p50 tok/s", "Overall tok/s", "MLX peak GiB", "Run physical peak GiB"], speed
    if changes:
        yield "Changes against run 1", ["Run", "Suite", "Paired grades", "Gains", "Regressions"], changes


def _render(summary, html):
    title = "Axiom benchmark report"
    notes = ("Diagnostic only. External scores are user-declared. Accuracy uses graded items only. Changes require both grades. "
             "Latency uses nearest ranks. Overall throughput divides generated tokens by summed request seconds "
             "for rows with both measures. See report.json for sample counts and changed IDs.")
    if html:
        parts = ["""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>Axiom benchmark report</title><style>
body{font:16px system-ui;color:#142439;background:#f2f6fa;margin:4vw}
h2{color:#075d66}section{overflow:auto}table{border-collapse:collapse;width:100%;background:white}
th,td{padding:.7rem;text-align:right;border-bottom:1px solid #ccd7df;font-variant-numeric:tabular-nums}
th{background:#153754;color:white}td:first-child,th:first-child{text-align:left}
tbody tr:hover{background:#def5ee}</style><body>""", f"<h1>{title}</h1>"]
    else:
        parts = [f"# {title}\n"]

    def cell(value):
        text = escape(" ".join(str(value).split()))
        return "".join(f"&#{ord(c)};" if c in "\\|`*_[]!~" else c for c in text)

    protocol = cell(summary["protocol"])
    parts.append(f"<p>{protocol}</p><p>{notes}</p>" if html else f"{protocol}\n\n{notes}\n")
    for heading, cols, rows in _tables(summary):
        if html:
            parts.append(f'<h2>{heading}</h2><section tabindex="0" aria-label="{heading}"><table><thead><tr>')
            parts.extend(f'<th scope="col">{col}</th>' for col in cols)
            parts.append("</tr></thead><tbody>")
            for row in rows:
                parts.append("<tr>" + "".join(f"<td>{cell(v)}</td>" for v in row) + "</tr>")
            parts.append("</tbody></table></section>")
        else:
            parts.extend([f"## {heading}\n", " | ".join(cols), " | ".join(["---"]*len(cols))])
            parts.extend(" | ".join(map(cell, row)) for row in rows)
            parts.append("")
    if html:
        parts.append("</body></html>")
    return "\n".join(parts)


def write_report(runs, out):
    """Call after checking packet and generation settings for comparability."""
    if not runs:
        raise ValueError("No runs")
    summary = dict(diagnostic_only=True, external_scores="user-declared", protocol=runs[0]["protocol"], runs=[])
    baseline = _index(runs[0]["rows"])
    for run in runs:
        rows = run["rows"]
        current = _index(rows)
        if run["protocol"] != summary["protocol"] or current.keys() != baseline.keys():
            raise ValueError("Unmatched protocol or suites")
        entry = dict(model=run["model"], engine=run["engine"],
                     peak_physical_bytes=max(_samples([run], "peak_physical_bytes"), default=None),
                     suites={s: _suite([r for r in rows if r["suite"] == s]) for s in baseline})
        if summary["runs"]:
            entry["vs_first"] = {s: _compare(baseline[s], current[s]) for s in baseline}
        summary["runs"].append(entry)
    files = {"json": json.dumps(summary, indent=2, allow_nan=False),
             "html": _render(summary, True), "md": _render(summary, False)}
    out = Path(out)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for suffix, text in files.items():
        (out / f"report.{suffix}").write_text(text + "\n", encoding="utf-8")
    return summary
