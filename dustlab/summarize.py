"""Per-method summary: mean and standard deviation of percent removed.

Output is shaped for the course deliverables: a per-method table, and the same
numbers laid out as Measurement Matrix rows (criteria down, alternatives
across) so they can be pasted in and a Pugh chart built from them.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from .images import DustlabError

MEASURES = [
    ("brightness_removed_pct", "Dust removed, brightness measure", "(B_before - B_after) / B_before"),
    ("area_removed_pct", "Dust removed, area measure", "(A_before - A_after) / A_before"),
    ("mass_removed_pct", "Dust removed, calibrated mass", "(m_before - m_after) / m_before"),
]


def _number(text: str | None) -> float:
    try:
        return float(text) if text not in (None, "") else math.nan
    except ValueError:
        return math.nan


def read_results(path: str | Path) -> list[dict[str, str]]:
    p = Path(path)
    if not p.is_file():
        raise DustlabError(f"Results file not found: {p}")
    with open(p, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or "method" not in rows[0]:
        raise DustlabError(f"{p} has no 'method' column; is it a results.csv written by `dustlab batch`?")
    return rows


def method_stats(rows: list[dict[str, str]]) -> list[dict]:
    """One record per (method, measure): n, mean, sample SD, min, max, raw values."""
    methods: list[str] = []
    for row in rows:
        if row["method"] not in methods:
            methods.append(row["method"])
    stats = []
    for method in methods:
        mine = [r for r in rows if r["method"] == method]
        for key, _, _ in MEASURES:
            values = [v for v in (_number(r.get(key)) for r in mine) if not math.isnan(v)]
            n = len(values)
            stats.append({
                "method": method,
                "measure": key,
                "n": n,
                "mean": float(np.mean(values)) if n else math.nan,
                # Sample SD (n - 1): three trials are a sample, not the population.
                "sd": float(np.std(values, ddof=1)) if n > 1 else math.nan,
                "min": min(values) if n else math.nan,
                "max": max(values) if n else math.nan,
                "values": values,
                "trials": len(mine),
                "flagged": sum(1 for r in mine if r.get("flags")),
                "failed": sum(1 for r in mine if r.get("status", "ok") != "ok"),
            })
    return stats


def _cell(stat: dict) -> str:
    if stat["n"] == 0:
        return "n/a"
    sd = "n/a" if math.isnan(stat["sd"]) else f"{stat['sd']:.1f}"
    return f"{stat['mean']:.1f} ± {sd} (n={stat['n']})"


def markdown_summary(stats: list[dict], rows: list[dict[str, str]], target: float) -> str:
    """Paste-ready markdown: per-method table, Measurement Matrix rows, trial list."""
    methods = list(dict.fromkeys(s["method"] for s in stats))
    get = {(s["method"], s["measure"]): s for s in stats}
    used = [m for m in MEASURES if any(get[(method, m[0])]["n"] for method in methods)]

    out = ["## Percent of dust removed, per method", "", "Mean ± sample standard deviation across trials.", ""]
    out.append("| Method | Trials | " + " | ".join(name + " (%)" for _, name, _ in used) + " | Trials with flags |")
    out.append("|---|---|" + "---|" * len(used) + "---|")
    for method in methods:
        first = get[(method, MEASURES[0][0])]
        cells = " | ".join(_cell(get[(method, key)]) for key, _, _ in used)
        out.append(f"| {method} | {first['trials']} | {cells} | {first['flagged']} |")

    out += ["", "## Measurement Matrix rows", "",
            f"Objective: clearance efficiency of at least {target:g}% per use. Each number is a claim; "
            "the evidence is the photo test (dustlab, synthetic-validated; see METHODS_AND_LIMITATIONS.md).", ""]
    out.append("| Criterion | Metric | Unit | " + " | ".join(methods) + " |")
    out.append("|---|---|---|" + "---|" * len(methods))
    for key, name, metric in used:
        out.append(f"| {name} | {metric}, mean ± SD | % | " + " | ".join(_cell(get[(m, key)]) for m in methods) + " |")

    out += ["", "## Every trial", "", "| Method | Trial | Brightness (%) | Area (%) | Mass (%) | Flags | Status |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        show = lambda k: "n/a" if math.isnan(_number(r.get(k))) else f"{_number(r.get(k)):.1f}"  # noqa: E731
        out.append(f"| {r['method']} | {r.get('trial', '')} | {show('brightness_removed_pct')} | {show('area_removed_pct')} | "
                   f"{show('mass_removed_pct')} | {r.get('flags', '') or '-'} | {r.get('status', 'ok')} |")
    small = [m for m in methods if get[(m, MEASURES[0][0])]["n"] < 3]
    out += ["", "Notes:", "- Flagged trials are included in the means. Look at their diagnostics images before using the numbers."]
    if small:
        out.append(f"- Fewer than 3 usable trials for: {', '.join(small)}. A standard deviation from so few trials is a rough guide only.")
    out.append("- With n = 3 the standard deviation is itself very uncertain; do not read small differences between methods as real.")
    return "\n".join(out) + "\n"


def run_summarize(results_csv: str | Path, out_dir: str | Path | None = None, target: float = 95.0) -> dict[str, Path]:
    """Write summary.csv, summary.md and summary.png next to the results."""
    rows = read_results(results_csv)
    stats = method_stats(rows)
    out = Path(out_dir) if out_dir else Path(results_csv).parent
    out.mkdir(parents=True, exist_ok=True)
    paths = {"csv": out / "summary.csv", "md": out / "summary.md", "plot": out / "summary.png"}
    with open(paths["csv"], "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["method", "measure", "n", "mean_pct", "sd_pct", "min_pct", "max_pct", "trials", "trials_with_flags"])
        for s in stats:
            fmt = lambda v: "" if math.isnan(v) else f"{v:.2f}"  # noqa: E731
            writer.writerow([s["method"], s["measure"], s["n"], fmt(s["mean"]), fmt(s["sd"]), fmt(s["min"]), fmt(s["max"]), s["trials"], s["flagged"]])
    paths["md"].write_text(markdown_summary(stats, rows, target), encoding="utf-8")

    from .plots import summary_plot

    summary_plot(stats, paths["plot"], target)
    return paths
