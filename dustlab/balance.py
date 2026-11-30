"""Mass balance from scale readings: the ground truth when a scale is available.

The team's objective is defined by mass, so weighing is the direct measurement
and the photo method is the proxy. This module does the bookkeeping:

    initial dust        = (glass + paper with dust, before) - (clean glass + paper)
    remaining on glass  = (glass + paper, after)            - (clean glass + paper)
    collected by tool   = tool after - tool before
    scattered off glass = initial - remaining - collected      (by difference)

Scattered is never weighed; it is whatever is left over. So every weighing
error lands in it, and a negative value means a measurement problem.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

from .batch import format_cell, write_results_csv
from .images import DustlabError
from .summarize import _number, read_results

READINGS = ("clean_g", "before_g", "after_g", "tool_before_g", "tool_after_g")
COARSE_POINTS = 5.0  # worst-case error in percent removed above which the scale is too coarse


def compute_balance(row: dict[str, str], resolution: float = 0.01) -> dict:
    """Mass balance for one trial. `resolution` is the smallest step the scale shows."""
    clean, before, after = (_number(row.get(k)) for k in READINGS[:3])
    tool_before, tool_after = (_number(row.get(k)) for k in READINGS[3:])
    flags: list[str] = []
    out = {"method": row.get("method", ""), "trial": row.get("trial", "")}
    if any(math.isnan(v) for v in (clean, before, after)):
        raise DustlabError(f"{out['method']} trial {out['trial']}: clean_g, before_g and after_g are all required.")

    initial = before - clean
    remaining = after - clean
    collected = tool_after - tool_before  # NaN when the tool was not weighed (baseline run)
    scattered = initial - remaining - collected

    removed = collected_pct = scattered_pct = error_pts = math.nan
    if initial <= 0:
        flags.append("INITIAL_NOT_POSITIVE: the dusty glass weighs no more than the clean glass; readings are swapped or the scale cannot see the dust.")
    else:
        removed = 100.0 * (initial - remaining) / initial
        collected_pct = 100.0 * collected / initial
        scattered_pct = 100.0 * scattered / initial
        # Each difference of two readings can be off by one scale step. Worst
        # case for the ratio remaining/initial:
        error_pts = 100.0 * resolution * (1.0 + abs(remaining) / initial) / initial
        if error_pts > COARSE_POINTS:
            flags.append(f"COARSE_SCALE: one scale step ({resolution:g} g) is {100 * resolution / initial:.1f}% of the initial dust ({initial:.2f} g), "
                         f"so removed% is only known to about +/-{error_pts:.0f} points. Use more dust or a finer scale.")
    if remaining < -1.5 * resolution:
        flags.append("NEGATIVE_REMAINING: the glass weighs less after cleaning than when clean. Measurement problem (drift, re-zero, something removed).")
    if not math.isnan(collected) and collected < -1.5 * resolution:
        flags.append("TOOL_LOST_MASS: the tool is lighter after use. Putty left residue on the glass or the roller shed a sheet; collected and scattered are not meaningful.")
    if not math.isnan(scattered) and scattered < 0:
        size = "within the scale's rounding" if abs(scattered) <= 2.5 * resolution else "a measurement problem"
        flags.append(f"NEGATIVE_SCATTER: scattered = {scattered:.3f} g is negative ({size}). The tool gained more than the glass lost; it may have picked up something other than this dust.")
    out.update({
        "initial_g": initial, "remaining_g": remaining, "collected_g": collected, "scattered_g": scattered,
        "removed_pct": removed, "collected_pct": collected_pct, "scattered_pct": scattered_pct,
        "removed_error_pts": error_pts, "flags": " | ".join(flags),
    })
    return out


def read_readings(path: str | Path) -> list[dict[str, str]]:
    p = Path(path)
    if not p.is_file():
        raise DustlabError(f"Scale readings file not found: {p}")
    with open(p, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    missing = [c for c in ("method", "trial", *READINGS) if not rows or c not in rows[0]]
    if missing:
        raise DustlabError(f"{p} is missing columns: {', '.join(missing)}. Expected: method, trial, {', '.join(READINGS)}.")
    return rows


def run_balance(readings_csv: str | Path, *, resolution: float = 0.01, photo_results: str | Path | None = None,
                out: str | Path | None = None) -> tuple[list[dict], Path]:
    """Compute the balance for every trial and, if given, compare with the photo results."""
    rows = [compute_balance(r, resolution) for r in read_readings(readings_csv)]
    if photo_results:
        photo = {(r["method"], str(r.get("trial", ""))): r for r in read_results(photo_results)}
        for row in rows:
            match = photo.get((row["method"], str(row["trial"])))
            brightness = _number(match.get("brightness_removed_pct")) if match else math.nan
            mass = _number(match.get("mass_removed_pct")) if match else math.nan
            row["photo_brightness_removed_pct"] = brightness
            row["photo_mass_removed_pct"] = mass
            # Positive = the photo says more was removed than the scale does.
            row["photo_minus_balance_pts"] = brightness - row["removed_pct"]
            row["photo_mass_minus_balance_pts"] = mass - row["removed_pct"]
            if match is None:
                row["flags"] = " | ".join(filter(None, [row["flags"], "NO_PHOTO_RESULT: no matching method/trial in the photo results."]))
    out_path = Path(out) if out else Path(readings_csv).with_name("balance_results.csv")
    write_results_csv([{k: format_cell(v) for k, v in row.items()} for row in rows], out_path)
    return rows, out_path


def markdown_balance(rows: list[dict]) -> str:
    """Paste-ready table of the balance (and the photo comparison when present)."""
    show = lambda v, d=1: "n/a" if isinstance(v, float) and math.isnan(v) else f"{v:.{d}f}"  # noqa: E731
    compare = any("photo_minus_balance_pts" in r for r in rows)
    head = "| Method | Trial | Initial (g) | Remaining (g) | Removed from glass (%) | +/- (pts) | Collected (%) | Scattered (%) |"
    rule = "|---|---|---|---|---|---|---|---|"
    if compare:
        head += " Photo, brightness (%) | Photo minus balance (pts) |"
        rule += "---|---|"
    lines = [head, rule]
    for r in rows:
        line = (f"| {r['method']} | {r['trial']} | {show(r['initial_g'], 2)} | {show(r['remaining_g'], 2)} | {show(r['removed_pct'])} | "
                f"{show(r['removed_error_pts'])} | {show(r['collected_pct'])} | {show(r['scattered_pct'])} |")
        if compare:
            line += f" {show(r['photo_brightness_removed_pct'])} | {show(r['photo_minus_balance_pts'])} |"
        lines.append(line)
    return "\n".join(lines) + "\n"
