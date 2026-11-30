"""Calibration: turning brightness amount into grams.

Area and brightness are not grams. A calibration table built from photos of
known masses, taken under the exact trial setup, lets the tool report mass.
It is valid only for the same camera, lighting, paper, ROI and exposure.

The curve must be monotonic (more dust can never mean less mass), so the level
means are passed through isotonic regression and then joined by straight lines.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from . import __version__
from .images import Box, DustlabError, check_box, crop, file_sha256, load_gray
from .measure import GLARE_PCT, LOW_CONTRAST_LEVELS, otsu_threshold, region_stats

SATURATION_SLOPE_FRACTION = 0.25  # slope below this share of the steepest part = saturated


@dataclass
class Calibration:
    """A monotonic amount -> grams table."""

    amount: np.ndarray
    mass_g: np.ndarray
    path: Path | None = None
    sha256: str = ""
    meta: dict[str, str] = field(default_factory=dict)

    @property
    def max_amount(self) -> float:
        return float(self.amount[-1])

    def to_mass(self, amount: float) -> float:
        """Grams for a brightness amount, by straight-line interpolation.

        Values above the table are clamped to its last entry; the caller flags
        that, because beyond the table the tool knows nothing.
        """
        if math.isnan(amount):
            return math.nan
        return float(np.interp(max(0.0, amount), self.amount, self.mass_g))

    @classmethod
    def load(cls, path: str | Path) -> "Calibration":
        p = Path(path)
        if not p.is_file():
            raise DustlabError(f"Calibration file not found: {p}")
        meta: dict[str, str] = {}
        rows: list[str] = []
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.startswith("#"):
                for part in line.lstrip("# ").split(";"):
                    if "=" in part:
                        key, value = part.split("=", 1)
                        meta[key.strip()] = value.strip()
            elif line.strip():
                rows.append(line)
        try:
            table = [(float(r["amount"]), float(r["mass_g"])) for r in csv.DictReader(rows)]
        except (KeyError, ValueError, TypeError) as exc:
            raise DustlabError(f"{p} must have numeric columns 'amount' and 'mass_g'.") from exc
        if len(table) < 2:
            raise DustlabError(f"{p} needs at least two rows to interpolate.")
        amount, mass = np.array([t[0] for t in table]), np.array([t[1] for t in table])
        if np.any(np.diff(amount) <= 0) or np.any(np.diff(mass) < 0):
            raise DustlabError(f"{p} is not monotonic: amount must strictly increase and mass must not decrease.")
        return cls(amount=amount, mass_g=mass, path=p, sha256=file_sha256(p), meta=meta)


@dataclass
class CalPoint:
    """One calibration photo."""

    filename: str
    mass_g: float
    amount: float
    near_white_pct: float
    predicted_g: float = math.nan


@dataclass
class CalibrationFit:
    levels: list[dict]  # per known mass: n, mean amount, sd, fitted amount, usable
    table: list[tuple[float, float]]  # (amount, mass_g), strictly increasing
    points: list[CalPoint]
    usable_min_g: float
    usable_max_g: float
    rmse_g: float
    max_abs_g: float
    worst_relative_pct: float
    loo_rmse_g: float
    warnings: list[str]


def pava(values: list[float], weights: list[float]) -> list[float]:
    """Isotonic regression (pool adjacent violators): closest non-decreasing sequence."""
    blocks: list[list[float]] = []
    for value, weight in zip(values, weights):
        blocks.append([value, weight, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            v2, w2, c2 = blocks.pop()
            v1, w1, c1 = blocks.pop()
            blocks.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2, c1 + c2])
    out: list[float] = []
    for value, _, count in blocks:
        out += [value] * int(count)
    return out


def _interp(table: list[tuple[float, float]], amount: float) -> float:
    return float(np.interp(amount, [t[0] for t in table], [t[1] for t in table]))


def fit_calibration(points: list[CalPoint]) -> CalibrationFit:
    """Fit the monotonic curve and work out where it can be trusted."""
    if not points:
        raise DustlabError("No calibration photos to fit.")
    warnings: list[str] = []
    masses = sorted({p.mass_g for p in points})
    if len([m for m in masses if m > 0]) < 2:
        raise DustlabError("Calibration needs at least two different non-zero masses.")
    if len([m for m in masses if m > 0]) < 6:
        warnings.append("Fewer than 6 mass levels: the curve between levels is a guess. The protocol asks for 6 or more.")

    levels = []
    for mass in masses:
        amounts = [p.amount for p in points if p.mass_g == mass]
        levels.append({
            "mass_g": mass,
            "n": len(amounts),
            "mean_amount": float(np.mean(amounts)),
            "sd_amount": float(np.std(amounts, ddof=1)) if len(amounts) > 1 else math.nan,
            "near_white_pct": max(p.near_white_pct for p in points if p.mass_g == mass),
        })
        if mass > 0 and len(amounts) < 3:
            warnings.append(f"{mass:g} g has {len(amounts)} photo(s); the protocol asks for 3 replicates.")
    if masses[0] > 0:
        # No dust must read as no mass. Anchoring at the origin stops the curve
        # from inventing mass for a clean photo.
        levels.insert(0, {"mass_g": 0.0, "n": 1, "mean_amount": 0.0, "sd_amount": math.nan, "near_white_pct": 0.0, "anchor": True})

    fitted = pava([lv["mean_amount"] for lv in levels], [lv["n"] for lv in levels])
    for lv, value in zip(levels, fitted):
        lv["fitted_amount"] = value

    # Where does the curve stop being useful? Thick layers stop getting
    # brighter (slope collapses) or clip to white (near-white pixels).
    slopes = [(levels[i + 1]["fitted_amount"] - levels[i]["fitted_amount"]) / (levels[i + 1]["mass_g"] - levels[i]["mass_g"])
              for i in range(len(levels) - 1)]
    # Saturation is a flat top: the curve goes flat and never recovers. A flat
    # spot in the middle that recovers is noise, handled further down.
    still_rising = [i for i, s in enumerate(slopes) if s >= SATURATION_SLOPE_FRACTION * max(slopes)]
    last_usable = still_rising[-1] + 1
    if last_usable < len(levels) - 1:
        warnings.append(
            f"Saturation: above {levels[last_usable]['mass_g']:g} g the brightness grows at less than "
            f"{SATURATION_SLOPE_FRACTION:.0%} of its steepest rate. Thick layers stop getting brighter, so the curve is cut there."
        )
    for i, lv in enumerate(levels[: last_usable + 1]):
        if lv["near_white_pct"] > GLARE_PCT:
            last_usable = max(0, i - 1)
            warnings.append(f"Saturation: photos of {lv['mass_g']:g} g have {lv['near_white_pct']:.1f}% near-white (clipped) pixels. The curve is cut below that mass.")
            break

    table: list[tuple[float, float]] = []
    for i, lv in enumerate(levels):
        lv["usable"] = i <= last_usable
        if not lv["usable"]:
            continue
        if table and lv["fitted_amount"] <= table[-1][0]:
            lv["usable"] = False
            warnings.append(f"{lv['mass_g']:g} g is not brighter than {table[-1][1]:g} g, so the photos cannot tell them apart. It is left out of the table.")
            continue
        table.append((lv["fitted_amount"], lv["mass_g"]))
    if len(table) < 2:
        raise DustlabError("Calibration failed: fewer than two distinguishable mass levels. " + " ".join(warnings))

    usable_masses = {lv["mass_g"] for lv in levels if lv["usable"]}
    errors, relative = [], []
    for p in points:
        if p.mass_g in usable_masses:
            p.predicted_g = _interp(table, p.amount)
            errors.append(p.predicted_g - p.mass_g)
            if p.mass_g > 0:
                relative.append(abs(errors[-1]) / p.mass_g * 100.0)
    loo = [_interp(table[:j] + table[j + 1 :], table[j][0]) - table[j][1] for j in range(1, len(table) - 1)]
    nonzero = [m for _, m in table if m > 0]
    return CalibrationFit(
        levels=levels,
        table=table,
        points=points,
        usable_min_g=min(nonzero),
        usable_max_g=max(nonzero),
        rmse_g=float(np.sqrt(np.mean(np.square(errors)))) if errors else math.nan,
        max_abs_g=float(np.max(np.abs(errors))) if errors else math.nan,
        worst_relative_pct=max(relative) if relative else math.nan,
        loo_rmse_g=float(np.sqrt(np.mean(np.square(loo)))) if loo else math.nan,
        warnings=warnings,
    )


def photo_amount(path: Path, roi: Box | None, threshold: float | None) -> tuple[float, float]:
    """Brightness amount and near-white share of one calibration photo."""
    gray = load_gray(path)
    region = crop(gray, check_box(roi, gray.shape, "ROI"))
    t = threshold if threshold is not None else otsu_threshold(region)[0]
    stats = region_stats(region, t)
    # On a nearly clean photo Otsu splits the paper noise in two and calls half
    # of it dust. If the "dust" is not clearly brighter than paper, it is noise.
    if stats.dust_pixels == 0 or not (stats.dust_mean - stats.paper_level) >= LOW_CONTRAST_LEVELS:
        return 0.0, stats.near_white_pct
    return stats.amount, stats.near_white_pct


def read_masses(masses_csv: Path) -> list[tuple[str, float]]:
    if not masses_csv.is_file():
        raise DustlabError(f"masses file not found: {masses_csv}")
    with open(masses_csv, newline="", encoding="utf-8-sig") as fh:
        try:
            rows = [(r["filename"].strip(), float(r["mass_g"])) for r in csv.DictReader(fh)]
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            raise DustlabError(f"{masses_csv} must have columns 'filename' and 'mass_g' (numbers in grams).") from exc
    if any(m < 0 for _, m in rows):
        raise DustlabError("Masses cannot be negative.")
    return rows


def run_calibrate(folder: str | Path, masses_csv: str | Path | None = None, *, roi: Box | None = None,
                  threshold: float | None = None, out: str | Path | None = None) -> tuple[CalibrationFit, Path]:
    """Measure every calibration photo, fit the curve, and write calib.csv."""
    folder = Path(folder)
    masses_path = Path(masses_csv) if masses_csv else folder / "masses.csv"
    points = []
    for filename, mass in read_masses(masses_path):
        amount, near_white = photo_amount(folder / filename, roi, threshold)
        points.append(CalPoint(filename=filename, mass_g=mass, amount=amount, near_white_pct=near_white))
    fit = fit_calibration(points)

    out_path = Path(out) if out else folder / "calib.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    roi_text = "full" if roi is None else " ".join(str(v) for v in roi)
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        fh.write(f"# dustlab calibration; version={__version__}; created={datetime.now().astimezone().isoformat(timespec='seconds')}\n")
        fh.write(f"# roi={roi_text}; threshold={'otsu per photo' if threshold is None else threshold}\n")
        fh.write(f"# usable_min_g={fit.usable_min_g:g}; usable_max_g={fit.usable_max_g:g}; rmse_g={fit.rmse_g:.4f}\n")
        fh.write("# Valid only for the same camera, lighting, paper, ROI size and exposure.\n")
        writer = csv.writer(fh)
        writer.writerow(["amount", "mass_g"])
        for amount, mass in fit.table:
            writer.writerow([f"{amount:.3f}", f"{mass:g}"])
    return fit, out_path


def fit_report(fit: CalibrationFit) -> str:
    """Plain-text fit quality report printed by `dustlab calibrate`."""
    lines = ["mass_g   n   mean_amount   sd_amount   in_table"]
    for lv in fit.levels:
        sd = "     n/a" if math.isnan(lv["sd_amount"]) else f"{lv['sd_amount']:8.1f}"
        note = "  (origin anchor)" if lv.get("anchor") else ""
        lines.append(f"{lv['mass_g']:6g}  {lv['n']:2d}  {lv['mean_amount']:12.1f}   {sd}   {'yes' if lv['usable'] else 'NO'}{note}")
    lines += [
        "",
        f"Usable range: {fit.usable_min_g:g} g to {fit.usable_max_g:g} g. Outside it the table says nothing.",
        f"Replicate scatter about the curve: RMSE {fit.rmse_g:.4f} g, worst {fit.max_abs_g:.4f} g, worst relative {fit.worst_relative_pct:.1f}%.",
        "  (The curve passes through each level's mean, so this measures replicate scatter, not accuracy.)",
        f"Leave-one-level-out RMSE: {fit.loo_rmse_g:.4f} g (how wrong straight-line interpolation is between levels).",
    ]
    lines += [f"WARNING: {w}" for w in fit.warnings]
    return "\n".join(lines)
