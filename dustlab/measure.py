"""Core measurement: how much dust is in a BEFORE photo and an AFTER photo.

Counting white pixels alone is not enough. Smeared dust covers more pixels
while the amount of dust drops, and piled-up dust covers fewer pixels while the
amount stays. So three measures are reported side by side (area, brightness
amount, calibrated mass) and the tool raises a flag when they disagree instead
of hiding it.

The web page in docs/ runs a line-for-line port of this file
(docs/dustlab-core.js); tests/test_js_parity.py checks they agree.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from . import __version__
from .images import Box, DustlabError, check_box, crop, is_jpeg, load_gray, read_exposure

if TYPE_CHECKING:
    from .calibrate import Calibration

NEAR_WHITE_LEVEL = 250.0  # pixels this bright carry no usable brightness information
SWEEP_OFFSETS = (-20, -10, 0, 10, 20)  # threshold changes tried, in percent

# Flag limits. Percentages are percentage points unless stated.
DISAGREE_POINTS = 10.0  # area vs brightness disagreement that means smear or clump
GLARE_PCT = 1.0  # near-white share of the measured region
LOW_DUST_AREA_PCT = 0.5  # BEFORE dust area below this is too little to trust
LOW_CONTRAST_LEVELS = 10.0  # dust this close to paper level is too faint to trust
DRIFT_PCT = 5.0  # paper-level change between photos
HIDDEN_FILM_POINTS = 5.0  # faint dust under the threshold, as points of percent removed
SWEEP_POINTS = 5.0  # movement of percent removed across the threshold sweep
SCATTER_PCT = 10.0  # growth of white area outside the ROI, relative to BEFORE dust
REF_SCALE_PCT = 10.0  # reference-patch correction large enough to mention


@dataclass(frozen=True)
class Flag:
    """One thing a human should look at before trusting the number."""

    code: str
    message: str


@dataclass(frozen=True)
class RegionStats:
    """Dust statistics for one photo's ROI at one threshold."""

    n_pixels: int
    dust_pixels: int
    area_pct: float  # measure 1: share of ROI pixels brighter than the threshold
    paper_level: float  # mean of the pixels NOT counted as dust
    dust_mean: float
    amount: float  # measure 2: brightness amount, in fully-white-pixel equivalents
    near_white_pct: float


@dataclass
class PairResult:
    """Everything measured for one before/after pair, plus how it was measured."""

    label: str
    before_file: str
    after_file: str
    image_width: int
    image_height: int
    roi: Box | None
    ref: Box | None
    ref_scale: float
    threshold: float
    threshold_source: str
    before: RegionStats
    after: RegionStats
    area_removed_pct: float
    brightness_removed_pct: float
    mass_before_g: float
    mass_after_g: float
    mass_removed_pct: float
    sweep: list[dict]
    sweep_area_span: float
    sweep_brightness_span: float
    hidden_film_points: float
    outside_roi_growth_pct: float
    shift_dx: float
    shift_dy: float
    align_method: str
    calib_file: str
    calib_sha256: str
    version: str
    timestamp: str
    flags: list[Flag] = field(default_factory=list)

    def to_row(self) -> dict:
        """Flat record for results.csv: numbers plus the settings that produced them."""
        box = lambda b: "" if b is None else " ".join(str(v) for v in b)  # noqa: E731
        return {
            "label": self.label,
            "before_file": self.before_file,
            "after_file": self.after_file,
            "area_before_pct": self.before.area_pct,
            "area_after_pct": self.after.area_pct,
            "area_removed_pct": self.area_removed_pct,
            "amount_before": self.before.amount,
            "amount_after": self.after.amount,
            "brightness_removed_pct": self.brightness_removed_pct,
            "mass_before_g": self.mass_before_g,
            "mass_after_g": self.mass_after_g,
            "mass_removed_pct": self.mass_removed_pct,
            "paper_before": self.before.paper_level,
            "paper_after": self.after.paper_level,
            "near_white_before_pct": self.before.near_white_pct,
            "near_white_after_pct": self.after.near_white_pct,
            "sweep_area_span": self.sweep_area_span,
            "sweep_brightness_span": self.sweep_brightness_span,
            "hidden_film_points": self.hidden_film_points,
            "outside_roi_growth_pct": self.outside_roi_growth_pct,
            "flags": ";".join(f.code for f in self.flags),
            "threshold": self.threshold,
            "threshold_source": self.threshold_source,
            "roi": box(self.roi),
            "ref": box(self.ref),
            "ref_scale": self.ref_scale,
            "shift_dx": self.shift_dx,
            "shift_dy": self.shift_dy,
            "align_method": self.align_method,
            "image_size": f"{self.image_width}x{self.image_height}",
            "calib_file": self.calib_file,
            "calib_sha256": self.calib_sha256,
            "version": self.version,
            "timestamp": self.timestamp,
        }


@dataclass
class MeasuredPair:
    """A result together with the pixel data the diagnostics image needs."""

    result: PairResult
    before: np.ndarray
    after: np.ndarray  # aligned if --align was used; NOT yet scaled by ref_scale


# --- building blocks ---------------------------------------------------------


def histogram(gray: np.ndarray) -> np.ndarray:
    """Counts of pixels at each whole level 0..255."""
    levels = np.clip(np.rint(gray), 0, 255).astype(np.int64)
    return np.bincount(levels.ravel(), minlength=256)


def otsu_threshold(gray: np.ndarray) -> tuple[int, str]:
    """Pick the dust/paper threshold by Otsu's method. Dust is `pixel > threshold`.

    Otsu chooses the level that best splits the histogram into two groups
    (largest between-group variance). It is found on the BEFORE photo and
    reused on AFTER, so both photos are judged by the same rule.

    When the paper and dust levels are completely separated, every level in the
    empty gap splits the histogram equally well, so Otsu has no single answer.
    In that case the threshold is the lowest level that is still 20% above the
    brightest paper pixel (capped at the middle of the gap). Low, because a
    thin smeared film is only slightly brighter than paper and must still be
    counted. 20% clear, because a threshold sitting on the edge of the paper
    noise would make the result jump around in the sensitivity sweep.

    Returns (threshold, source) where source is "otsu", "otsu-gap" or "flat".
    """
    hist = histogram(gray)
    total = float(hist.sum())
    weighted = float(np.dot(np.arange(256, dtype=np.float64), hist))
    best, first, last = -1.0, 0, 0
    c0, s0 = 0.0, 0.0
    for t in range(256):
        c0 += float(hist[t])
        s0 += t * float(hist[t])
        if c0 == 0.0 or c0 == total:
            continue
        c1 = total - c0
        diff = s0 / c0 - (weighted - s0) / c1
        variance = c0 * c1 * diff * diff
        if variance > best:
            best, first, last = variance, t, t
        elif variance == best and t == last + 1:
            last = t
    if best < 0:
        return int(np.flatnonzero(hist)[0]), "flat"  # one level only: nothing is dust
    if last == first:
        return first, "otsu"
    clear_of_noise = (first * 5 + 3) // 4  # smallest t with 0.8 * t >= first
    return max(first, min(clear_of_noise, (first + last) // 2)), "otsu-gap"


def region_stats(gray: np.ndarray, threshold: float) -> RegionStats:
    """Area and brightness amount of the dust in one region.

    Brightness amount = sum over DUST pixels of (pixel - paper level) / 255.
    Only dust pixels are summed. Paper pixels are not exactly at the paper
    level (sensor noise), and there are far more of them than dust pixels, so
    summing every pixel lets paper noise swamp the dust signal. The first
    prototype did that and reported 63% removed when the truth was 80%.
    """
    dust = gray > threshold
    n = int(gray.size)
    k = int(dust.sum())
    paper = float(gray[~dust].mean()) if k < n else math.nan
    dust_sum = float(gray[dust].sum()) if k else 0.0
    amount = (dust_sum - k * paper) / 255.0 if k else 0.0
    return RegionStats(
        n_pixels=n,
        dust_pixels=k,
        area_pct=100.0 * k / n,
        paper_level=paper,
        dust_mean=dust_sum / k if k else math.nan,
        amount=amount,
        near_white_pct=100.0 * float((gray >= NEAR_WHITE_LEVEL).sum()) / n,
    )


def percent_removed(before: float, after: float) -> float:
    """100 * (before - after) / before, or NaN when there was nothing before."""
    if not before > 0 or math.isnan(after):
        return math.nan
    return 100.0 * (before - after) / before


def threshold_sweep(before_roi: np.ndarray, after_roi: np.ndarray, threshold: float) -> list[dict]:
    """Re-measure with the threshold moved from -20% to +20%.

    If percent removed barely moves, the answer does not depend on the exact
    threshold. If it moves a lot, the threshold is cutting through faint dust
    and the single number should not be trusted.
    """
    rows = []
    for offset in SWEEP_OFFSETS:
        t = threshold * (1.0 + offset / 100.0)
        b, a = region_stats(before_roi, t), region_stats(after_roi, t)
        rows.append(
            {
                "offset_pct": offset,
                "threshold": t,
                "area_removed_pct": percent_removed(b.area_pct, a.area_pct),
                "brightness_removed_pct": percent_removed(b.amount, a.amount),
            }
        )
    return rows


def _span(rows: list[dict], key: str) -> float:
    values = [r[key] for r in rows if not math.isnan(r[key])]
    return max(values) - min(values) if values else math.nan


def hidden_film(gray: np.ndarray, threshold: float) -> float:
    """Brightness amount of faint pixels that are NOT counted as dust.

    A thin film left by smearing can be brighter than paper yet below the
    threshold, so it silently counts as "removed". This adds up everything
    below the threshold that is clearly above the paper noise (more than 3
    noise widths above the median paper level). Median and spread come from the
    histogram so one photo's faint film cannot hide itself by shifting the mean.
    """
    hist = histogram(gray[gray <= threshold])
    n = int(hist.sum())
    if n == 0:
        return 0.0
    median = _hist_quantile(hist, n)
    levels = np.arange(256)
    spread = np.zeros(256, dtype=np.int64)
    np.add.at(spread, np.abs(levels - median), hist)
    sigma = max(0.5, 1.4826 * _hist_quantile(spread, n))
    faint = levels > median + 3.0 * sigma
    return float(np.dot(levels[faint] - median, hist[faint])) / 255.0


def _hist_quantile(hist: np.ndarray, n: int) -> int:
    """Median level of a histogram (lowest level reaching half the count)."""
    return int(np.searchsorted(np.cumsum(hist), (n + 1) // 2))


def _boxes_overlap(a: Box, b: Box) -> bool:
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


def _outside_growth(before: np.ndarray, after: np.ndarray, roi: Box | None, ref: Box | None, t: float, dust_px: int):
    """White area that appeared outside the ROI, as % of the BEFORE dust area.

    Dust pushed out of the ROI disappears from the measurement and would be
    counted as cleaned. This is the only way the tool can notice that.
    """
    if roi is None or roi[2] * roi[3] == before.size or dust_px == 0:
        return math.nan, 0
    outside = np.ones(before.shape, dtype=bool)
    for box in (roi, ref):
        if box is not None:
            x, y, w, h = box
            outside[y : y + h, x : x + w] = False
    grown = int(((after > t) & outside).sum()) - int(((before > t) & outside).sum())
    return 100.0 * grown / dust_px, grown


# --- the pair measurement ----------------------------------------------------


def measure_arrays(
    before: np.ndarray,
    after: np.ndarray,
    *,
    roi: Box | None = None,
    ref: Box | None = None,
    threshold: float | None = None,
    calib: "Calibration | None" = None,
    label: str = "",
    before_file: str = "",
    after_file: str = "",
    shift: tuple[float, float, str] | None = None,
    extra_flags: list[Flag] | None = None,
) -> PairResult:
    """Measure one before/after pair given as grayscale arrays (0 to 255)."""
    if before.shape != after.shape:
        raise DustlabError(
            f"BEFORE and AFTER photos are different sizes ({before.shape[1]}x{before.shape[0]} vs "
            f"{after.shape[1]}x{after.shape[0]}). They must come from the same camera position and "
            "settings; a different size usually means a crop, a zoom or a different camera mode."
        )
    roi = check_box(roi, before.shape, "ROI")
    ref = check_box(ref, before.shape, "ref")
    if threshold is not None and not 0 <= threshold < 255:
        raise DustlabError(f"threshold must be between 0 and 254, got {threshold}.")
    flags: list[Flag] = list(extra_flags or [])
    if roi is None:
        flags.append(Flag("WHOLE_PHOTO", "No ROI is set, so the whole photo is measured. Tape, table edges, glare and the gray card all count as dust. Mark the test area."))

    # Reference patch: an unchanging gray area. If it looks darker in AFTER, the
    # whole AFTER photo is darker (exposure or lighting changed), so AFTER is
    # rescaled until the patch matches BEFORE.
    ref_scale = 1.0
    if ref is not None:
        ref_before, ref_after = float(crop(before, ref).mean()), float(crop(after, ref).mean())
        if ref_after < 1.0 or ref_before < 1.0:
            raise DustlabError("The ref box is black in one photo; pick an unchanging mid-gray area.")
        ref_scale = ref_before / ref_after
        after = after * ref_scale
        if max(ref_before, ref_after) >= 245.0:
            flags.append(Flag("REF_SATURATED", "The ref patch is nearly white (clipped), so the exposure correction is unreliable. Use a mid-gray patch."))
        if abs(ref_scale - 1.0) * 100.0 > REF_SCALE_PCT:
            flags.append(Flag("REF_SCALE_LARGE", f"AFTER was rescaled by {ref_scale:.3f} to match the ref patch. Exposure or lighting changed by more than {REF_SCALE_PCT:.0f}% between photos; lock them."))
        if _boxes_overlap(ref, roi or (0, 0, before.shape[1], before.shape[0])):
            flags.append(Flag("REF_INSIDE_ROI", "The ref patch overlaps the ROI, so the patch itself is being counted as dust. Draw the ROI so it excludes the patch."))

    before_roi, after_roi = crop(before, roi), crop(after, roi)
    if threshold is None:
        threshold, source = otsu_threshold(before_roi)
    else:
        source = "manual"
    b, a = region_stats(before_roi, threshold), region_stats(after_roi, threshold)
    area_removed = percent_removed(b.area_pct, a.area_pct)
    brightness_removed = percent_removed(b.amount, a.amount)

    sweep = threshold_sweep(before_roi, after_roi, threshold)
    area_span, brightness_span = _span(sweep, "area_removed_pct"), _span(sweep, "brightness_removed_pct")
    film = math.nan
    if b.amount > 0:
        film = 100.0 * (hidden_film(after_roi, threshold) - hidden_film(before_roi, threshold)) / b.amount
    outside_pct, outside_px = _outside_growth(before, after, roi, ref, threshold, b.dust_pixels)

    mass_b = mass_a = mass_removed = math.nan
    if calib is not None:
        mass_b, mass_a = calib.to_mass(b.amount), calib.to_mass(a.amount)
        mass_removed = percent_removed(mass_b, mass_a)
        roi_text = "full" if roi is None else " ".join(str(v) for v in roi)
        if calib.meta.get("roi") not in (None, roi_text):
            flags.append(Flag("CALIB_SETUP_MISMATCH", f"The calibration was made with ROI '{calib.meta['roi']}' but this pair uses '{roi_text}'. Grams are only valid for the setup the calibration was photographed in."))
        if max(b.amount, a.amount) > calib.max_amount:
            flags.append(Flag("ABOVE_CALIB_RANGE", f"Brightness amount {max(b.amount, a.amount):.0f} is above the calibrated range (max {calib.max_amount:.0f}). Grams are clamped to the top of the table and are a lower bound."))

    flags += _judge(b, a, area_removed, brightness_removed, brightness_span, film, outside_pct, outside_px, ref is not None)
    if shift is not None and math.hypot(shift[0], shift[1]) > max(5.0, 0.01 * max(before.shape)):
        flags.append(Flag("SHIFT_LARGE", f"The camera moved about {math.hypot(shift[0], shift[1]):.0f} px between photos (dx={shift[0]:.1f}, dy={shift[1]:.1f}). Check that the ROI and ref boxes still cover the right places."))

    return PairResult(
        label=label,
        before_file=before_file,
        after_file=after_file,
        image_width=before.shape[1],
        image_height=before.shape[0],
        roi=roi,
        ref=ref,
        ref_scale=ref_scale,
        threshold=float(threshold),
        threshold_source=source,
        before=b,
        after=a,
        area_removed_pct=area_removed,
        brightness_removed_pct=brightness_removed,
        mass_before_g=mass_b,
        mass_after_g=mass_a,
        mass_removed_pct=mass_removed,
        sweep=sweep,
        sweep_area_span=area_span,
        sweep_brightness_span=brightness_span,
        hidden_film_points=film,
        outside_roi_growth_pct=outside_pct,
        shift_dx=shift[0] if shift else math.nan,
        shift_dy=shift[1] if shift else math.nan,
        align_method=shift[2] if shift else "",
        calib_file=str(calib.path) if calib is not None and calib.path else "",
        calib_sha256=calib.sha256 if calib is not None else "",
        version=__version__,
        timestamp=datetime.now().astimezone().isoformat(timespec="seconds"),
        flags=flags,
    )


def _judge(b: RegionStats, a: RegionStats, area_removed: float, brightness_removed: float, sweep_span: float,
           film: float, outside_pct: float, outside_px: int, has_ref: bool) -> list[Flag]:
    """Turn the numbers into plain-language warnings."""
    flags: list[Flag] = []
    contrast = b.dust_mean - b.paper_level
    if b.dust_pixels == 0 or b.area_pct < LOW_DUST_AREA_PCT or not contrast >= LOW_CONTRAST_LEVELS:
        flags.append(Flag("LOW_DUST_BEFORE", f"Very little dust found in the BEFORE photo (area {b.area_pct:.2f}% of the ROI, {0.0 if math.isnan(contrast) else contrast:.0f} levels above paper). Percent removed is a ratio of small numbers and is not reliable. Check the ROI and the photo order."))
    if math.isnan(b.paper_level) or math.isnan(a.paper_level):
        flags.append(Flag("NO_PAPER", "Every pixel in the ROI was counted as dust, so the paper level is unknown. Include some clean paper in the ROI or raise the threshold."))
    if not math.isnan(area_removed) and not math.isnan(brightness_removed):
        if brightness_removed - area_removed > DISAGREE_POINTS:
            flags.append(Flag("SMEAR", f"Brightness says {brightness_removed:.1f}% removed but area says {area_removed:.1f}%. The dust that is left covers more paper than its amount explains: probable smearing. Trust brightness over area, and check the diagnostics image."))
        if area_removed - brightness_removed > DISAGREE_POINTS:
            flags.append(Flag("CLUMP", f"Area says {area_removed:.1f}% removed but brightness says {brightness_removed:.1f}%. The dust that is left is piled into fewer pixels: probable clumping. Brightness can still under-count thick piles."))
    if a.area_pct > b.area_pct:
        flags.append(Flag("AREA_INCREASED", f"More white area after ({a.area_pct:.2f}%) than before ({b.area_pct:.2f}%). Smearing, glare, or the photos are swapped."))
    if brightness_removed < -5.0:
        flags.append(Flag("NEGATIVE_REMOVAL", "The AFTER photo holds more dust brightness than BEFORE. Check the photo order, glare and exposure."))
    if max(b.near_white_pct, a.near_white_pct) > GLARE_PCT:
        flags.append(Flag("GLARE", f"Near-white pixels: {b.near_white_pct:.2f}% before, {a.near_white_pct:.2f}% after (limit {GLARE_PCT:.0f}%). Glare is counted as dust, and clipped pixels hide how thick the dust is. Fix the lighting or exposure and retake."))
    if not math.isnan(b.paper_level) and not math.isnan(a.paper_level) and b.paper_level > 0:
        change = 100.0 * (a.paper_level / b.paper_level - 1.0)
        if abs(change) > DRIFT_PCT:
            cause = "even after the ref correction: a shadow, or a faint film below the threshold" if has_ref else "exposure or lighting changed, a shadow fell on the paper, or a faint film sits below the threshold. Add a gray patch and use --ref"
            flags.append(Flag("EXPOSURE_DRIFT", f"The paper level changed by {change:+.1f}% between photos ({b.paper_level:.1f} to {a.paper_level:.1f}): {cause}."))
    if not math.isnan(film) and film > HIDDEN_FILM_POINTS:
        flags.append(Flag("THIN_FILM", f"Faint dust below the threshold in AFTER is worth about {film:.0f} points of percent removed, so the reported number is probably too high. Lower the threshold and compare the sweep."))
    if not math.isnan(sweep_span) and sweep_span > SWEEP_POINTS:
        flags.append(Flag("SWEEP_UNSTABLE", f"Percent removed (brightness) moves {sweep_span:.1f} points when the threshold changes by +/-20%. The result depends on the threshold choice; report the range, not one number."))
    if not math.isnan(outside_pct) and outside_pct > SCATTER_PCT and outside_px > 50:
        flags.append(Flag("SCATTER_OUTSIDE_ROI", f"White area outside the ROI grew by {outside_px} px ({outside_pct:.0f}% of the BEFORE dust area). Dust pushed out of the ROI is being counted as removed."))
    return flags


def measure_files(
    before_path: str | Path,
    after_path: str | Path,
    *,
    roi: Box | None = None,
    ref: Box | None = None,
    threshold: float | None = None,
    calib: "Calibration | None" = None,
    align: bool = False,
    label: str | None = None,
) -> MeasuredPair:
    """Measure a pair of photo files. The files are read, never written."""
    before, after = load_gray(before_path), load_gray(after_path)
    flags: list[Flag] = []
    if is_jpeg(before_path) or is_jpeg(after_path):
        flags.append(Flag("JPEG_INPUT", "JPEG compression adds faint speckle around dust edges. Prefer PNG or RAW."))
    exp_b, exp_a = read_exposure(before_path), read_exposure(after_path)
    changed = [k for k in exp_b if k in exp_a and not math.isclose(exp_b[k], exp_a[k], rel_tol=0.01)]
    if changed:
        detail = ", ".join(f"{k} {exp_b[k]:g} -> {exp_a[k]:g}" for k in changed)
        flags.append(Flag("EXIF_EXPOSURE_CHANGED", f"The camera settings recorded in the photos differ ({detail}). Auto-exposure was not locked."))

    shift = None
    if align:
        if before.shape != after.shape:
            raise DustlabError("Cannot align photos of different sizes.")
        from .align import align_after

        after, dx, dy, method = align_after(before, after)
        shift = (dx, dy, method)
    result = measure_arrays(
        before,
        after,
        roi=roi,
        ref=ref,
        threshold=threshold,
        calib=calib,
        label=label if label is not None else Path(before_path).stem.removesuffix("_before"),
        before_file=Path(before_path).name,
        after_file=Path(after_path).name,
        shift=shift,
        extra_flags=flags,
    )
    return MeasuredPair(result=result, before=before, after=after)
