"""Synthetic before/after photos with known truth.

Real photos never come with the true amount of dust attached, so the measure
cannot be checked against them. These images can: each pixel carries a known
dust "density", the picture is rendered from it, and the true mass removed is
written next to the images. Every knob here imitates one way a real photo can
mislead the measure (smearing, clumping, exposure drift, glare, noise, a nudged
camera, JPEG compression).

Rendering model: pixel = paper + gain * density, clipped at 255 like a camera
sensor. That linear response is an assumption of the test images, not a fact
about cornstarch. See METHODS_AND_LIMITATIONS.md.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .images import Box, DustlabError

# The default scene (4% coverage, density 1) is defined to hold this much dust.
NOMINAL_LINE_MASS_G = 0.2
REF_PATCH_LEVEL = 128.0


@dataclass(frozen=True)
class SynthParams:
    """Knobs for one synthetic before/after pair."""

    width: int = 800
    height: int = 600
    coverage: float = 0.04  # fraction of the ROI covered by the dust line BEFORE
    brightness: float = 220.0  # pixel level of dust at density 1
    paper: float = 20.0  # pixel level of clean black paper
    remove: float = 0.8  # fraction of dust mass removed
    smear: float = 1.0  # >1: what is left is spread thinner over this many times the area
    clump: float = 1.0  # >1: what is left is piled into 1/clump of the area
    drift: float = 1.0  # AFTER photo brightness multiplier (0.9 = 10% darker)
    glare: int = 0  # number of glare patches (present in both photos)
    noise: float = 2.0  # camera noise, standard deviation in pixel levels
    shift: tuple[int, int] = (0, 0)  # camera nudge (dx, dy) applied to AFTER
    jpeg: int | None = None  # save as JPEG at this quality instead of PNG
    texture: float = 0.0  # 0 = flat dust, >0 = grainy
    ref_patch: bool = True  # draw the gray reference patch
    seed: int = 0


@dataclass
class SynthPair:
    before: np.ndarray  # uint8, H x W
    after: np.ndarray  # uint8, H x W
    truth: dict


def layout(width: int, height: int) -> dict[str, Box]:
    """Where the reference patch and the ROI sit, scaled to the image size.

    The ROI deliberately excludes the gray patch. A gray patch inside the ROI
    would be brighter than paper and get counted as dust.
    """
    side = max(8, round(0.075 * width))
    margin = max(2, round(0.0125 * width))
    inset = max(1, side // 6)
    patch = (margin, margin, side, side)
    ref = (margin + inset, margin + inset, side - 2 * inset, side - 2 * inset)
    x0 = round(0.1 * width)
    y0 = max(2, round(height / 30))
    roi = (x0, y0, width - x0 - round(0.025 * width), height - 2 * y0)
    return {"patch": patch, "ref": ref, "roi": roi}


def grams_per_density_pixel(width: int, height: int) -> float:
    """Grams represented by one pixel at density 1.

    Scaled with image size so the same physical scene photographed at a
    different resolution still holds the same mass.
    """
    return NOMINAL_LINE_MASS_G / 15680.0 * (800 * 600) / (width * height)


def _band(roi: Box, length: int, thickness: int) -> tuple[slice, slice]:
    """Rows and columns of a horizontal band centred in the ROI."""
    x, y, w, h = roi
    if thickness > h or length > w:
        raise DustlabError("Synthetic dust line does not fit in the ROI; lower coverage or smear.")
    x0 = x + (w - length) // 2
    y0 = y + (h - thickness) // 2
    return slice(y0, y0 + thickness), slice(x0, x0 + length)


def _remove_cells(shape: tuple[int, int], fraction: float, cell: int, rng: np.random.Generator) -> np.ndarray:
    """Mask of pixels that survive when random small patches are lifted off.

    Patches rather than single pixels, because a tool lifts dust in contact
    patches. The patch count is chosen so the removed share is as close as
    possible to the requested fraction.
    """
    rows, cols = shape
    ny, nx = -(-rows // cell), -(-cols // cell)
    cell_id = (np.arange(rows)[:, None] // cell) * nx + (np.arange(cols)[None, :] // cell)
    sizes = np.bincount(cell_id.ravel(), minlength=ny * nx)
    order = rng.permutation(ny * nx)
    removed_px = np.concatenate([[0], np.cumsum(sizes[order])])
    k = int(np.argmin(np.abs(removed_px - fraction * rows * cols)))
    gone = np.zeros(ny * nx, dtype=bool)
    gone[order[:k]] = True
    return ~gone[cell_id]


def _texture(shape: tuple[int, int], amount: float, rng: np.random.Generator) -> np.ndarray:
    if amount <= 0:
        return np.ones(shape)
    return np.clip(1.0 + amount * rng.standard_normal(shape), 0.2, 3.0)


def _glare_layer(shape: tuple[int, int], roi: Box, count: int, rng: np.random.Generator) -> np.ndarray:
    """Brightness floor from glare patches: 255 in the core, fading at the rim."""
    layer = np.zeros(shape)
    if count <= 0:
        return layer
    height, width = shape
    radius = 0.0375 * width
    x, y, w, h = roi
    yy, xx = np.mgrid[0:height, 0:width]
    for _ in range(count):
        cx = rng.uniform(x + radius, x + w - radius)
        cy = rng.uniform(y + radius, y + h - radius)
        dist = np.hypot(xx - cx, yy - cy)
        layer = np.maximum(layer, 255.0 * np.clip((1.6 * radius - dist) / (0.6 * radius), 0.0, 1.0))
    return layer


def _shift(image: np.ndarray, dx: int, dy: int, fill: float) -> np.ndarray:
    """Move the whole scene by (dx, dy) pixels, filling the exposed edge with paper."""
    if dx == 0 and dy == 0:
        return image
    out = np.full_like(image, fill)
    h, w = image.shape
    src = image[max(0, -dy) : h - max(0, dy), max(0, -dx) : w - max(0, dx)]
    out[max(0, dy) : max(0, dy) + src.shape[0], max(0, dx) : max(0, dx) + src.shape[1]] = src
    return out


def _render(density: np.ndarray, p: SynthParams, boxes: dict[str, Box], glare: np.ndarray) -> np.ndarray:
    image = p.paper + (p.brightness - p.paper) * density
    if p.ref_patch:
        x, y, w, h = boxes["patch"]
        image[y : y + h, x : x + w] = REF_PATCH_LEVEL
    return np.maximum(image, glare)


def _to_uint8(image: np.ndarray, noise: float, rng: np.random.Generator) -> np.ndarray:
    if noise > 0:
        image = image + rng.normal(0.0, noise, image.shape)
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def make_pair(p: SynthParams) -> SynthPair:
    """Build one before/after pair and its truth record."""
    if p.smear < 1 or p.clump < 1:
        raise DustlabError("smear and clump factors must be 1 or more.")
    if p.smear > 1 and p.clump > 1:
        raise DustlabError("Use smear or clump, not both, in one synthetic pair.")
    if not 0 <= p.remove <= 1:
        raise DustlabError("remove must be between 0 and 1.")
    if not 0 < p.coverage < 0.5:
        raise DustlabError("coverage must be between 0 and 0.5.")

    rng = np.random.default_rng(p.seed)
    shape = (p.height, p.width)
    boxes = layout(p.width, p.height)
    roi = boxes["roi"]
    roi_px = roi[2] * roi[3]
    length = round(0.8 * roi[2])
    thickness = max(2, round(p.coverage * roi_px / length))

    before_density = np.zeros(shape)
    rows, cols = _band(roi, length, thickness)
    grain = _texture((thickness, length), p.texture, rng)
    before_density[rows, cols] = grain

    after_density = np.zeros(shape)
    if p.smear > 1:
        # What is left becomes a uniform thinner film over a wider band.
        wide = max(thickness + 1, round(thickness * p.smear))
        r2, c2 = _band(roi, length, wide)
        after_density[r2, c2] = (1 - p.remove) * thickness / wide * _texture((wide, length), p.texture, rng)
    else:
        thin = thickness if p.clump == 1 else max(1, round(thickness / p.clump))
        r2, c2 = _band(roi, length, thin)
        keep = _remove_cells((thin, length), p.remove, max(2, round(p.width / 200)), rng)
        pile = grain if p.clump == 1 else _texture((thin, length), p.texture, rng)
        after_density[r2, c2] = keep * pile * thickness / thin

    glare = _glare_layer(shape, roi, p.glare, rng)
    before_img = _render(before_density, p, boxes, glare)
    after_img = _render(after_density, p, boxes, glare)
    after_img = _shift(after_img, p.shift[0], p.shift[1], p.paper) * p.drift
    clipped = float(np.mean(np.maximum(before_img, after_img) > 255.0) * 100)

    before = _to_uint8(before_img, p.noise, rng)
    after = _to_uint8(after_img, p.noise, rng)

    grams = grams_per_density_pixel(p.width, p.height)
    mass_before, mass_after = float(before_density.sum()), float(after_density.sum())
    truth = {
        "synthetic": True,
        "params": asdict(p),
        "roi": list(roi),
        "ref": list(boxes["ref"]) if p.ref_patch else None,
        "true_removed_pct": 100.0 * (mass_before - mass_after) / mass_before,
        "true_mass_before_g": mass_before * grams,
        "true_mass_after_g": mass_after * grams,
        "true_area_before_pct": 100.0 * float(np.count_nonzero(before_density)) / roi_px,
        "true_area_after_pct": 100.0 * float(np.count_nonzero(after_density)) / roi_px,
        "clipped_pixels_pct": clipped,
    }
    return SynthPair(before=before, after=after, truth=truth)


def make_calibration_photo(mass_g: float, p: SynthParams, seed: int) -> np.ndarray:
    """A photo of a known mass sprinkled over the whole ROI.

    More dust covers more of the paper (random grains) and each covered pixel
    holds the density needed for the total to equal mass_g.
    """
    rng = np.random.default_rng(seed)
    shape = (p.height, p.width)
    boxes = layout(p.width, p.height)
    x, y, w, h = boxes["roi"]
    density = np.zeros(shape)
    if mass_g > 0:
        covered = rng.random((h, w)) < min(0.9, 1.0 - np.exp(-mass_g / 3.0))
        n = max(1, int(covered.sum()))
        density[y : y + h, x : x + w] = covered * (mass_g / (grams_per_density_pixel(p.width, p.height) * n))
    return _to_uint8(_render(density, p, boxes, np.zeros(shape)), p.noise, rng)


def save_image(array: np.ndarray, path: Path, jpeg_quality: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(array, mode="L")
    if jpeg_quality is None:
        img.save(path)
    else:
        img.save(path, quality=int(jpeg_quality))


def write_pair(pair: SynthPair, out_dir: str | Path, label: str) -> dict[str, Path]:
    """Save `<label>_before`, `<label>_after` and `<label>_truth.json`."""
    out = Path(out_dir)
    quality = pair.truth["params"]["jpeg"]
    ext = "png" if quality is None else "jpg"
    paths = {
        "before": out / f"{label}_before.{ext}",
        "after": out / f"{label}_after.{ext}",
        "truth": out / f"{label}_truth.json",
    }
    save_image(pair.before, paths["before"], quality)
    save_image(pair.after, paths["after"], quality)
    paths["truth"].write_text(json.dumps(pair.truth, indent=2), encoding="utf-8")
    return paths


# Sample dataset: (method, trial, remove, smear, clump). The numbers are made up
# to exercise the pipeline. They say nothing about real putty or lint rollers.
SAMPLE_TRIALS = [
    ("baseline", 1, 0.03, 1.0, 1.0),
    ("baseline", 2, 0.05, 1.0, 1.0),
    ("baseline", 3, 0.02, 1.0, 1.0),
    ("putty", 1, 0.90, 1.0, 1.0),
    ("putty", 2, 0.60, 2.0, 1.0),
    ("putty", 3, 0.93, 1.0, 1.0),
    ("roller", 1, 0.78, 1.0, 1.0),
    ("roller", 2, 0.72, 1.0, 1.5),
    ("roller", 3, 0.81, 1.0, 1.0),
]
SAMPLE_CAL_MASSES = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0]


def write_sample_dataset(out_dir: str | Path, width: int = 400, height: int = 300) -> Path:
    """Write a complete fake session: trials, calibration photos, scale readings."""
    out = Path(out_dir)
    base = SynthParams(width=width, height=height, brightness=150.0)
    boxes = layout(width, height)
    balance_rows = []
    for i, (method, trial, remove, smear, clump) in enumerate(SAMPLE_TRIALS):
        params = SynthParams(**{**asdict(base), "remove": remove, "smear": smear, "clump": clump, "seed": 100 + i})
        pair = make_pair(params)
        write_pair(pair, out, f"{method}_t{trial}")
        balance_rows.append(_fake_scale_row(method, trial, pair.truth))

    cal = out / "calib"
    cal.mkdir(parents=True, exist_ok=True)
    with open(cal / "masses.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["filename", "mass_g"])
        for i, mass in enumerate(SAMPLE_CAL_MASSES):
            for rep in (1, 2, 3):
                name = f"cal_{mass:g}g_r{rep}.png"
                save_image(make_calibration_photo(mass, base, seed=500 + 10 * i + rep), cal / name)
                writer.writerow([name, f"{mass:g}"])

    with open(out / "balance.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(balance_rows[0]))
        writer.writeheader()
        writer.writerows(balance_rows)

    session = {"roi": list(boxes["roi"]), "ref": list(boxes["ref"]), "threshold": None, "calib": None, "align": False}
    (out / "session.json").write_text(json.dumps(session, indent=2), encoding="utf-8")
    (out / "README.md").write_text(_SAMPLE_README, encoding="utf-8")
    return out


def _fake_scale_row(method: str, trial: int, truth: dict) -> dict[str, str]:
    """Scale readings (rounded to 0.01 g) consistent with the synthetic truth."""
    clean = 412.37
    initial, remaining = truth["true_mass_before_g"], truth["true_mass_after_g"]
    row = {
        "method": method,
        "trial": str(trial),
        "clean_g": f"{clean:.2f}",
        "before_g": f"{clean + initial:.2f}",
        "after_g": f"{clean + remaining:.2f}",
        "tool_before_g": "",
        "tool_after_g": "",
    }
    if method != "baseline":
        tool = 25.0 if method == "putty" else 61.4
        row["tool_before_g"] = f"{tool:.2f}"
        row["tool_after_g"] = f"{tool + 0.9 * (initial - remaining):.2f}"
    return row


_SAMPLE_README = """# Sample dataset (SYNTHETIC)

Every file in this folder was generated by `dustlab synth --sample-dataset`.
None of it is a real photo or a real scale reading. The removal percentages were
typed into the generator; they say nothing about how well putty or a lint roller
actually works. Use this folder only to try the commands.

- `<method>_t<trial>_before.png` / `_after.png`: synthetic photo pairs.
- `<method>_t<trial>_truth.json`: the true mass removed for that pair.
- `session.json`: ROI and reference-patch boxes for `dustlab batch`.
- `calib/`: synthetic calibration photos and `masses.csv`.
- `balance.csv`: synthetic scale readings for `dustlab balance`.

`putty_t2` is a deliberate smear case and `roller_t2` a deliberate clump case,
so the flags can be seen in the output.
"""
