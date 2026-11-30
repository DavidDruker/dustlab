"""Diagnostics image: what the tool counted as dust, drawn over the photos.

A number from an image is only as good as the mask behind it. The team's rule
is that nobody trusts a percent-removed figure until a human has looked at this
image and confirmed the red overlay matches the visible dust.
"""

from __future__ import annotations

import math
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .images import Box, DustlabError
from .measure import PairResult

PANEL_MAX_WIDTH = 900
ROI_COLOUR = (60, 220, 90)
REF_COLOUR = (60, 200, 255)


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # older Pillow
        return ImageFont.load_default()


def overlay(gray: np.ndarray, roi: Box | None, threshold: float) -> np.ndarray:
    """RGB copy of the photo with dust pixels inside the ROI painted red."""
    base = np.clip(gray, 0, 255)
    rgb = np.stack([base, base, base], axis=-1)
    mask = np.zeros(gray.shape, dtype=bool)
    x, y, w, h = roi if roi is not None else (0, 0, gray.shape[1], gray.shape[0])
    mask[y : y + h, x : x + w] = gray[y : y + h, x : x + w] > threshold
    rgb[mask] = np.stack([np.full(mask.sum(), 255.0), 0.35 * base[mask], 0.35 * base[mask]], axis=-1)
    return rgb.astype(np.uint8)


def _panel(gray: np.ndarray, result: PairResult, title: str, scale: float) -> Image.Image:
    img = Image.fromarray(overlay(gray, result.roi, result.threshold), mode="RGB")
    if scale < 1:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    draw = ImageDraw.Draw(img)
    width = max(2, round(img.width / 300))
    for box, colour, name in ((result.roi, ROI_COLOUR, "ROI"), (result.ref, REF_COLOUR, "ref")):
        if box is None:
            continue
        x, y, w, h = (v * scale for v in box)
        draw.rectangle([x, y, x + w - 1, y + h - 1], outline=colour, width=width)
        draw.text((x + 4, y + 2), name, fill=colour, font=_font(14))
    draw.text((8, img.height - 26), title, fill=(255, 255, 255), font=_font(18), stroke_width=2, stroke_fill=(0, 0, 0))
    return img


def _fmt(value: float, suffix: str = "%") -> str:
    return "n/a" if value is None or math.isnan(value) else f"{value:.1f}{suffix}"


def summary_lines(result: PairResult) -> list[str]:
    """The numbers printed on the diagnostics image (and by the CLI)."""
    b, a = result.before, result.after
    lines = [
        f"{result.label}   ({result.before_file} -> {result.after_file})",
        f"PERCENT REMOVED   brightness {_fmt(result.brightness_removed_pct)}   area {_fmt(result.area_removed_pct)}   "
        f"calibrated mass {_fmt(result.mass_removed_pct)}",
        f"area of ROI {b.area_pct:.2f}% -> {a.area_pct:.2f}%   brightness amount {b.amount:.0f} -> {a.amount:.0f}   "
        f"paper level {b.paper_level:.1f} -> {a.paper_level:.1f}",
    ]
    if not math.isnan(result.mass_before_g):
        lines.append(f"calibrated mass {result.mass_before_g:.3f} g -> {result.mass_after_g:.3f} g")
    lines.append(
        f"threshold {result.threshold:g} ({result.threshold_source})   ref scale {result.ref_scale:.3f}   "
        f"sweep +/-20%: brightness moves {_fmt(result.sweep_brightness_span, ' pts')}, area moves {_fmt(result.sweep_area_span, ' pts')}"
    )
    if result.align_method:
        lines.append(f"aligned by {result.align_method}: dx={result.shift_dx:.1f} dy={result.shift_dy:.1f} px")
    return lines


def make_diagnostic(before: np.ndarray, after: np.ndarray, result: PairResult, path: str | Path) -> Path:
    """Write the side-by-side diagnostics image and return its path.

    `after` is the aligned AFTER photo before reference scaling; the scaling
    recorded in the result is applied here so the picture shows exactly the
    pixels that were measured.
    """
    out = Path(path)
    if out.name in (result.before_file, result.after_file):
        raise DustlabError("Refusing to write diagnostics over an input photo.")
    scale = min(1.0, PANEL_MAX_WIDTH / before.shape[1])
    left = _panel(before, result, "BEFORE", scale)
    right = _panel(after * result.ref_scale, result, "AFTER" + (" (ref-scaled)" if result.ref else ""), scale)

    font = _font(16)
    wrap = max(40, (left.width * 2 + 10) // 9)
    lines = summary_lines(result)
    if result.flags:
        for flag in result.flags:
            lines += textwrap.wrap(f"FLAG {flag.code}: {flag.message}", wrap, subsequent_indent="      ")
    else:
        lines.append("No flags raised.")
    lines.append(f"dustlab {result.version}  {result.timestamp}  red = counted as dust; confirm it matches the visible dust.")

    line_height = 22
    footer = line_height * len(lines) + 16
    canvas = Image.new("RGB", (left.width * 2 + 10, left.height + footer), (18, 18, 18))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (left.width + 10, 0))
    draw = ImageDraw.Draw(canvas)
    for i, line in enumerate(lines):
        colour = (255, 190, 80) if line.lstrip().startswith("FLAG") or line.startswith("      ") else (235, 235, 235)
        draw.text((10, left.height + 8 + i * line_height), line, fill=colour, font=font)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    return out
