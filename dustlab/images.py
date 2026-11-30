"""Loading photos and checking boxes.

Photos are only ever opened read-only. Nothing in dustlab writes to an input
file, so the original photos stay usable as evidence.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

Box = tuple[int, int, int, int]  # x, y, width, height in pixels

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp")
JPEG_EXTENSIONS = (".jpg", ".jpeg")

# EXIF tags that reveal an exposure change between two photos.
_EXIF_IFD = 0x8769
_EXPOSURE_TAGS = {33434: "exposure_time_s", 34855: "iso", 33437: "f_number", 0xA403: "white_balance"}


class DustlabError(Exception):
    """A problem the user can fix (wrong file, box off the photo, bad CSV)."""


def to_gray(img: Image.Image) -> np.ndarray:
    """Convert a PIL image to a float64 grayscale array on a 0 to 255 scale.

    Colour is reduced with fixed luminance weights (0.299 R + 0.587 G + 0.114 B)
    computed in floating point, so the web page and the Python tool turn the
    same pixels into the same numbers.
    """
    if img.mode in ("I;16", "I;16B", "I;16L", "I"):
        return np.asarray(img, dtype=np.float64) / 257.0
    if img.mode == "F":
        return np.asarray(img, dtype=np.float64)
    if img.mode == "L":
        return np.asarray(img, dtype=np.float64)
    rgb = np.asarray(img.convert("RGB"), dtype=np.float64)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def load_gray(path: str | Path) -> np.ndarray:
    """Read a photo as grayscale, honouring the phone's rotation tag.

    The rotation tag is applied so that ROI coordinates match what an image
    viewer (and the web page) shows.
    """
    p = Path(path)
    if not p.is_file():
        raise DustlabError(f"Photo not found: {p}")
    try:
        with Image.open(p) as img:
            return to_gray(ImageOps.exif_transpose(img))
    except DustlabError:
        raise
    except Exception as exc:  # Pillow raises many types for unreadable files
        raise DustlabError(f"Could not read {p} as an image: {exc}") from exc


def read_exposure(path: str | Path) -> dict[str, float]:
    """Return exposure settings stored in the photo, if the camera recorded any.

    Used to warn when shutter time or ISO changed between BEFORE and AFTER,
    which means auto-exposure was not locked.
    """
    out: dict[str, float] = {}
    try:
        with Image.open(path) as img:
            ifd = img.getexif().get_ifd(_EXIF_IFD)
    except Exception:
        return out
    for tag, name in _EXPOSURE_TAGS.items():
        if tag in ifd:
            try:
                value = ifd[tag]
                if isinstance(value, tuple):
                    value = value[0]
                out[name] = float(value)
            except (TypeError, ValueError, ZeroDivisionError):
                continue
    return out


def file_sha256(path: str | Path) -> str:
    """Hash a file so a results row can prove which calibration it used."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_box(box: Box | None, shape: tuple[int, int], name: str) -> Box | None:
    """Validate a box against the photo size and return it as plain ints.

    A box that hangs off the photo is an error rather than something to clip
    quietly: a clipped ROI would change the measured area without anyone
    noticing.
    """
    if box is None:
        return None
    if len(box) != 4:
        raise DustlabError(f"{name} box needs four numbers: X Y W H.")
    x, y, w, h = (int(v) for v in box)
    height, width = shape
    if w <= 0 or h <= 0:
        raise DustlabError(f"{name} box must have positive width and height, got W={w} H={h}.")
    if x < 0 or y < 0 or x + w > width or y + h > height:
        raise DustlabError(
            f"{name} box (x={x}, y={y}, w={w}, h={h}) is outside the photo, "
            f"which is {width} x {height} pixels."
        )
    return (x, y, w, h)


def crop(gray: np.ndarray, box: Box | None) -> np.ndarray:
    """Return the part of the photo inside the box (the whole photo if None)."""
    if box is None:
        return gray
    x, y, w, h = box
    return gray[y : y + h, x : x + w]


def is_jpeg(path: str | Path) -> bool:
    return Path(path).suffix.lower() in JPEG_EXTENSIONS
