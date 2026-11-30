"""Optional registration of the AFTER photo onto the BEFORE photo.

The measures themselves do not compare pixel against pixel, so a nudge of a few
pixels changes little. Alignment matters because the ROI and ref boxes are
fixed in the frame: if the camera moved, the boxes no longer cover the same
paper. `--align` estimates the shift, undoes it, and the caller warns when the
shift is large.

Only translation is estimated. A rotated or re-zoomed camera is not corrected.
"""

from __future__ import annotations

import numpy as np

try:  # OpenCV is optional; without it a numpy phase correlation is used
    import cv2
except ImportError:  # pragma: no cover - depends on the environment
    cv2 = None

ECC_MAX_SIDE = 1000  # ECC runs on a reduced copy; plenty for a translation


def phase_shift(before: np.ndarray, after: np.ndarray) -> tuple[int, int]:
    """Whole-pixel shift (dx, dy) of the AFTER scene relative to BEFORE.

    Phase correlation: it uses edges that exist in both photos (tape marks,
    the gray card, what is left of the dust line), so it still works when most
    of the dust has gone.
    """
    fa = np.fft.rfft2(after - after.mean())
    fb = np.fft.rfft2(before - before.mean())
    cross = fa * np.conj(fb)
    cross /= np.abs(cross) + 1e-9
    corr = np.fft.irfft2(cross, s=before.shape)
    py, px = np.unravel_index(int(np.argmax(corr)), corr.shape)
    h, w = before.shape
    return (int(px) if px <= w // 2 else int(px) - w, int(py) if py <= h // 2 else int(py) - h)


def ecc_shift(before: np.ndarray, after: np.ndarray, start: tuple[int, int]) -> tuple[float, float] | None:
    """Sub-pixel shift by OpenCV's ECC method, started from the phase estimate.

    Returns None if OpenCV is missing or ECC does not converge.
    """
    if cv2 is None:
        return None
    h, w = before.shape
    scale = min(1.0, ECC_MAX_SIDE / max(h, w))
    size = (max(8, round(w * scale)), max(8, round(h * scale)))
    small_b = cv2.resize(before.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    small_a = cv2.resize(after.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    warp = np.array([[1, 0, start[0] * scale], [0, 1, start[1] * scale]], dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    try:
        _, warp = cv2.findTransformECC(small_b, small_a, warp, cv2.MOTION_TRANSLATION, criteria, None, 5)
    except cv2.error:
        return None
    return float(warp[0, 2]) / scale, float(warp[1, 2]) / scale


def apply_shift(after: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Return AFTER moved back by (dx, dy) so it lines up with BEFORE.

    Exposed edges are filled with the median level (paper), never with wrapped
    pixels from the other side of the photo.
    """
    fill = float(np.median(after))
    if cv2 is not None and (dx != round(dx) or dy != round(dy)):
        warp = np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float64)
        return cv2.warpAffine(
            after.astype(np.float64), warp, (after.shape[1], after.shape[0]),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=fill,
        )
    ix, iy = int(round(dx)), int(round(dy))
    out = np.full_like(after, fill, dtype=np.float64)
    h, w = after.shape
    src = after[max(0, iy) : h + min(0, iy), max(0, ix) : w + min(0, ix)]
    out[max(0, -iy) : max(0, -iy) + src.shape[0], max(0, -ix) : max(0, -ix) + src.shape[1]] = src
    return out


def align_after(before: np.ndarray, after: np.ndarray, use_ecc: bool = True) -> tuple[np.ndarray, float, float, str]:
    """Estimate the camera shift and return (aligned AFTER, dx, dy, method)."""
    px, py = phase_shift(before, after)
    refined = ecc_shift(before, after, (px, py)) if use_ecc else None
    # ECC can wander on a nearly featureless photo; keep it only if it stays
    # near the phase-correlation answer.
    if refined is not None and abs(refined[0] - px) <= 2 and abs(refined[1] - py) <= 2:
        return apply_shift(after, refined[0], refined[1]), refined[0], refined[1], "ecc"
    return apply_shift(after, px, py), float(px), float(py), "phase"
