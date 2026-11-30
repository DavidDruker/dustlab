"""Interactive step: draw the ROI and the reference patch on a photo.

Opens the photo in a matplotlib window. Drag a box, then close the window (or
press Enter) to accept it. The first window asks for the ROI, the second for
the gray reference patch (close it without dragging to skip the patch).

This module needs a display and is not covered by the automated tests.
"""

from __future__ import annotations

from pathlib import Path

from .images import Box, DustlabError, load_gray


def _clip_box(x0: float, y0: float, x1: float, y1: float, shape: tuple[int, int]) -> Box | None:
    """Turn two dragged corners into a box that lies inside the photo."""
    height, width = shape
    left, right = sorted((max(0, round(x0)), min(width, round(x1))))
    top, bottom = sorted((max(0, round(y0)), min(height, round(y1))))
    if right - left < 2 or bottom - top < 2:
        return None
    return (left, top, right - left, bottom - top)


def _pick(gray, title: str, colour: str) -> Box | None:
    import matplotlib.pyplot as plt
    from matplotlib.widgets import RectangleSelector

    corners: list[float] = []

    def on_select(press, release) -> None:
        corners[:] = [press.xdata, press.ydata, release.xdata, release.ydata]

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.imshow(gray, cmap="gray", vmin=0, vmax=255)
    ax.set_title(title)
    selector = RectangleSelector(ax, on_select, useblit=True, interactive=True,
                                 props={"edgecolor": colour, "facecolor": "none", "linewidth": 2})
    fig.canvas.mpl_connect("key_press_event", lambda event: plt.close(fig) if event.key == "enter" else None)
    plt.show()
    del selector
    return _clip_box(*corners, gray.shape) if corners else None


def pick_boxes(photo: str | Path) -> tuple[Box | None, Box | None]:
    """Ask the user to draw the ROI and then the ref patch. Returns (roi, ref)."""
    gray = load_gray(photo)
    try:
        roi = _pick(gray, "Drag the ROI (inside the tape marks, NOT including the gray patch). Enter or close to accept.", "lime")
        ref = _pick(gray, "Drag a box INSIDE the gray reference patch. Close without dragging to skip.", "cyan")
    except Exception as exc:  # no display, missing GUI backend
        raise DustlabError(f"Could not open an interactive window ({exc}). Type the boxes with --roi X Y W H and --ref X Y W H instead.") from exc
    return roi, ref
