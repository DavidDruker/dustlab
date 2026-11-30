"""Plots. Drawn with matplotlib's object API so no display is needed."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

BAR = "#4c78a8"
DOT = "#1b1b1b"
TARGET = "#c0392b"


def summary_plot(stats: list[dict], path: Path, target: float = 95.0) -> Path:
    """Bar chart of percent removed per method: bar = mean, whisker = SD, dots = trials.

    The individual trials are drawn because with three trials the mean and SD
    alone hide how the points are actually spread.
    """
    panels = [("brightness_removed_pct", "Brightness measure"), ("area_removed_pct", "Area measure")]
    fig = Figure(figsize=(10, 4.6), dpi=130)
    FigureCanvasAgg(fig)
    for index, (key, title) in enumerate(panels, start=1):
        ax = fig.add_subplot(1, 2, index)
        mine = [s for s in stats if s["measure"] == key]
        for x, s in enumerate(mine):
            if s["n"] == 0:
                continue
            ax.bar(x, s["mean"], width=0.6, color=BAR, alpha=0.75, zorder=2)
            if not math.isnan(s["sd"]):
                ax.errorbar(x, s["mean"], yerr=s["sd"], color=DOT, capsize=6, linewidth=1.4, zorder=3)
            jitter = np.linspace(-0.12, 0.12, s["n"]) if s["n"] > 1 else [0.0]
            ax.scatter(x + np.asarray(jitter), s["values"], color=DOT, s=22, zorder=4)
        ax.axhline(target, color=TARGET, linestyle="--", linewidth=1.2, zorder=1)
        ax.text(len(mine) - 0.55, target, f"target {target:g}%", color=TARGET, va="bottom", ha="right", fontsize=8)
        ax.axhline(0, color="#888888", linewidth=0.8)
        ax.set_xticks(range(len(mine)))
        ax.set_xticklabels([f"{s['method']}\n(n={s['n']})" for s in mine])
        ax.set_ylabel("Dust removed (%)")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3, zorder=0)
    fig.suptitle("Percent of dust removed per method (bar = mean, whisker = SD, dots = trials)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    return path


def calibration_plot(fit, path: Path) -> Path:
    """Brightness amount against known mass, with the fitted curve and usable range."""
    fig = Figure(figsize=(7, 4.6), dpi=130)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(1, 1, 1)
    ax.axvspan(0, fit.usable_max_g, color="#2ecc71", alpha=0.08, label="usable range")
    ax.scatter([p.mass_g for p in fit.points], [p.amount for p in fit.points], color=DOT, s=18, zorder=3, label="photos")
    ax.plot([lv["mass_g"] for lv in fit.levels], [lv["fitted_amount"] for lv in fit.levels], color="#999999",
            linestyle=":", zorder=2, label="monotonic fit (all levels)")
    ax.plot([m for _, m in fit.table], [a for a, _ in fit.table], color=BAR, marker="o", zorder=4, label="calibration table")
    ax.set_xlabel("Known mass (g)")
    ax.set_ylabel("Brightness amount (white-pixel equivalents)")
    ax.set_title(f"Calibration: usable {fit.usable_min_g:g} to {fit.usable_max_g:g} g, replicate RMSE {fit.rmse_g:.3f} g")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    return path
