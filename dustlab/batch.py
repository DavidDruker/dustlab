"""Batch processing: every before/after pair in a folder, one session config.

Files are paired by name: `<method>_t<trial>_before.<ext>` and
`<method>_t<trial>_after.<ext>`. One session config (ROI, ref, threshold,
calibration) is applied to every pair, because numbers measured with different
settings cannot be compared across methods.
"""

from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from .calibrate import Calibration
from .diagnostics import make_diagnostic
from .images import IMAGE_EXTENSIONS, Box, DustlabError
from .measure import PairResult, measure_files

PAIR_RE = re.compile(r"^(?P<method>.+)_t(?P<trial>\d+)_(?P<which>before|after)$", re.IGNORECASE)


@dataclass
class Session:
    """Settings shared by every pair in a session."""

    roi: Box | None = None
    ref: Box | None = None
    threshold: float | None = None
    calib: str | None = None
    align: bool = False

    @classmethod
    def load(cls, path: str | Path) -> "Session":
        p = Path(path)
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise DustlabError(f"Session config not found: {p}") from exc
        except json.JSONDecodeError as exc:
            raise DustlabError(f"Session config {p} is not valid JSON: {exc}") from exc
        unknown = set(data) - {"roi", "ref", "threshold", "calib", "align"}
        if unknown:
            raise DustlabError(f"Unknown keys in {p}: {sorted(unknown)}")
        calib = data.get("calib")
        if calib and not Path(calib).is_absolute():
            calib = str(p.parent / calib)  # paths in the config are relative to the config
        return cls(
            roi=tuple(data["roi"]) if data.get("roi") else None,
            ref=tuple(data["ref"]) if data.get("ref") else None,
            threshold=data.get("threshold"),
            calib=calib,
            align=bool(data.get("align", False)),
        )

    def save(self, path: str | Path) -> None:
        data = {"roi": list(self.roi) if self.roi else None, "ref": list(self.ref) if self.ref else None,
                "threshold": self.threshold, "calib": self.calib, "align": self.align}
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")


@dataclass
class Pair:
    method: str
    trial: int
    before: Path
    after: Path

    @property
    def label(self) -> str:
        return f"{self.method}_t{self.trial}"


def find_pairs(folder: str | Path) -> tuple[list[Pair], list[str]]:
    """Match before/after files by name. Returns (pairs, problems)."""
    folder = Path(folder)
    if not folder.is_dir():
        raise DustlabError(f"Folder not found: {folder}")
    found: dict[tuple[str, int], dict[str, Path]] = {}
    problems: list[str] = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        match = PAIR_RE.match(path.stem)
        if not match:
            if not path.stem.endswith("_diag"):
                problems.append(f"{path.name}: name does not match <method>_t<trial>_before/after, skipped.")
            continue
        key = (match["method"], int(match["trial"]))
        which = match["which"].lower()
        if which in found.setdefault(key, {}):
            problems.append(f"{path.name}: a second '{which}' photo for {key[0]}_t{key[1]}, skipped.")
            continue
        found[key][which] = path
    pairs = []
    for (method, trial), files in sorted(found.items()):
        if "before" in files and "after" in files:
            pairs.append(Pair(method, trial, files["before"], files["after"]))
        else:
            missing = "after" if "before" in files else "before"
            problems.append(f"{method}_t{trial}: no '{missing}' photo, pair skipped.")
    return pairs, problems


def format_cell(value) -> str:
    """CSV cell: fixed decimals for numbers, blank for missing."""
    if value is None:
        return ""
    if isinstance(value, float):
        return "" if math.isnan(value) else f"{value:.4f}"
    return str(value)


def result_row(pair_method: str, trial: int | str, result: PairResult, diagnostics: str = "") -> dict[str, str]:
    row = {"method": pair_method, "trial": str(trial)}
    row.update({k: format_cell(v) for k, v in result.to_row().items()})
    row["flag_messages"] = " | ".join(f.message for f in result.flags)
    row["diagnostics"] = diagnostics
    row["status"] = "ok"
    return row


def write_results_csv(rows: list[dict[str, str]], path: Path) -> None:
    fields: list[str] = []
    for row in rows:
        fields += [k for k in row if k not in fields]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)


def run_batch(folder: str | Path, session: Session, out_dir: str | Path | None = None) -> tuple[list[dict[str, str]], list[str], Path]:
    """Measure every pair. Returns (rows, problems, path to results.csv).

    A pair that fails is kept in the table with its error in the status
    column. A missing row would look like the trial never happened.
    """
    folder = Path(folder)
    out = Path(out_dir) if out_dir else folder / "dustlab_out"
    pairs, problems = find_pairs(folder)
    if not pairs:
        raise DustlabError(f"No before/after pairs found in {folder}. Expected names like putty_t1_before.png and putty_t1_after.png.")
    calib = Calibration.load(session.calib) if session.calib else None
    rows = []
    for pair in pairs:
        try:
            m = measure_files(pair.before, pair.after, roi=session.roi, ref=session.ref, threshold=session.threshold,
                              calib=calib, align=session.align, label=pair.label)
            diag = make_diagnostic(m.before, m.after, m.result, out / f"{pair.label}_diag.png")
            rows.append(result_row(pair.method, pair.trial, m.result, diag.name))
        except DustlabError as exc:
            problems.append(f"{pair.label}: {exc}")
            rows.append({"method": pair.method, "trial": str(pair.trial), "label": pair.label,
                         "before_file": pair.before.name, "after_file": pair.after.name, "status": f"error: {exc}"})
    results = out / "results.csv"
    write_results_csv(rows, results)
    return rows, problems, results
