"""Command line: `dustlab <command>` or `python -m dustlab <command>`."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

from . import __version__
from .images import DustlabError


def _box(values) -> tuple[int, int, int, int] | None:
    return tuple(int(v) for v in values) if values else None


def _add_session_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", help="session config JSON (roi, ref, threshold, calib, align)")
    p.add_argument("--roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"), help="region to measure")
    p.add_argument("--ref", nargs=4, type=int, metavar=("X", "Y", "W", "H"), help="unchanging gray patch; AFTER is scaled so it matches BEFORE")
    p.add_argument("--threshold", type=float, metavar="N", help="dust threshold 0-254 (default: Otsu on the BEFORE photo)")
    p.add_argument("--calib", help="calibration table from `dustlab calibrate`")
    p.add_argument("--align", action="store_true", help="estimate and undo a camera shift before measuring")


def _session(args, default_config: Path | None = None):
    """Session settings: config file first, command-line options override it."""
    from .batch import Session

    config = Path(args.config) if args.config else default_config
    session = Session.load(config) if config and (args.config or config.is_file()) else Session()
    if args.roi:
        session.roi = _box(args.roi)
    if args.ref:
        session.ref = _box(args.ref)
    if args.threshold is not None:
        session.threshold = args.threshold
    if args.calib:
        session.calib = args.calib
    if args.align:
        session.align = True
    return session


def _print_flags(result) -> None:
    if not result.flags:
        print("No flags raised.")
    for flag in result.flags:
        print(f"FLAG {flag.code}: {flag.message}")


def cmd_measure(args) -> int:
    from .batch import result_row, write_results_csv
    from .calibrate import Calibration
    from .diagnostics import make_diagnostic, summary_lines
    from .measure import measure_files

    session = _session(args)
    calib = Calibration.load(session.calib) if session.calib else None
    m = measure_files(args.before, args.after, roi=session.roi, ref=session.ref, threshold=session.threshold,
                      calib=calib, align=session.align, label=args.label)
    r = m.result
    print("\n".join(summary_lines(r)))
    print("\nThreshold sensitivity sweep:")
    print("  change   threshold   area removed   brightness removed")
    for row in r.sweep:
        print(f"  {row['offset_pct']:+5d}%   {row['threshold']:9.1f}   {row['area_removed_pct']:11.1f}%   {row['brightness_removed_pct']:17.1f}%")
    print()
    _print_flags(r)

    out = Path(args.out) if args.out else Path(args.before).resolve().parent / "dustlab_out"
    diag = make_diagnostic(m.before, m.after, r, out / f"{r.label}_diag.png")
    write_results_csv([result_row("", "", r, diag.name)], out / f"{r.label}_result.csv")
    clean = lambda v: None if isinstance(v, float) and math.isnan(v) else v  # noqa: E731
    record = {k: clean(v) for k, v in r.to_row().items()}
    record["sweep"] = [{k: clean(v) for k, v in row.items()} for row in r.sweep]
    record["flag_messages"] = [asdict(f) for f in r.flags]
    (out / f"{r.label}_result.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"\nDiagnostics image: {diag}\nLook at it: the red overlay must match the visible dust before the number is trusted.")
    return 0


def cmd_batch(args) -> int:
    from .batch import run_batch

    folder = Path(args.folder)
    rows, problems, results = run_batch(folder, _session(args, folder / "session.json"), args.out)
    print(f"{'pair':22s} {'brightness':>10s} {'area':>8s} {'mass':>8s}  flags")
    for row in rows:
        if row["status"] != "ok":
            print(f"{row['label']:22s} {row['status']}")
            continue
        cell = lambda k: f"{float(row[k]):.1f}%" if row.get(k) else "n/a"  # noqa: E731
        print(f"{row['label']:22s} {cell('brightness_removed_pct'):>10s} {cell('area_removed_pct'):>8s} {cell('mass_removed_pct'):>8s}  {row['flags'] or '-'}")
    for problem in problems:
        print(f"PROBLEM {problem}")
    print(f"\nResults: {results}\nDiagnostics images are in the same folder. Check each one before trusting its row.")
    return 1 if any(r["status"] != "ok" for r in rows) else 0


def cmd_calibrate(args) -> int:
    from .calibrate import fit_report, run_calibrate
    from .plots import calibration_plot

    folder = Path(args.folder)
    session = _session(args, folder / "session.json")
    fit, path = run_calibrate(folder, args.masses, roi=session.roi, threshold=session.threshold, out=args.out)
    print(fit_report(fit))
    plot = calibration_plot(fit, Path(args.plot) if args.plot else path.with_suffix(".png"))
    print(f"\nCalibration table: {path}\nPlot: {plot}")
    return 0


def cmd_balance(args) -> int:
    from .balance import markdown_balance, run_balance

    rows, path = run_balance(args.readings, resolution=args.resolution, photo_results=args.photo, out=args.out)
    print(markdown_balance(rows))
    for row in rows:
        if row["flags"]:
            print(f"FLAG {row['method']} t{row['trial']}: {row['flags']}")
    print(f"\nBalance results: {path}")
    return 0


def cmd_summarize(args) -> int:
    from .summarize import run_summarize

    paths = run_summarize(args.results, args.out_dir, args.target)
    print(paths["md"].read_text(encoding="utf-8").replace("±", "+/-"))
    print(f"Table: {paths['md']}\nCSV:   {paths['csv']}\nPlot:  {paths['plot']}")
    return 0


def cmd_synth(args) -> int:
    from .synth import SynthParams, make_pair, write_pair, write_sample_dataset

    if args.sample_dataset:
        print(f"Synthetic sample dataset written to {write_sample_dataset(args.out_dir)}")
        return 0
    params = SynthParams(width=args.width, height=args.height, coverage=args.coverage, brightness=args.brightness,
                         paper=args.paper, remove=args.remove, smear=args.smear, clump=args.clump, drift=args.drift,
                         glare=args.glare, noise=args.noise, shift=tuple(args.shift), jpeg=args.jpeg,
                         texture=args.texture, ref_patch=not args.no_ref_patch, seed=args.seed)
    pair = make_pair(params)
    paths = write_pair(pair, args.out_dir, args.label)
    t = pair.truth
    print(f"Wrote {paths['before'].name}, {paths['after'].name}, {paths['truth'].name} in {args.out_dir}")
    print(f"True mass removed: {t['true_removed_pct']:.2f}%   area {t['true_area_before_pct']:.2f}% -> {t['true_area_after_pct']:.2f}% of ROI")
    print(f"ROI: {' '.join(map(str, t['roi']))}" + (f"   ref: {' '.join(map(str, t['ref']))}" if t["ref"] else ""))
    return 0


def cmd_roi(args) -> int:
    from .batch import Session
    from .roi_gui import pick_boxes

    config = Path(args.config) if args.config else Path(args.photo).resolve().parent / "session.json"
    session = Session.load(config) if config.is_file() else Session()
    roi, ref = pick_boxes(args.photo)
    if roi:
        session.roi = roi
    if ref:
        session.ref = ref
    session.save(config)
    print(f"ROI: {session.roi}\nref: {session.ref}\nSaved to {config}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dustlab", description="Photo-based dust-removal measurement with a mass-balance cross-check.")
    parser.add_argument("--version", action="version", version=f"dustlab {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("measure", help="measure one before/after pair")
    p.add_argument("before")
    p.add_argument("after")
    _add_session_options(p)
    p.add_argument("--label", help="name for this pair (default: from the BEFORE filename)")
    p.add_argument("--out", help="folder for the diagnostics image and result files (default: dustlab_out next to the photo)")
    p.set_defaults(func=cmd_measure)

    p = sub.add_parser("batch", help="measure every <method>_t<trial>_before/after pair in a folder")
    p.add_argument("folder")
    _add_session_options(p)
    p.add_argument("--out", help="output folder (default: <folder>/dustlab_out)")
    p.set_defaults(func=cmd_batch)

    p = sub.add_parser("calibrate", help="build a brightness-to-grams table from photos of known masses")
    p.add_argument("folder", help="folder with the calibration photos")
    p.add_argument("--masses", help="CSV with columns filename,mass_g (default: <folder>/masses.csv)")
    _add_session_options(p)
    p.add_argument("--out", help="where to write calib.csv (default: <folder>/calib.csv)")
    p.add_argument("--plot", help="where to write the calibration plot")
    p.set_defaults(func=cmd_calibrate)

    p = sub.add_parser("balance", help="mass balance from scale readings")
    p.add_argument("readings", help="CSV: method, trial, clean_g, before_g, after_g, tool_before_g, tool_after_g")
    p.add_argument("--resolution", type=float, default=0.01, help="smallest step the scale shows, in grams (default 0.01)")
    p.add_argument("--photo", help="results.csv from `dustlab batch`, to compare photo and balance per trial")
    p.add_argument("--out", help="output CSV (default: balance_results.csv next to the readings)")
    p.set_defaults(func=cmd_balance)

    p = sub.add_parser("summarize", help="mean and SD of percent removed per method, with a paste-ready table")
    p.add_argument("results", help="results.csv from `dustlab batch`")
    p.add_argument("--out-dir", help="where to write summary.csv, summary.md, summary.png")
    p.add_argument("--target", type=float, default=95.0, help="objective in percent, drawn on the plot (default 95)")
    p.set_defaults(func=cmd_summarize)

    p = sub.add_parser("synth", help="generate synthetic test photos with known truth")
    p.add_argument("out_dir")
    p.add_argument("--sample-dataset", action="store_true", help="write a complete synthetic session instead of one pair")
    p.add_argument("--label", default="synth_t1", help="file prefix, e.g. putty_t1")
    p.add_argument("--width", type=int, default=800)
    p.add_argument("--height", type=int, default=600)
    p.add_argument("--coverage", type=float, default=0.04, help="fraction of the ROI covered by dust before")
    p.add_argument("--brightness", type=float, default=220.0, help="pixel level of the dust")
    p.add_argument("--paper", type=float, default=20.0, help="pixel level of the paper")
    p.add_argument("--remove", type=float, default=0.8, help="fraction of dust mass removed")
    p.add_argument("--smear", type=float, default=1.0, help=">1 spreads what is left over this many times the area")
    p.add_argument("--clump", type=float, default=1.0, help=">1 piles what is left into 1/clump of the area")
    p.add_argument("--drift", type=float, default=1.0, help="AFTER brightness multiplier, e.g. 0.9")
    p.add_argument("--glare", type=int, default=0, help="number of glare patches")
    p.add_argument("--noise", type=float, default=2.0, help="camera noise (SD in pixel levels)")
    p.add_argument("--shift", nargs=2, type=int, default=(0, 0), metavar=("DX", "DY"), help="camera nudge in pixels")
    p.add_argument("--jpeg", type=int, metavar="QUALITY", help="save as JPEG at this quality")
    p.add_argument("--texture", type=float, default=0.0, help="graininess of the dust (0 = flat)")
    p.add_argument("--no-ref-patch", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_synth)

    p = sub.add_parser("roi", help="draw the ROI and ref boxes on a photo and save them to the session config")
    p.add_argument("photo")
    p.add_argument("--config", help="session config to update (default: session.json next to the photo)")
    p.set_defaults(func=cmd_roi)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except DustlabError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
