"""The web page must give the same answer as the Python tool.

docs/dustlab-core.js is a port of dustlab/measure.py. These tests feed the
same pixels to both and compare numbers and flags. Skipped if Node.js is not
installed.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from dustlab.images import DustlabError
from dustlab.measure import measure_arrays

from conftest import synth

NODE = shutil.which("node")
SCRIPT = Path(__file__).with_name("js_parity.mjs")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js not installed")

COMPARED = ["area_before_pct", "area_after_pct", "area_removed_pct", "amount_before", "amount_after",
            "brightness_removed_pct", "paper_before", "paper_after", "near_white_before_pct", "near_white_after_pct",
            "sweep_area_span", "sweep_brightness_span", "hidden_film_points", "outside_roi_growth_pct", "threshold", "ref_scale"]


def run_js(tmp_path, before: np.ndarray, after: np.ndarray, **settings) -> dict:
    before.astype(np.uint8).tofile(tmp_path / "before.raw")
    after.astype(np.uint8).tofile(tmp_path / "after.raw")
    params = {"before": str(tmp_path / "before.raw"), "after": str(tmp_path / "after.raw"),
              "width": before.shape[1], "height": before.shape[0],
              "after_width": after.shape[1], "after_height": after.shape[0],
              "roi": settings.get("roi"), "ref": settings.get("ref"), "threshold": settings.get("threshold")}
    (tmp_path / "params.json").write_text(json.dumps(params))
    done = subprocess.run([NODE, str(SCRIPT), str(tmp_path / "params.json")], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def roi_of(pair):
    return tuple(pair.truth["roi"])


def inner_roi(pair):
    x, y, w, h = pair.truth["roi"]
    return (x, y + h // 3, w, h // 3)


CASES = {
    "plain": (dict(remove=0.797), lambda p: dict(roi=roi_of(p))),
    "smear": (dict(remove=0.5, smear=2.0), lambda p: dict(roi=roi_of(p))),
    "clump": (dict(remove=0.3, clump=2.0, brightness=110.0), lambda p: dict(roi=roi_of(p))),
    "drift_no_ref": (dict(remove=0.797, drift=0.9), lambda p: dict(roi=roi_of(p))),
    "drift_with_ref": (dict(remove=0.797, drift=0.9), lambda p: dict(roi=roi_of(p), ref=tuple(p.truth["ref"]))),
    "glare": (dict(remove=0.797, glare=2), lambda p: dict(roi=roi_of(p))),
    "grainy": (dict(remove=0.6, texture=0.25, brightness=160.0, seed=5), lambda p: dict(roi=roi_of(p))),
    "thin_film_manual_threshold": (dict(remove=0.5, smear=2.0), lambda p: dict(roi=roi_of(p), threshold=120)),
    "low_dust": (dict(coverage=0.0008), lambda p: dict(roi=roi_of(p))),
    "whole_photo_ref_inside_roi": (dict(remove=0.5), lambda p: dict(ref=tuple(p.truth["ref"]))),
    "inner_roi": (dict(remove=0.797), lambda p: dict(roi=inner_roi(p), ref=tuple(p.truth["ref"]))),
}


@pytest.mark.parametrize("name", CASES)
def test_web_and_python_agree(tmp_path, name):
    knobs, make_settings = CASES[name]
    pair = synth(**knobs)
    settings = make_settings(pair)
    py = measure_arrays(pair.before.astype(np.float64), pair.after.astype(np.float64), **settings)
    js = run_js(tmp_path, pair.before, pair.after, **settings)
    row = py.to_row()
    for key in COMPARED:
        expected, got = row[key], js[key]
        if isinstance(expected, float) and math.isnan(expected):
            assert got is None, key
        else:
            # The page stores pixels as 32-bit floats, Python as 64-bit.
            assert got == pytest.approx(expected, abs=0.01, rel=1e-4), key
    assert js["flags"] == row["flags"]
    assert js["threshold_source"] == row["threshold_source"]
    for (js_area, js_bright), py_row in zip(js["sweep"], py.sweep):
        assert js_area == pytest.approx(py_row["area_removed_pct"], abs=0.01)
        assert js_bright == pytest.approx(py_row["brightness_removed_pct"], abs=0.01)


def test_web_and_python_reject_the_same_inputs(tmp_path):
    pair = synth()
    before, after = pair.before, pair.after
    cases = [
        (before, after[:-10], {}, "different sizes"),
        (before, after, {"roi": (700, 0, 200, 100)}, "outside the photo"),
        (before, after, {"ref": (0, 0, 0, 10)}, "positive width"),
        (before, after, {"threshold": 300}, "threshold"),
    ]
    for b, a, settings, phrase in cases:
        with pytest.raises(DustlabError, match=phrase):
            measure_arrays(b.astype(np.float64), a.astype(np.float64), **settings)
        assert phrase in run_js(tmp_path, b, a, **settings)["error"]
