"""Alignment, file-level measurement and the diagnostics image."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
from PIL import Image

from dustlab import align
from dustlab.diagnostics import make_diagnostic, overlay
from dustlab.images import DustlabError
from dustlab.measure import measure_files
from dustlab.synth import write_pair

from conftest import as_float, codes, synth


@pytest.mark.parametrize("use_ecc", [False, True])
def test_shift_is_estimated_and_undone(use_ecc):
    if use_ecc and align.cv2 is None:
        pytest.skip("OpenCV not installed")
    pair = synth(remove=0.797, shift=(7, -4))
    before, after = as_float(pair)
    aligned, dx, dy, method = align.align_after(before, after, use_ecc=use_ecc)
    assert (dx, dy) == pytest.approx((7, -4), abs=1.0)
    assert method == ("ecc" if use_ecc else "phase")
    still = synth(remove=0.797).after.astype(float)
    assert np.abs(aligned[20:-20, 20:-20] - still[20:-20, 20:-20]).mean() < 6  # only noise differs


def test_no_shift_reports_zero():
    before, after = as_float(synth(remove=0.5))
    _, dx, dy, _ = align.align_after(before, after)
    assert (dx, dy) == pytest.approx((0, 0), abs=0.5)


def test_measure_files_with_align_flags_a_large_shift(tmp_path):
    paths = write_pair(synth(remove=0.797, shift=(25, 12)), tmp_path, "putty_t1")
    truth_roi = tuple(synth().truth["roi"])
    m = measure_files(paths["before"], paths["after"], roi=truth_roi, align=True)
    assert "SHIFT_LARGE" in codes(m.result)
    assert m.result.shift_dx == pytest.approx(25, abs=1) and m.result.shift_dy == pytest.approx(12, abs=1)
    assert m.result.label == "putty_t1"
    small = write_pair(synth(remove=0.797, shift=(3, 2)), tmp_path, "putty_t2")
    assert "SHIFT_LARGE" not in codes(measure_files(small["before"], small["after"], roi=truth_roi, align=True).result)


def test_jpeg_input_is_flagged_and_still_close_to_truth(tmp_path):
    pair = synth(remove=0.797, jpeg=90)
    paths = write_pair(pair, tmp_path, "roller_t1")
    r = measure_files(paths["before"], paths["after"], roi=tuple(pair.truth["roi"])).result
    assert "JPEG_INPUT" in codes(r)
    assert abs(r.brightness_removed_pct - pair.truth["true_removed_pct"]) < 3.0


def test_original_photos_are_never_modified(tmp_path):
    pair = synth(remove=0.6, drift=0.9, shift=(4, 4))
    paths = write_pair(pair, tmp_path, "putty_t1")
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    before_hash, after_hash = digest(paths["before"]), digest(paths["after"])
    m = measure_files(paths["before"], paths["after"], roi=tuple(pair.truth["roi"]), ref=tuple(pair.truth["ref"]), align=True)
    make_diagnostic(m.before, m.after, m.result, tmp_path / "out" / "putty_t1_diag.png")
    assert digest(paths["before"]) == before_hash and digest(paths["after"]) == after_hash


def test_diagnostic_image_is_written_and_refuses_to_overwrite_inputs(tmp_path):
    pair = synth(remove=0.5, smear=2.0)
    paths = write_pair(pair, tmp_path, "putty_t1")
    m = measure_files(paths["before"], paths["after"], roi=tuple(pair.truth["roi"]), ref=tuple(pair.truth["ref"]))
    out = make_diagnostic(m.before, m.after, m.result, tmp_path / "diag.png")
    with Image.open(out) as img:
        assert img.width > 1500 and img.height > 600
    with pytest.raises(DustlabError):
        make_diagnostic(m.before, m.after, m.result, paths["before"])


def test_overlay_paints_only_dust_inside_the_roi(plain):
    before, _ = as_float(plain)
    rgb = overlay(before, tuple(plain.truth["roi"]), 37)
    red = (rgb[..., 0] == 255) & (rgb[..., 1] < 120)
    assert red.sum() == pytest.approx(0.04 * 700 * 560, rel=0.02)
    x, y, w, h = plain.truth["ref"]
    assert not red[y : y + h, x : x + w].any()  # the gray patch is outside the ROI


def test_missing_file_gives_a_clear_error(tmp_path):
    with pytest.raises(DustlabError, match="not found"):
        measure_files(tmp_path / "nope_before.png", tmp_path / "nope_after.png")
