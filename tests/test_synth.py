"""The synthetic generator must be trustworthy before it is used to judge the measure."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from dustlab.images import DustlabError
from dustlab.synth import SynthParams, layout, make_calibration_photo, make_pair, write_pair, write_sample_dataset

from conftest import synth


def test_same_seed_gives_identical_images():
    a, b = synth(seed=7), synth(seed=7)
    assert np.array_equal(a.before, b.before) and np.array_equal(a.after, b.after)
    assert a.truth == b.truth


def test_different_seed_gives_different_noise():
    assert not np.array_equal(synth(seed=1).before, synth(seed=2).before)


def test_before_coverage_matches_request(plain):
    assert plain.truth["true_area_before_pct"] == pytest.approx(4.0, abs=0.1)


def test_plain_truth_is_the_regression_value(plain):
    assert plain.truth["true_removed_pct"] == pytest.approx(79.7, abs=0.2)
    assert plain.truth["true_area_after_pct"] == pytest.approx(4.0 * 0.203, abs=0.05)


def test_smear_doubles_area_and_halves_mass(smear):
    assert smear.truth["true_area_before_pct"] == pytest.approx(4.0, abs=0.1)
    assert smear.truth["true_area_after_pct"] == pytest.approx(8.0, abs=0.1)
    assert smear.truth["true_removed_pct"] == pytest.approx(50.0, abs=0.01)


def test_clump_shrinks_area_more_than_mass(clump):
    t = clump.truth
    assert t["true_removed_pct"] == pytest.approx(30.0, abs=0.5)
    assert t["true_area_after_pct"] == pytest.approx(4.0 * 0.7 / 2, abs=0.1)
    assert t["clipped_pixels_pct"] == 0.0


def test_drift_darkens_only_the_after_photo(plain, drift):
    x, y, w, h = drift.truth["ref"]
    patch_before = drift.before[y : y + h, x : x + w].mean()
    patch_after = drift.after[y : y + h, x : x + w].mean()
    assert patch_after / patch_before == pytest.approx(0.9, abs=0.005)
    assert np.array_equal(plain.before, drift.before)


def test_roi_excludes_reference_patch():
    boxes = layout(800, 600)
    px, _, pw, _ = boxes["patch"]
    assert boxes["roi"][0] >= px + pw


def test_shift_moves_the_scene():
    still, moved = synth(noise=0.0), synth(noise=0.0, shift=(5, 3))
    assert np.array_equal(moved.after[3:, 5:], still.after[:-3, :-5])


def test_glare_adds_near_white_pixels():
    assert np.mean(synth(glare=2).before >= 250) > 0.01
    assert np.mean(synth(glare=0).before >= 250) == 0


def test_bad_knobs_are_rejected():
    with pytest.raises(DustlabError):
        make_pair(SynthParams(smear=2.0, clump=2.0))
    with pytest.raises(DustlabError):
        make_pair(SynthParams(remove=1.5))


def test_calibration_photo_brightness_grows_with_mass():
    p = SynthParams()
    sums = [float(make_calibration_photo(m, p, seed=3).astype(float).sum()) for m in (0.05, 0.2, 1.0, 2.0)]
    assert sums == sorted(sums) and sums[-1] > sums[0]


def test_write_pair_and_jpeg(tmp_path):
    paths = write_pair(synth(jpeg=85), tmp_path, "putty_t1")
    assert paths["before"].suffix == ".jpg" and paths["after"].exists()
    truth = json.loads(paths["truth"].read_text())
    assert truth["synthetic"] is True
    with Image.open(paths["before"]) as img:
        assert img.size == (800, 600)


def test_sample_dataset_layout(tmp_path):
    out = write_sample_dataset(tmp_path / "sample", width=200, height=150)
    assert len(list(out.glob("*_before.png"))) == 9
    assert len(list(out.glob("*_after.png"))) == 9
    assert (out / "session.json").exists() and (out / "balance.csv").exists()
    assert len(list((out / "calib").glob("cal_*.png"))) == 18
    assert "SYNTHETIC" in (out / "README.md").read_text()
