"""Core measure: regression targets from the first prototype plus the acceptance criteria.

Acceptance: brightness measure within 3 percentage points of the true mass
removed on plain, smear, clump and drift (drift only with the reference patch).
"""

from __future__ import annotations

import numpy as np
import pytest

from dustlab.images import DustlabError
from dustlab.measure import measure_arrays, otsu_threshold, percent_removed, region_stats

from conftest import as_float, codes, run, synth

ACCEPT = 3.0  # percentage points


# --- regression targets -----------------------------------------------------


def test_regression_plain_removal(plain):
    r = run(plain)
    truth = plain.truth["true_removed_pct"]
    assert truth == pytest.approx(79.7, abs=0.2)
    assert r.area_removed_pct == pytest.approx(79.7, abs=0.5)
    assert r.brightness_removed_pct == pytest.approx(79.7, abs=0.5)
    assert abs(r.brightness_removed_pct - truth) < ACCEPT
    assert not codes(r) & {"SMEAR", "CLUMP", "AREA_INCREASED", "GLARE", "SWEEP_UNSTABLE", "THIN_FILM"}


def test_regression_smear(smear):
    r = run(smear)
    assert r.before.area_pct == pytest.approx(4.0, abs=0.1)
    assert r.after.area_pct == pytest.approx(8.0, abs=0.1)
    assert r.area_removed_pct == pytest.approx(-99.0, abs=2.0)
    assert r.brightness_removed_pct == pytest.approx(50.2, abs=1.0)
    assert abs(r.brightness_removed_pct - smear.truth["true_removed_pct"]) < ACCEPT
    assert {"SMEAR", "AREA_INCREASED"} <= codes(r)
    assert "CLUMP" not in codes(r)


def test_regression_drift_without_and_with_reference(drift):
    truth = drift.truth["true_removed_pct"]
    no_ref = run(drift)
    with_ref = run(drift, use_ref=True)
    assert no_ref.brightness_removed_pct == pytest.approx(81.7, abs=0.5)
    assert with_ref.brightness_removed_pct == pytest.approx(79.7, abs=0.5)
    assert abs(with_ref.brightness_removed_pct - truth) < ACCEPT
    assert with_ref.ref_scale == pytest.approx(1 / 0.9, abs=0.01)
    assert "EXPOSURE_DRIFT" in codes(no_ref)
    assert "EXPOSURE_DRIFT" not in codes(with_ref)


# --- acceptance beyond the regression set -----------------------------------


def test_clump_within_tolerance_and_flagged(clump):
    r = run(clump)
    assert abs(r.brightness_removed_pct - clump.truth["true_removed_pct"]) < ACCEPT
    assert r.area_removed_pct - r.brightness_removed_pct > 10
    assert "CLUMP" in codes(r) and "SMEAR" not in codes(r)


@pytest.mark.parametrize("remove", [0.0, 0.25, 0.5, 0.95, 1.0])
def test_plain_removal_tracks_truth_across_the_range(remove):
    pair = synth(remove=remove, seed=11)
    r = run(pair)
    assert abs(r.brightness_removed_pct - pair.truth["true_removed_pct"]) < ACCEPT
    assert abs(r.area_removed_pct - pair.truth["true_removed_pct"]) < ACCEPT


def test_grainy_dust_within_tolerance():
    pair = synth(remove=0.6, texture=0.25, brightness=160.0, seed=5)
    assert abs(run(pair).brightness_removed_pct - pair.truth["true_removed_pct"]) < ACCEPT


def test_small_camera_shift_is_tolerated_without_alignment():
    pair = synth(remove=0.797, shift=(5, 3))
    assert abs(run(pair).brightness_removed_pct - pair.truth["true_removed_pct"]) < ACCEPT


def test_identical_output_when_run_twice(plain):
    a, b = run(plain, use_ref=True).to_row(), run(plain, use_ref=True).to_row()
    a.pop("timestamp"), b.pop("timestamp")
    assert a == b


# --- property tests ---------------------------------------------------------


@pytest.mark.parametrize("factor", [0.6, 0.8, 1.1])
def test_scaling_both_photos_does_not_change_result_with_ref(plain, factor):
    before, after = as_float(plain)
    roi, ref = tuple(plain.truth["roi"]), tuple(plain.truth["ref"])
    base = measure_arrays(before, after, roi=roi, ref=ref)
    scaled = measure_arrays(np.clip(before * factor, 0, 255), np.clip(after * factor, 0, 255), roi=roi, ref=ref)
    assert scaled.brightness_removed_pct == pytest.approx(base.brightness_removed_pct, abs=0.3)
    assert scaled.area_removed_pct == pytest.approx(base.area_removed_pct, abs=0.3)


@pytest.mark.parametrize("factor", [0.7, 0.85, 1.15])
def test_scaling_only_the_after_photo_is_undone_by_ref(plain, factor):
    before, after = as_float(plain)
    roi, ref = tuple(plain.truth["roi"]), tuple(plain.truth["ref"])
    base = measure_arrays(before, after, roi=roi, ref=ref)
    scaled = measure_arrays(before, np.clip(after * factor, 0, 255), roi=roi, ref=ref)
    assert scaled.brightness_removed_pct == pytest.approx(base.brightness_removed_pct, abs=0.3)


def test_summing_every_pixel_would_be_biased(plain):
    """Why only dust pixels are summed: the all-pixel sum is badly wrong."""
    before, after = as_float(plain)
    x, y, w, h = plain.truth["roi"]
    b, a = before[y : y + h, x : x + w], after[y : y + h, x : x + w]
    naive = percent_removed(float(b.sum()), float(a.sum()))
    assert abs(naive - plain.truth["true_removed_pct"]) > 10
    assert abs(run(plain).brightness_removed_pct - plain.truth["true_removed_pct"]) < 0.5


# --- flags -------------------------------------------------------------------


def test_glare_is_flagged():
    assert "GLARE" in codes(run(synth(glare=2)))


def test_too_little_dust_before_is_flagged():
    assert "LOW_DUST_BEFORE" in codes(run(synth(coverage=0.0008)))


def test_blank_before_photo_is_flagged_not_trusted():
    blank = np.random.default_rng(0).normal(20, 2, (200, 300)).clip(0, 255)
    assert "LOW_DUST_BEFORE" in codes(measure_arrays(blank, blank.copy()))


def test_thin_film_below_threshold_is_flagged():
    """A manual threshold above the smeared film hides the dust; the tool must say so."""
    pair = synth(remove=0.5, smear=2.0)
    r = run(pair, threshold=120)
    assert r.brightness_removed_pct > 95  # the number is wrong...
    assert "THIN_FILM" in codes(r)  # ...and the tool admits it


def test_sweep_reports_instability():
    pair = synth(remove=0.5, smear=2.0)
    stable, shaky = run(pair), run(pair, threshold=62)
    assert stable.sweep_brightness_span < 1 and "SWEEP_UNSTABLE" not in codes(stable)
    assert shaky.sweep_brightness_span > 5 and "SWEEP_UNSTABLE" in codes(shaky)
    assert [row["offset_pct"] for row in stable.sweep] == [-20, -10, 0, 10, 20]


def test_more_dust_after_than_before_is_flagged(plain):
    before, after = as_float(plain)
    r = measure_arrays(after, before, roi=tuple(plain.truth["roi"]))
    assert {"AREA_INCREASED", "NEGATIVE_REMOVAL"} <= codes(r)


def test_dust_pushed_outside_roi_is_flagged(plain):
    before, after = as_float(plain)
    x, y, w, h = plain.truth["roi"]
    inner = (x, y + h // 3, w, h // 3)  # still contains the dust line
    assert "SCATTER_OUTSIDE_ROI" not in codes(measure_arrays(before, after, roi=inner))
    scattered = after.copy()
    scattered[y + 5 : y + 45, x + 100 : x + 300] = 220.0  # dust lands above the ROI
    assert "SCATTER_OUTSIDE_ROI" in codes(measure_arrays(before, scattered, roi=inner))


def test_calibration_range_flag(plain):
    from dustlab.calibrate import Calibration

    small = Calibration(amount=np.array([0.0, 100.0]), mass_g=np.array([0.0, 0.01]))
    assert "ABOVE_CALIB_RANGE" in codes(run(plain, calib=small))
    big = Calibration(amount=np.array([0.0, 50000.0]), mass_g=np.array([0.0, 1.0]))
    r = run(plain, calib=big)
    assert "ABOVE_CALIB_RANGE" not in codes(r)
    assert r.mass_removed_pct == pytest.approx(r.brightness_removed_pct, abs=1e-6)


# --- errors ------------------------------------------------------------------


def test_mismatched_photo_sizes_give_a_clear_error(plain):
    before, after = as_float(plain)
    with pytest.raises(DustlabError, match="different sizes"):
        measure_arrays(before, after[:-10])


@pytest.mark.parametrize("box", [(-1, 0, 10, 10), (790, 0, 20, 10), (0, 595, 10, 10), (0, 0, 0, 10)])
def test_out_of_bounds_boxes_give_a_clear_error(plain, box):
    before, after = as_float(plain)
    with pytest.raises(DustlabError, match="ROI"):
        measure_arrays(before, after, roi=box)
    with pytest.raises(DustlabError, match="ref"):
        measure_arrays(before, after, ref=box)


def test_threshold_out_of_range_is_rejected(plain):
    before, after = as_float(plain)
    with pytest.raises(DustlabError, match="threshold"):
        measure_arrays(before, after, threshold=300)


# --- building blocks ---------------------------------------------------------


def test_otsu_on_a_noisy_two_level_image_separates_the_levels():
    rng = np.random.default_rng(1)
    img = rng.normal(30, 3, (100, 100))
    img[40:60] = rng.normal(180, 3, (20, 100))
    threshold, _ = otsu_threshold(img)
    assert 45 < threshold < 165


def test_otsu_gap_rule_stays_clear_of_paper_noise(plain):
    """With an empty gap, the threshold sits 20% above the brightest paper pixel."""
    before, _ = as_float(plain)
    x, y, w, h = plain.truth["roi"]
    roi = before[y : y + h, x : x + w]
    threshold, source = otsu_threshold(roi)
    brightest_paper = roi[roi < 100].max()
    assert source == "otsu-gap"
    assert brightest_paper <= 0.8 * threshold < brightest_paper + 1
    assert threshold < 100


def test_region_stats_counts_only_dust_pixels():
    img = np.full((10, 10), 20.0)
    img[0, :5] = 220.0
    s = region_stats(img, 100)
    assert s.dust_pixels == 5 and s.area_pct == pytest.approx(5.0)
    assert s.paper_level == pytest.approx(20.0)
    assert s.amount == pytest.approx(5 * 200 / 255)


def test_percent_removed_handles_zero_before():
    assert np.isnan(percent_removed(0.0, 1.0))
    assert percent_removed(10.0, 2.5) == pytest.approx(75.0)


def test_rgb_and_gray_inputs_agree(tmp_path, plain):
    from PIL import Image

    from dustlab.images import load_gray

    gray_path, rgb_path = tmp_path / "g.png", tmp_path / "rgb.png"
    Image.fromarray(plain.before, mode="L").save(gray_path)
    Image.fromarray(plain.before, mode="L").convert("RGB").save(rgb_path)
    assert np.allclose(load_gray(gray_path), load_gray(rgb_path), atol=1e-9)
