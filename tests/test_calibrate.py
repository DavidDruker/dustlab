"""Calibration: brightness amount to grams."""

from __future__ import annotations

import csv

import numpy as np
import pytest

from dustlab.calibrate import CalPoint, Calibration, fit_calibration, fit_report, pava, run_calibrate
from dustlab.images import DustlabError
from dustlab.measure import measure_files
from dustlab.synth import SynthParams, layout, make_calibration_photo, save_image, write_pair

from conftest import codes, synth


def points(pairs, reps=3, jitter=0.0, near_white=0.0):
    rng = np.random.default_rng(0)
    return [CalPoint(f"m{m}_r{r}.png", m, a + jitter * rng.standard_normal(), near_white) for m, a in pairs for r in range(reps)]


LINEAR = [(0.05, 500), (0.1, 1000), (0.2, 2000), (0.5, 5000), (1.0, 10000), (2.0, 20000)]


def test_pava_makes_a_sequence_non_decreasing():
    assert pava([1, 3, 2, 4], [1, 1, 1, 1]) == [1, 2.5, 2.5, 4]
    assert pava([1, 2, 3], [1, 1, 1]) == [1, 2, 3]
    assert pava([5, 1], [3, 1]) == [4, 4]


def test_linear_data_gives_a_clean_fit_over_the_whole_range():
    fit = fit_calibration(points(LINEAR))
    assert fit.table[0] == (0.0, 0.0)  # origin anchor
    assert (fit.usable_min_g, fit.usable_max_g) == (0.05, 2.0)
    assert fit.rmse_g == pytest.approx(0.0, abs=1e-9)
    assert fit.loo_rmse_g == pytest.approx(0.0, abs=1e-9)
    assert fit.warnings == []


def test_saturation_is_detected_and_cut_from_the_table():
    fit = fit_calibration(points(LINEAR + [(4.0, 21000), (8.0, 21500)]))
    assert fit.usable_max_g == 2.0
    assert any("Saturation" in w for w in fit.warnings)
    assert max(m for _, m in fit.table) == 2.0


def test_clipped_photos_cut_the_range():
    pts = points(LINEAR[:5]) + points([(2.0, 20000)], near_white=30.0)
    fit = fit_calibration(pts)
    assert fit.usable_max_g == 1.0
    assert any("near-white" in w for w in fit.warnings)


def test_noisy_out_of_order_levels_are_made_monotonic():
    fit = fit_calibration(points([(0.05, 500), (0.1, 1300), (0.2, 1200), (0.5, 5000), (1.0, 10000), (2.0, 20000)]))
    amounts = [a for a, _ in fit.table]
    assert amounts == sorted(amounts) and len(set(amounts)) == len(amounts)
    assert any("cannot tell them apart" in w for w in fit.warnings)


def test_replicate_scatter_shows_up_in_residuals():
    fit = fit_calibration(points(LINEAR, jitter=100.0))
    assert 0.001 < fit.rmse_g < 0.05
    assert "Usable range" in fit_report(fit)


def test_too_few_levels_is_rejected_or_warned():
    with pytest.raises(DustlabError):
        fit_calibration(points([(0.5, 5000)]))
    assert any("Fewer than 6" in w for w in fit_calibration(points(LINEAR[:3])).warnings)
    assert any("3 replicates" in w for w in fit_calibration(points(LINEAR, reps=1)).warnings)


def test_calibration_file_round_trip_and_validation(tmp_path):
    path = tmp_path / "calib.csv"
    path.write_text("# roi=1 2 3 4; threshold=40\namount,mass_g\n0,0\n1000,0.1\n3000,0.5\n", encoding="utf-8")
    cal = Calibration.load(path)
    assert cal.to_mass(2000) == pytest.approx(0.3)
    assert cal.to_mass(9999) == 0.5 and cal.to_mass(-5) == 0.0
    assert cal.meta["roi"] == "1 2 3 4" and len(cal.sha256) == 64
    bad = tmp_path / "bad.csv"
    bad.write_text("amount,mass_g\n0,0\n1000,0.5\n900,0.6\n", encoding="utf-8")
    with pytest.raises(DustlabError, match="monotonic"):
        Calibration.load(bad)
    with pytest.raises(DustlabError, match="not found"):
        Calibration.load(tmp_path / "missing.csv")


@pytest.fixture(scope="module")
def calib_session(tmp_path_factory):
    """Synthetic calibration photos, including a clean (0 g) photo."""
    folder = tmp_path_factory.mktemp("cal")
    params = SynthParams()
    with open(folder / "masses.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["filename", "mass_g"])
        for i, mass in enumerate([0.0, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]):
            for rep in range(3):
                name = f"cal_{mass:g}_r{rep}.png"
                save_image(make_calibration_photo(mass, params, seed=10 * i + rep), folder / name)
                writer.writerow([name, mass])
    roi = layout(params.width, params.height)["roi"]
    fit, path = run_calibrate(folder, roi=roi)
    return folder, roi, fit, path


def test_calibration_from_synthetic_photos_recovers_the_masses(calib_session):
    _, _, fit, path = calib_session
    assert path.name == "calib.csv" and path.exists()
    assert fit.usable_max_g == 2.0
    assert fit.levels[0]["mass_g"] == 0.0 and fit.levels[0]["mean_amount"] == 0.0  # clean photo reads as no dust
    assert fit.worst_relative_pct < 3.0
    assert fit.loo_rmse_g < 0.01


def test_calibrated_mass_matches_synthetic_truth(calib_session, tmp_path):
    """End to end: grams from photos within 3% of the true grams, on plain and smear."""
    _, roi, _, path = calib_session
    cal = Calibration.load(path)
    for name, pair in (("plain", synth(remove=0.797)), ("smear", synth(remove=0.5, smear=2.0))):
        paths = write_pair(pair, tmp_path, f"{name}_t1")
        r = measure_files(paths["before"], paths["after"], roi=roi, calib=cal).result
        assert r.mass_before_g == pytest.approx(pair.truth["true_mass_before_g"], rel=0.03)
        assert r.mass_after_g == pytest.approx(pair.truth["true_mass_after_g"], rel=0.03)
        assert abs(r.mass_removed_pct - pair.truth["true_removed_pct"]) < 3.0
        assert r.calib_sha256 == cal.sha256
        assert "CALIB_SETUP_MISMATCH" not in codes(r)


def test_calibration_made_with_another_roi_is_flagged(calib_session, tmp_path):
    _, roi, _, path = calib_session
    pair = synth(remove=0.797)
    paths = write_pair(pair, tmp_path, "putty_t1")
    x, y, w, h = roi
    r = measure_files(paths["before"], paths["after"], roi=(x, y + 100, w, h - 200), calib=Calibration.load(path)).result
    assert "CALIB_SETUP_MISMATCH" in codes(r)


def test_bad_masses_file_gives_a_clear_error(tmp_path):
    (tmp_path / "masses.csv").write_text("file,grams\na.png,1\n")
    with pytest.raises(DustlabError, match="filename"):
        run_calibrate(tmp_path)
