"""Mass balance from scale readings."""

from __future__ import annotations

import math

import pytest

from dustlab.balance import compute_balance, markdown_balance, run_balance
from dustlab.batch import Session, run_batch
from dustlab.images import DustlabError
from dustlab.synth import write_sample_dataset


def reading(**values) -> dict[str, str]:
    base = {"method": "putty", "trial": "1", "clean_g": "400.00", "before_g": "402.00", "after_g": "400.20",
            "tool_before_g": "25.00", "tool_after_g": "26.50"}
    base.update({k: str(v) for k, v in values.items()})
    return base


def test_balance_arithmetic():
    b = compute_balance(reading())
    assert b["initial_g"] == pytest.approx(2.0)
    assert b["remaining_g"] == pytest.approx(0.2)
    assert b["collected_g"] == pytest.approx(1.5)
    assert b["scattered_g"] == pytest.approx(0.3)
    assert b["removed_pct"] == pytest.approx(90.0)
    assert b["collected_pct"] == pytest.approx(75.0)
    assert b["scattered_pct"] == pytest.approx(15.0)
    assert b["removed_pct"] == pytest.approx(b["collected_pct"] + b["scattered_pct"])
    assert b["flags"] == ""


def test_negative_scatter_is_flagged_as_a_measurement_problem():
    b = compute_balance(reading(tool_after_g="27.20"))  # tool gained 2.2 g, glass lost only 1.8 g
    assert b["scattered_g"] == pytest.approx(-0.4)
    assert "NEGATIVE_SCATTER" in b["flags"] and "measurement problem" in b["flags"]
    tiny = compute_balance(reading(tool_after_g="26.81"))
    assert "NEGATIVE_SCATTER" in tiny["flags"] and "rounding" in tiny["flags"]


def test_tool_losing_mass_is_flagged():
    assert "TOOL_LOST_MASS" in compute_balance(reading(tool_after_g="24.80"))["flags"]


def test_baseline_without_a_tool_has_no_collected_or_scattered():
    b = compute_balance(reading(method="baseline", tool_before_g="", tool_after_g=""))
    assert b["removed_pct"] == pytest.approx(90.0)
    assert math.isnan(b["collected_g"]) and math.isnan(b["scattered_pct"])
    assert b["flags"] == ""


def test_scale_too_coarse_for_the_dust_is_flagged():
    b = compute_balance(reading(before_g="400.20", after_g="400.02"), resolution=0.01)
    assert b["removed_error_pts"] == pytest.approx(100 * 0.01 * 1.1 / 0.2)
    assert "COARSE_SCALE" in b["flags"]
    assert "COARSE_SCALE" in compute_balance(reading(), resolution=1.0)["flags"]  # the team's 1 g scale
    assert "COARSE_SCALE" not in compute_balance(reading(), resolution=0.01)["flags"]


def test_no_initial_dust_and_negative_remaining():
    b = compute_balance(reading(before_g="400.00"))
    assert "INITIAL_NOT_POSITIVE" in b["flags"] and math.isnan(b["removed_pct"])
    assert "NEGATIVE_REMAINING" in compute_balance(reading(after_g="399.90"))["flags"]


def test_missing_required_reading_is_an_error():
    with pytest.raises(DustlabError, match="required"):
        compute_balance(reading(after_g=""))


def test_readings_file_validation(tmp_path):
    (tmp_path / "b.csv").write_text("method,trial,clean\nputty,1,400\n")
    with pytest.raises(DustlabError, match="missing columns"):
        run_balance(tmp_path / "b.csv")


def test_photo_versus_balance_comparison(tmp_path):
    data = write_sample_dataset(tmp_path / "data")
    _, _, results = run_batch(data, Session.load(data / "session.json"))
    rows, out = run_balance(data / "balance.csv", photo_results=results)
    assert out.name == "balance_results.csv" and out.exists() and len(rows) == 9
    for row in rows:
        assert row["photo_minus_balance_pts"] == pytest.approx(row["photo_brightness_removed_pct"] - row["removed_pct"])
        # The synthetic scale readings are rounded to 0.01 g on 0.2 g of dust,
        # so photo and balance may differ by the scale's own uncertainty.
        assert abs(row["photo_minus_balance_pts"]) <= row["removed_error_pts"] + 3.0
        assert "COARSE_SCALE" in row["flags"]
    table = markdown_balance(rows)
    assert "Photo minus balance" in table and "| putty | 1 |" in table


def test_unmatched_trial_is_flagged(tmp_path):
    (tmp_path / "b.csv").write_text("method,trial,clean_g,before_g,after_g,tool_before_g,tool_after_g\nputty,9,400,402,400.2,25,26.5\n")
    (tmp_path / "r.csv").write_text("method,trial,brightness_removed_pct\nputty,1,90\n")
    rows, _ = run_balance(tmp_path / "b.csv", photo_results=tmp_path / "r.csv")
    assert "NO_PHOTO_RESULT" in rows[0]["flags"] and math.isnan(rows[0]["photo_minus_balance_pts"])
