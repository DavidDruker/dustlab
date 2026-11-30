"""Command-line smoke tests: every subcommand runs end to end on synthetic data."""

from __future__ import annotations

import json

import pytest

from dustlab.cli import main
from dustlab.roi_gui import _clip_box


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    folder = tmp_path_factory.mktemp("cli") / "data"
    assert main(["synth", str(folder), "--sample-dataset"]) == 0
    return folder


def test_synth_single_pair(tmp_path, capsys):
    assert main(["synth", str(tmp_path), "--label", "putty_t1", "--remove", "0.5", "--smear", "2"]) == 0
    assert (tmp_path / "putty_t1_before.png").exists() and (tmp_path / "putty_t1_truth.json").exists()
    assert "True mass removed: 50.00%" in capsys.readouterr().out


def test_measure_prints_numbers_sweep_and_flags(tmp_path, capsys):
    main(["synth", str(tmp_path), "--label", "putty_t1", "--remove", "0.5", "--smear", "2"])
    truth = json.loads((tmp_path / "putty_t1_truth.json").read_text())
    capsys.readouterr()
    code = main(["measure", str(tmp_path / "putty_t1_before.png"), str(tmp_path / "putty_t1_after.png"),
                 "--roi", *map(str, truth["roi"]), "--ref", *map(str, truth["ref"]), "--out", str(tmp_path / "out")])
    out = capsys.readouterr().out
    assert code == 0
    assert "brightness 50.0%" in out and "FLAG SMEAR" in out and "Threshold sensitivity sweep" in out
    assert (tmp_path / "out" / "putty_t1_diag.png").exists()
    record = json.loads((tmp_path / "out" / "putty_t1_result.json").read_text())
    assert record["version"] and record["roi"] and len(record["sweep"]) == 5
    assert (tmp_path / "out" / "putty_t1_result.csv").exists()


def test_full_pipeline_calibrate_batch_summarize_balance(data, capsys):
    assert main(["calibrate", str(data / "calib"), "--config", str(data / "session.json")]) == 0
    assert "Usable range: 0.05 g to 2 g" in capsys.readouterr().out
    assert (data / "calib" / "calib.csv").exists() and (data / "calib" / "calib.png").exists()

    assert main(["batch", str(data), "--calib", str(data / "calib" / "calib.csv")]) == 0
    out = capsys.readouterr().out
    assert "putty_t2" in out and "SMEAR" in out
    results = data / "dustlab_out" / "results.csv"
    assert results.exists()

    assert main(["summarize", str(results)]) == 0
    out = capsys.readouterr().out
    assert "Measurement Matrix rows" in out and "calibrated mass" in out
    assert (data / "dustlab_out" / "summary.png").exists()

    assert main(["balance", str(data / "balance.csv"), "--photo", str(results)]) == 0
    assert "Photo minus balance" in capsys.readouterr().out


def test_errors_are_reported_cleanly(tmp_path, capsys):
    assert main(["measure", str(tmp_path / "a.png"), str(tmp_path / "b.png")]) == 2
    assert "error: Photo not found" in capsys.readouterr().err
    assert main(["batch", str(tmp_path)]) == 2
    assert main(["summarize", str(tmp_path / "missing.csv")]) == 2


def test_out_of_bounds_roi_from_the_command_line(tmp_path, capsys):
    main(["synth", str(tmp_path)])
    capsys.readouterr()
    code = main(["measure", str(tmp_path / "synth_t1_before.png"), str(tmp_path / "synth_t1_after.png"), "--roi", "700", "0", "200", "100"])
    assert code == 2 and "outside the photo" in capsys.readouterr().err


def test_dragged_box_is_clipped_to_the_photo():
    assert _clip_box(50.4, 80.2, 10.1, 20.7, (100, 200)) == (10, 21, 40, 59)
    assert _clip_box(-30, -10, 500, 500, (100, 200)) == (0, 0, 200, 100)
    assert _clip_box(5, 5, 5.4, 60, (100, 200)) is None
