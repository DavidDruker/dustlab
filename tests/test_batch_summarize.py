"""Batch processing, summaries and plots on a synthetic session."""

from __future__ import annotations

import csv
import json

import pytest
from PIL import Image

from dustlab.batch import Session, find_pairs, run_batch
from dustlab.images import DustlabError
from dustlab.summarize import markdown_summary, method_stats, read_results, run_summarize
from dustlab.synth import write_sample_dataset


@pytest.fixture(scope="module")
def session_dir(tmp_path_factory):
    return write_sample_dataset(tmp_path_factory.mktemp("session") / "data")


@pytest.fixture(scope="module")
def batch(session_dir):
    rows, problems, results = run_batch(session_dir, Session.load(session_dir / "session.json"))
    return rows, problems, results


def test_pairs_are_found_by_name(session_dir):
    pairs, problems = find_pairs(session_dir)
    assert [p.label for p in pairs][:3] == ["baseline_t1", "baseline_t2", "baseline_t3"]
    assert len(pairs) == 9 and problems == []


def test_unpaired_and_misnamed_files_are_reported(tmp_path):
    for name in ("putty_t1_before.png", "putty_t1_after.png", "roller_t2_before.png", "holiday.png"):
        Image.new("L", (20, 20), 20).save(tmp_path / name)
    pairs, problems = find_pairs(tmp_path)
    assert [p.label for p in pairs] == ["putty_t1"]
    assert any("roller_t2" in p and "after" in p for p in problems)
    assert any("holiday.png" in p for p in problems)


def test_batch_matches_truth_and_logs_settings(session_dir, batch):
    rows, problems, results = batch
    assert problems == [] and results.name == "results.csv"
    with open(results, newline="", encoding="utf-8") as fh:
        saved = list(csv.DictReader(fh))
    assert len(saved) == 9
    for row in saved:
        truth = json.loads((session_dir / f"{row['label']}_truth.json").read_text())
        assert abs(float(row["brightness_removed_pct"]) - truth["true_removed_pct"]) < 3.0, row["label"]
        # every row records how it was measured
        for key in ("version", "timestamp", "roi", "ref", "threshold", "before_file", "after_file", "calib_sha256"):
            assert key in row
        assert row["roi"] and row["ref"] and row["version"] and row["timestamp"] and row["status"] == "ok"
        assert (results.parent / row["diagnostics"]).exists()
    flags = {row["label"]: row["flags"] for row in saved}
    assert "SMEAR" in flags["putty_t2"] and "CLUMP" in flags["roller_t2"]
    assert flags["putty_t1"] == "" and flags["roller_t1"] == ""


def test_batch_is_repeatable(session_dir, batch, tmp_path):
    rows, _, _ = batch
    again, _, _ = run_batch(session_dir, Session.load(session_dir / "session.json"), tmp_path / "again")
    strip = lambda rs: [{k: v for k, v in r.items() if k != "timestamp"} for r in rs]  # noqa: E731
    assert strip(rows) == strip(again)


def test_a_failing_pair_is_kept_in_the_table(tmp_path):
    Image.new("L", (40, 30), 20).save(tmp_path / "putty_t1_before.png")
    Image.new("L", (50, 30), 20).save(tmp_path / "putty_t1_after.png")
    rows, problems, _ = run_batch(tmp_path, Session())
    assert rows[0]["status"].startswith("error") and "different sizes" in rows[0]["status"]
    assert problems


def test_empty_folder_is_an_error(tmp_path):
    with pytest.raises(DustlabError, match="No before/after pairs"):
        run_batch(tmp_path, Session())


def test_session_config_validation(tmp_path):
    (tmp_path / "s.json").write_text('{"roi": [1, 2, 3, 4], "treshold": 5}')
    with pytest.raises(DustlabError, match="Unknown keys"):
        Session.load(tmp_path / "s.json")
    Session(roi=(1, 2, 3, 4), ref=None, threshold=40.0).save(tmp_path / "ok.json")
    loaded = Session.load(tmp_path / "ok.json")
    assert loaded.roi == (1, 2, 3, 4) and loaded.threshold == 40.0 and loaded.ref is None


def test_summary_statistics(batch):
    _, _, results = batch
    stats = {(s["method"], s["measure"]): s for s in method_stats(read_results(results))}
    putty = stats[("putty", "brightness_removed_pct")]
    assert putty["n"] == 3
    assert putty["mean"] == pytest.approx((90 + 60 + 93) / 3, abs=1.0)
    assert putty["sd"] == pytest.approx(18.2, abs=1.0)  # sample SD of 90, 60, 93
    assert stats[("putty", "mass_removed_pct")]["n"] == 0
    assert stats[("baseline", "brightness_removed_pct")]["mean"] < 10


def test_summary_files_and_paste_ready_table(batch, tmp_path):
    _, _, results = batch
    paths = run_summarize(results, tmp_path)
    text = paths["md"].read_text(encoding="utf-8")
    assert "| Criterion | Metric | Unit | baseline | putty | roller |" in text
    assert "| putty | 3 |" in text and "(n=3)" in text
    assert "calibrated mass" not in text.split("## Every trial")[0]  # unused measure is left out
    with open(paths["csv"], newline="", encoding="utf-8") as fh:
        assert len(list(csv.DictReader(fh))) == 9  # 3 methods x 3 measures
    with Image.open(paths["plot"]) as img:
        assert img.width > 800


def test_summary_with_one_trial_has_no_sd():
    rows = [{"method": "putty", "trial": "1", "brightness_removed_pct": "80", "area_removed_pct": "70", "flags": "", "status": "ok"}]
    stats = method_stats(rows)
    assert stats[0]["n"] == 1 and stats[0]["sd"] != stats[0]["sd"]  # NaN
    assert "80.0 ± n/a (n=1)" in markdown_summary(stats, rows, 95.0)
