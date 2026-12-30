"""A census run records its split, and a re-scoring refuses another split.

Everything here works on a synthetic gold folder whose split file and census name made-up
papers: no real census entry is read and no PDF is opened (the hold-out rule of
tests/test_holdout_guard.py). The pipeline itself is not run; ``run_pipeline`` is replaced.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from chromfig.benchmark import evaluate as ev

SPLIT = {"dev": ["[1] Synthetic2001.pdf"], "holdout": ["[2] Synthetic2002.pdf"], "holdout_touched": ["[3] Synthetic2003.pdf"]}


@pytest.fixture
def gold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "gold"
    folder.mkdir()
    (folder / "split.json").write_text(json.dumps(SPLIT), encoding="utf-8")
    names = [name for key in ev.CENSUS_SPLITS for name in SPLIT[key]]
    (folder / "census_synthetic.json").write_text(json.dumps([{"pdf": n, "figures": []} for n in names]), encoding="utf-8")
    monkeypatch.setattr(ev, "default_gold_dir", lambda: folder)
    monkeypatch.setattr(ev, "default_pdf_dirs", lambda: [])
    monkeypatch.setattr(ev, "run_pipeline", lambda paths, out, config=None, workers=1: {})
    return folder


def test_a_new_census_run_records_its_split(tmp_path: Path, gold: Path) -> None:
    run = tmp_path / "run"
    ev.run_census(run, split="holdout_touched")
    record = json.loads((run / ev.CENSUS_RUN_RECORD).read_text(encoding="utf-8"))
    assert record["split"] == "holdout_touched" and record["chromfig_version"]


def test_an_unknown_split_writes_no_record(tmp_path: Path, gold: Path) -> None:
    with pytest.raises(ValueError):
        ev.run_census(tmp_path / "run", split="all")
    assert not (tmp_path / "run" / ev.CENSUS_RUN_RECORD).exists()


def test_rescore_refuses_a_split_other_than_the_recorded_one(tmp_path: Path, gold: Path) -> None:
    run = tmp_path / "run"
    ev.run_census(run, split="dev")
    with pytest.raises(ValueError, match="made for the split 'dev', not 'holdout_touched'"):
        ev.rescore_census(run, "holdout_touched", tmp_path / "again")
    assert not (tmp_path / "again" / "census_report.md").exists(), "nothing is scored after a refusal"
    summary = ev.rescore_census(run, "dev", tmp_path / "again")
    assert summary["split_checked"] is True and summary["split"] == "dev"


def test_rescore_of_an_older_run_without_a_record_warns_and_proceeds(tmp_path: Path, gold: Path, caplog: pytest.LogCaptureFixture) -> None:
    run = tmp_path / "old"
    (run / "pipeline").mkdir(parents=True)
    with caplog.at_level(logging.WARNING, logger=ev.logger.name):
        summary = ev.rescore_census(run, "dev", tmp_path / "again")
    assert summary["split_checked"] is False
    assert any("could not be checked" in record.getMessage() for record in caplog.records)
    assert (tmp_path / "again" / "census_report.md").exists()


def test_an_unreadable_record_is_refused(tmp_path: Path, gold: Path) -> None:
    run = tmp_path / "run"
    (run / "pipeline").mkdir(parents=True)
    (run / ev.CENSUS_RUN_RECORD).write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="cannot be checked"):
        ev.rescore_census(run, "dev", tmp_path / "again")


@pytest.mark.parametrize("record", [{"chromfig_version": "0"}, {"split": None}, {"split": ["dev"]}, {"split": "everything"}])
def test_a_record_that_names_no_known_split_is_refused_without_advice(tmp_path: Path, gold: Path, record: dict) -> None:
    """Checker's addition (repair round 7): a record without a usable split gave 'made for the split None;
    re-score it with --split None', a statement and an advice that are both false."""
    run = tmp_path / "run"
    (run / "pipeline").mkdir(parents=True)
    (run / ev.CENSUS_RUN_RECORD).write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="names no known census split") as refused:
        ev.rescore_census(run, "dev", tmp_path / "again")
    assert "re-score it with" not in str(refused.value)
    assert not (tmp_path / "again" / "census_report.md").exists()
