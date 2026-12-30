"""Tests of the command line (chromfig.cli): census splits, re-scoring of saved runs, OCR engine
checks before any work, and clear messages for unusable outputs and empty selections.

The evaluation functions are replaced by recorders, so nothing here runs the benchmark or the
census; the 'run' tests use a blank one-page PDF without OCR.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pymupdf
import pytest

from chromfig import cli
from chromfig.benchmark import census_classify, evaluate
from chromfig.cli import main
from chromfig.config import OCR_ENGINES

RAPID_INSTALLED = True
try:
    import onnxruntime  # noqa: F401
    import rapidocr  # noqa: F401
except ImportError:
    RAPID_INSTALLED = False


def blank_pdf(path: Path) -> Path:
    doc = pymupdf.open()
    doc.new_page(width=600, height=800)
    doc.save(path)
    doc.close()
    return path


@pytest.fixture
def recorded(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, tuple, dict]]:
    """Replace the four evaluation entry points by recorders."""
    calls: list[tuple[str, tuple, dict]] = []
    for name in ("run_benchmark", "run_census", "rescore_benchmark", "rescore_census"):
        monkeypatch.setattr(evaluate, name, lambda *a, _n=name, **kw: calls.append((_n, a, kw)) or {})
    return calls


def exit_code(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str]:
    with pytest.raises(SystemExit) as stopped:
        main(argv)
    return stopped.value.code, capsys.readouterr().err


def saved_run(root: Path, *parts: str) -> Path:
    for part in parts:
        (root / part).mkdir(parents=True, exist_ok=True)
    return root


# --- (1a) census splits ------------------------------------------------------------------------


def test_census_split_accepts_exactly_the_evaluation_splits_and_passes_them_unchanged(tmp_path: Path, recorded: list, capsys: pytest.CaptureFixture[str]) -> None:
    for name in evaluate.CENSUS_SPLITS:
        assert name in cli._SPLIT_HELP
        assert main(["census", "-o", str(tmp_path / name), "--split", name]) == 0
    assert [kw["split"] for _, _, kw in recorded] == list(evaluate.CENSUS_SPLITS)
    for bad in ("all", "dev+holdout", "Dev", "holdout,dev"):
        code, err = exit_code(["census", "-o", str(tmp_path / "x"), "--split", bad], capsys)
        assert code == 2 and "holdout_touched" in err
    assert len(recorded) == len(evaluate.CENSUS_SPLITS)  # nothing ran for a refused split


# --- (1b) re-scoring of saved runs ----------------------------------------------------------------


def test_benchmark_rescore_calls_the_evaluation_with_run_and_report_dirs(tmp_path: Path, recorded: list) -> None:
    run = saved_run(tmp_path / "run", "pipeline", "reference/truth")
    assert main(["benchmark", "--rescore", str(run), "--report-dir", str(tmp_path / "again")]) == 0
    assert recorded == [("rescore_benchmark", (run, tmp_path / "again"), {})]


def test_census_rescore_passes_the_split_unchanged(tmp_path: Path, recorded: list) -> None:
    run = saved_run(tmp_path / "run", "pipeline")
    assert main(["census", "--rescore", str(run), "--split", "holdout_touched", "--report-dir", str(tmp_path / "again")]) == 0
    assert recorded == [("rescore_census", (run, "holdout_touched", tmp_path / "again"), {})]


@pytest.mark.parametrize(
    "extra,needle",
    [
        ([], "--report-dir"),  # missing report folder
        (["--report-dir", "{run}"], "differ"),  # the saved reports would be overwritten
        (["--report-dir", "{out}", "-o", "{out}"], "cannot be used with --rescore"),
        (["--report-dir", "{out}", "--workers", "2"], "cannot be used with --rescore"),
        (["--report-dir", "{file}"], "existing file"),
    ],
)
def test_rescore_refuses_unusable_options(tmp_path: Path, recorded: list, capsys: pytest.CaptureFixture[str], extra: list[str], needle: str) -> None:
    run = saved_run(tmp_path / "run", "pipeline", "reference/truth")
    (tmp_path / "afile.txt").write_text("x", encoding="utf-8")
    filled = [e.format(run=run, out=tmp_path / "out", file=tmp_path / "afile.txt") for e in extra]
    for command in (["benchmark"], ["census", "--split", "dev"]):
        code, err = exit_code([*command, "--rescore", str(run), *filled], capsys)
        assert code == 2 and needle in err, (command, err)
    assert recorded == []


def test_rescore_of_a_folder_that_is_not_a_saved_run_is_refused(tmp_path: Path, recorded: list, capsys: pytest.CaptureFixture[str]) -> None:
    code, err = exit_code(["benchmark", "--rescore", str(tmp_path / "nothing"), "--report-dir", str(tmp_path / "o")], capsys)
    assert code == 2 and "no such folder" in err
    half = saved_run(tmp_path / "half", "pipeline")  # a census run, not a benchmark run
    code, err = exit_code(["benchmark", "--rescore", str(half), "--report-dir", str(tmp_path / "o")], capsys)
    assert code == 2 and "reference/truth" in err
    assert recorded == []


def test_report_dir_without_rescore_and_missing_output_are_refused(tmp_path: Path, recorded: list, capsys: pytest.CaptureFixture[str]) -> None:
    code, err = exit_code(["benchmark", "-o", str(tmp_path / "b"), "--report-dir", str(tmp_path / "r")], capsys)
    assert code == 2 and "only with --rescore" in err
    code, err = exit_code(["census", "--split", "dev"], capsys)
    assert code == 2 and "-o/--output is required" in err
    assert recorded == []


def test_rescore_against_the_real_evaluation_refuses_report_dir_equal_to_run_dir(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # the same folder written two ways: the CLI's own check catches it before the evaluation is called
    run = saved_run(tmp_path / "run", "pipeline", "reference/truth")
    code, err = exit_code(["benchmark", "--rescore", str(run), "--report-dir", str(tmp_path / "run" / "." )], capsys)
    assert code == 2 and "differ" in err


# --- (1c) an unusable explicit Tesseract stops the run before any work --------------------------------


def test_unusable_tesseract_path_stops_before_any_work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    pdf = blank_pdf(tmp_path / "blank.pdf")
    called: list[Any] = []
    monkeypatch.setattr(cli, "process_paths", lambda *a, **kw: called.append(a) or {})
    out = tmp_path / "out"
    code, err = exit_code(["run", str(pdf), "-o", str(out), "--tesseract", str(tmp_path / "no" / "tesseract.exe")], capsys)
    assert code == 2 and "cannot be run" in err and called == [] and not out.exists()
    monkeypatch.setenv("TESSERACT_CMD", str(tmp_path / "no" / "tesseract.exe"))
    code, err = exit_code(["run", str(pdf), "-o", str(out)], capsys)
    assert code == 2 and "TESSERACT_CMD" in err and called == [] and not out.exists()


def test_benchmark_and_census_check_an_explicit_tesseract_too(tmp_path: Path, recorded: list, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("TESSERACT_CMD", str(tmp_path / "no" / "tesseract.exe"))
    for argv in (["benchmark", "-o", str(tmp_path / "b")], ["census", "-o", str(tmp_path / "c"), "--split", "dev"]):
        code, err = exit_code(argv, capsys)
        assert code == 2 and "TESSERACT_CMD" in err
    assert recorded == [] and not (tmp_path / "b").exists() and not (tmp_path / "c").exists()


# --- (1d) outputs that are files, empty selections, a census without its gold folder ---------------


def test_output_that_is_an_existing_file_gives_a_message_not_a_traceback(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pdf = blank_pdf(tmp_path / "blank.pdf")
    target = tmp_path / "afile.txt"
    target.write_text("keep me", encoding="utf-8")
    code, err = exit_code(["run", str(pdf), "-o", str(target), "--no-ocr"], capsys)
    assert code == 2 and "existing file" in err and "Traceback" not in err
    assert target.read_text(encoding="utf-8") == "keep me"


@pytest.mark.parametrize("selection", [["--pages", "99"], ["--figure", "Fig. 7"]])
def test_a_selection_that_matches_no_figure_says_so_and_exits_non_zero(tmp_path: Path, selection: list[str], caplog: pytest.LogCaptureFixture) -> None:
    pdf = blank_pdf(tmp_path / "blank.pdf")
    with caplog.at_level("ERROR", logger="chromfig.cli"):
        assert main(["run", str(pdf), "-o", str(tmp_path / "out"), "--no-ocr", "--no-review-page", *selection]) == 2
    assert any("matched no figure" in r.getMessage() and selection[0] in r.getMessage() for r in caplog.records)


def test_no_selection_and_no_figure_is_a_finished_run_with_a_warning(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    pdf = blank_pdf(tmp_path / "blank.pdf")
    with caplog.at_level("WARNING", logger="chromfig.cli"):
        assert main(["run", str(pdf), "-o", str(tmp_path / "out"), "--no-ocr", "--no-review-page"]) == 0
    messages = [r.getMessage() for r in caplog.records]
    assert any("no figure was found" in m for m in messages)
    # failures.csv lists only figures that were found, so it is empty here: the message must not point to it
    assert not (tmp_path / "out" / "failures.csv").exists() or len((tmp_path / "out" / "failures.csv").read_text(encoding="utf-8").splitlines()) == 1
    assert not any("failures.csv" in m for m in messages)


def test_census_outside_a_source_checkout_explains_what_is_missing(tmp_path: Path, recorded: list, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(census_classify, "default_gold_dir", lambda: tmp_path / "Lib" / "validation" / "gold")
    for argv in (["census", "-o", str(tmp_path / "c"), "--split", "dev"], ["census", "--rescore", str(saved_run(tmp_path / "r", "pipeline")), "--split", "dev", "--report-dir", str(tmp_path / "o")]):
        code, err = exit_code(argv, capsys)
        assert code == 2 and "source checkout" in err and "split.json" in err and "Traceback" not in err
    assert recorded == []


def synthetic_gold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A gold folder of made-up papers (no real census entry is read), used by the real evaluation."""
    gold = tmp_path / "gold"
    gold.mkdir()
    split = {"dev": ["[1] Synthetic2001.pdf"], "holdout": ["[2] Synthetic2002.pdf"], "holdout_touched": ["[3] Synthetic2003.pdf"]}
    (gold / "split.json").write_text(json.dumps(split), encoding="utf-8")
    (gold / "census_synthetic.json").write_text(json.dumps([{"pdf": n, "figures": []} for names in split.values() for n in names]), encoding="utf-8")
    monkeypatch.setattr(census_classify, "default_gold_dir", lambda: gold)
    monkeypatch.setattr(evaluate, "default_gold_dir", lambda: gold)
    return gold


def test_census_rescore_of_a_run_made_for_another_split_exits_with_status_2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    synthetic_gold(tmp_path, monkeypatch)
    run = saved_run(tmp_path / "run", "pipeline")
    (run / evaluate.CENSUS_RUN_RECORD).write_text(json.dumps({"split": "dev"}), encoding="utf-8")
    code, err = exit_code(["census", "--rescore", str(run), "--split", "holdout_touched", "--report-dir", str(tmp_path / "again")], capsys)
    assert code == 2 and "made for the split 'dev'" in err and "Traceback" not in err
    assert not (tmp_path / "again" / "census_report.md").exists()
    assert main(["census", "--rescore", str(run), "--split", "dev", "--report-dir", str(tmp_path / "again")]) == 0


def test_census_rescore_of_an_older_run_without_a_record_proceeds_with_a_warning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    synthetic_gold(tmp_path, monkeypatch)
    run = saved_run(tmp_path / "run", "pipeline")
    with caplog.at_level("WARNING"):
        assert main(["census", "--rescore", str(run), "--split", "dev", "--report-dir", str(tmp_path / "again")]) == 0
    assert any("could not be checked" in r.getMessage() for r in caplog.records)
    assert (tmp_path / "again" / "census_report.md").exists()


# --- (1e) the reader choice ------------------------------------------------------------------------


def test_every_reader_is_offered_by_ocr_engine() -> None:
    assert "tesseract_rapid_titles" in OCR_ENGINES and OCR_ENGINES[0] == "tesseract"
    parser, subs = cli._build_parser()
    for command in ("run", "benchmark", "census"):
        option = next(a for a in subs[command]._actions if "--ocr-engine" in a.option_strings)
        assert tuple(option.choices) == OCR_ENGINES
        assert "tesseract_rapid_titles" in option.help


def test_benchmark_passes_the_chosen_reader_and_defaults_to_tesseract(tmp_path: Path, recorded: list, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TESSERACT_CMD", raising=False)
    monkeypatch.setattr(cli, "require_engine", lambda name, ocr_cfg=None: None)  # RapidOCR need not be installed here
    assert main(["benchmark", "-o", str(tmp_path / "a")]) == 0
    assert main(["benchmark", "-o", str(tmp_path / "b"), "--ocr-engine", "tesseract_rapid_titles", "--seed", "7", "--workers", "2"]) == 0
    (_, a1, k1), (_, a2, k2) = recorded
    assert k1["pipeline_config"].ocr_engine == "tesseract" and k1["seed"] == cli._DEFAULT_SEED and k1["workers"] == 1
    assert k2["pipeline_config"].ocr_engine == "tesseract_rapid_titles" and k2["seed"] == 7 and k2["workers"] == 2


@pytest.mark.skipif(RAPID_INSTALLED, reason="RapidOCR is installed")
def test_rapid_titles_reader_without_rapidocr_stops_with_a_clear_message(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pdf = blank_pdf(tmp_path / "blank.pdf")
    code, err = exit_code(["run", str(pdf), "-o", str(tmp_path / "out"), "--ocr-engine", "tesseract_rapid_titles"], capsys)
    assert code == 2 and "RapidOCR" in err and "chromfig[rapid]" in err
    assert not (tmp_path / "out").exists()


def test_run_isolates_a_single_worker_by_default_and_in_process_turns_it_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pdf = blank_pdf(tmp_path / "blank.pdf")
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(cli, "process_paths", lambda *a, **kw: calls.append(kw) or {str(pdf): []})
    base = ["run", str(pdf), "--no-ocr", "--no-review-page"]
    assert main([*base, "-o", str(tmp_path / "a")]) == 0
    assert main([*base, "-o", str(tmp_path / "b"), "--in-process"]) == 0
    assert main([*base, "-o", str(tmp_path / "c"), "--workers", "2"]) == 0
    assert [(kw["workers"], kw["isolate"]) for kw in calls] == [(1, True), (1, False), (2, True)]


def test_subcommand_errors_show_the_subcommand_usage(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, err = exit_code(["run", str(blank_pdf(tmp_path / "b.pdf")), "-o", str(tmp_path / "o"), "--workers", "0", "--no-ocr"], capsys)
    assert code == 2 and "usage: chromfig run" in err
