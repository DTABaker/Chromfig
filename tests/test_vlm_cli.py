"""The command line of the vision-model cross-check: chromfig vlm bundle, apply and remove."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from chromfig.cli import main
from chromfig.vlm import STATEMENT_OF_LIMITS
from chromfig.vlm.apply import dump_metadata, newline_of
from chromfig.vlm.bundle import build

from vlm_helpers import fake_answers, reader_answer, reader_panel, small_run, snapshot

FID = "paper__p001_fig01"
READING = reader_answer(reader_panel("a", x_title="Elution volume (mL)", x_ticks=["0", "5", "10"], series_labels=["PS 10k", "PS 20k"]))
SITE = (
    "PARTITION=bigTiger\n"
    "GPU_REQUEST=gpu:rtx_6000:1\n"
    "ROOT=/project/acct/chromfig_vlm\n"
    "MODEL_REVISION=c3a462cc3d38cf351f3b26cbd763469eeb74ef81\n"
    "SERVER_BASE_PYTHON=/project/acct/miniconda3/bin/python\n"
)


def run_cli(argv, capsys) -> tuple[int, str, str]:
    """(exit code, stdout, stderr); the code is SystemExit.code when argparse exits, else main's return."""
    capsys.readouterr()
    try:
        code = main([str(a) for a in argv])
    except SystemExit as exit_:
        code = exit_.code
    out = capsys.readouterr()
    return code, out.out, out.err


def make_case(tmp_path: Path) -> tuple[Path, Path, Path]:
    run = small_run(tmp_path / "run")
    bundle = tmp_path / "b"
    build(run, bundle, job_folder=False)
    ans = fake_answers(bundle, tmp_path / "ans", canned={FID: {"reader": READING}})
    return run, bundle, ans


def test_vlm_help_lists_three_commands(capsys):
    code, out, _ = run_cli(["vlm", "--help"], capsys)
    assert code == 0
    for word in ("bundle", "apply", "remove"):
        assert word in out
    code, _, err = run_cli(["vlm"], capsys)
    assert code == 2
    assert "usage: chromfig vlm" in err


def test_bundle_command(tmp_path, capsys):
    run = small_run(tmp_path / "run")
    out_dir = tmp_path / "out"
    code, out, _ = run_cli(["vlm", "bundle", run, "-o", out_dir], capsys)
    assert code == 0
    assert "bundle id: " in out and "bundle name: " in out
    assert "job.slurm.template is not rendered" in out
    assert (out_dir / "manifest.json").is_file()
    site = tmp_path / "site.env"
    site.write_text(SITE, encoding="utf-8")
    code, out, _ = run_cli(["vlm", "bundle", run, "-o", tmp_path / "out2", "--site", site], capsys)
    assert code == 0
    assert "job folder: job/job.slurm rendered from site.env" in out
    code, out, _ = run_cli(["vlm", "bundle", run, "-o", tmp_path / "out3", "--no-job-folder", "--figure", FID], capsys)
    assert code == 0
    assert not (tmp_path / "out3" / "job").exists()


def test_bundle_usage_errors(tmp_path, capsys):
    run = small_run(tmp_path / "run")
    code, _, err = run_cli(["vlm", "bundle", tmp_path / "missing", "-o", tmp_path / "o"], capsys)
    assert code == 2 and "usage: chromfig vlm bundle" in err
    full = tmp_path / "full"
    full.mkdir()
    (full / "x.txt").write_text("x", encoding="utf-8")
    code, _, err = run_cli(["vlm", "bundle", run, "-o", full], capsys)
    assert code == 2 and "not empty" in err
    site = tmp_path / "site.env"
    site.write_text(SITE.replace("PARTITION=bigTiger\n", ""), encoding="utf-8")
    code, _, err = run_cli(["vlm", "bundle", run, "-o", tmp_path / "o2", "--site", site], capsys)
    assert code == 2 and "PARTITION" in err
    empty = tmp_path / "empty"
    empty.mkdir()
    code, _, err = run_cli(["vlm", "bundle", empty, "-o", tmp_path / "o3"], capsys)
    assert code == 2 and "summary.csv" in err


def test_apply_and_remove_commands(tmp_path, capsys):
    run, _, ans = make_case(tmp_path)
    before = snapshot(run)
    code, out, _ = run_cli(["vlm", "apply", run, ans, "--dry-run"], capsys)
    assert code == 0
    assert STATEMENT_OF_LIMITS in out
    assert snapshot(run) == before
    code, out, _ = run_cli(["vlm", "apply", run, ans], capsys)
    assert code == 0
    assert "chromfig review" in out and STATEMENT_OF_LIMITS in out
    assert snapshot(run) != before
    code, out, _ = run_cli(["vlm", "remove", run], capsys)
    assert code == 0
    assert snapshot(run) == before
    assert "review.html" not in out  # this run has no review page
    code, out, _ = run_cli(["vlm", "remove", run], capsys)
    assert code == 0 and "nothing to remove" in out
    run_cli(["vlm", "apply", run, ans], capsys)
    path = run / "paper" / "metadata" / "p001_fig01.json"
    raw = path.read_bytes()
    data = json.loads(raw)
    data["status_reason"] = "edited after apply"
    path.write_bytes(dump_metadata(data, newline_of(raw)))
    code, out, _ = run_cli(["vlm", "remove", run], capsys)
    assert code == 1
    assert "not restored to the pipeline's bytes: paper/metadata/p001_fig01.json (SHA-256 when apply ran " in out
    assert "vlm/vlm_manifest.json was removed" in out and "can be applied again" in out
    code, out, _ = run_cli(["vlm", "remove", run], capsys)  # no dead end: the stage is out
    assert code == 0 and "nothing to remove" in out
    code, _, err = run_cli(["vlm", "apply", run, ans], capsys)
    # the edit changed what the bundle summarized, so these answers are stale; no longer "cannot be replaced"
    assert code == 2 and "the run changed" in err and "cannot be replaced" not in err


def test_remove_says_to_write_the_review_page_again(tmp_path, capsys):
    # apply -> review -> remove -> review gives back the run as it was, review.html included
    run, _, ans = make_case(tmp_path)
    assert run_cli(["review", run], capsys)[0] == 0  # the page chromfig run writes
    before = snapshot(run)
    assert run_cli(["vlm", "apply", run, ans], capsys)[0] == 0
    assert run_cli(["review", run], capsys)[0] == 0
    assert b"Vision-model cross-check" in (run / "review.html").read_bytes()
    code, out, _ = run_cli(["vlm", "remove", run], capsys)
    assert code == 0
    assert f'run "chromfig review {run}" again' in out
    assert run_cli(["review", run], capsys)[0] == 0
    assert snapshot(run) == before


def test_apply_warns_about_an_unfinished_job_and_partly_checked_figures(tmp_path, capsys):
    run, _, ans = make_case(tmp_path)
    (ans / "provenance" / "J1" / "job_status.txt").write_bytes(b"stage reader: STOPPED by signal (time limit)\n")
    (ans / "checker" / f"{FID}.json").unlink()
    code, out, _ = run_cli(["vlm", "apply", run, ans], capsys)
    assert code == 0
    assert "warning: the newest job of the answers (J1) did not report 'all stages done'" in out
    assert "checked only in part (one part not applied, or a panel not paired): " in out


def test_apply_usage_errors(tmp_path, capsys):
    run, _, ans = make_case(tmp_path)
    code, _, err = run_cli(["vlm", "apply", tmp_path / "missing", ans], capsys)
    assert code == 2 and "usage: chromfig vlm apply" in err
    code, _, err = run_cli(["vlm", "apply", run, tmp_path / "no_answers"], capsys)
    assert code == 2
    code, _, err = run_cli(["vlm", "remove", tmp_path / "missing"], capsys)
    assert code == 2 and "usage: chromfig vlm remove" in err


def test_stale_apply_is_a_usage_error(tmp_path, capsys):
    run, _, ans = make_case(tmp_path)
    crop = run / "paper" / "figures" / "p001_fig01.png"
    assert crop.is_file()
    crop.write_bytes(crop.read_bytes() + b"x")
    before = snapshot(run)
    code, _, err = run_cli(["vlm", "apply", run, ans], capsys)
    assert code == 2 and "the run changed" in err
    assert snapshot(run) == before


def test_existing_commands_do_not_load_the_stage():
    code = "import sys, chromfig.cli; chromfig.cli._build_parser(); print('chromfig.vlm' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
