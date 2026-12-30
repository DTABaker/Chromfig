"""The review page with and without the vision-model cross-check stage."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Optional

from chromfig.cli import main
from chromfig import review_page
from chromfig.review_page import write_review_page
from chromfig.vlm import STATEMENT_OF_LIMITS
from chromfig.vlm.apply import BLOCK_KEY, apply_answers, dump_metadata, newline_of, remove_answers
from chromfig.vlm.bundle import build

from test_review_page import assert_links_resolve, mixed_run, parse  # noqa: F401 (mixed_run is a fixture)
from vlm_helpers import fake_answers, reader_answer, reader_panel, small_run

FIXTURE = Path(__file__).parent / "data" / "review_page" / "mixed_run_before_vlm.html"
FID = "paper__p001_fig01"
READING = reader_answer(reader_panel("a", x_title="Elution volume (mL)", x_ticks=["0", "5", "10"], series_labels=["PS 10k", "PS 20k"]))
NOT_CHECKED = "Not checked by the vision model"
SILENT = "The vision model raised nothing. This is not a verification."


def applied_run(tmp_path: Path, canned: Optional[dict] = None, drop: tuple[tuple[str, str], ...] = ()) -> Path:
    """small_run with the fake job's answers applied; ``drop`` removes (mode, figure id) answer files first."""
    run = small_run(tmp_path / "run")
    build(run, tmp_path / "b", job_folder=False)
    ans = fake_answers(tmp_path / "b", tmp_path / "ans", canned=canned if canned is not None else {FID: {"reader": READING}})
    for mode, fid in drop:
        (ans / mode / f"{fid}.json").unlink()
    apply_answers(run, ans)
    return run


def card_of(text: str, key: str) -> str:
    """The HTML of the card whose source line names ``key`` (start tag included)."""
    for chunk in text.split('<article class="card"')[1:]:
        body = '<article class="card"' + chunk.split("</article>")[0]
        if f">{key}</span>" in body:
            return body
    raise AssertionError(f"no card for {key}")


def card_tags(text: str) -> list[str]:
    return re.findall(r'<article class="card"[^>]*>', text)


def test_page_without_the_stage_is_byte_identical_to_before(mixed_run: Path, tmp_path: Path) -> None:
    assert write_review_page(mixed_run, tmp_path / "p.html").read_bytes() == FIXTURE.read_bytes()


def test_page_of_an_unapplied_run_has_nothing_of_the_stage(tmp_path: Path) -> None:
    run = small_run(tmp_path / "run")
    text = write_review_page(run, tmp_path / "p.html").read_text(encoding="utf-8")
    for absent in ('name="vlm"', "data-vlm", "Vision-model", "vision model", "wantVlm", ".vlm", STATEMENT_OF_LIMITS):
        assert absent not in text, absent
    assert text.count("<style>") == 1


def test_block_filter_and_limits_appear_only_when_applied(tmp_path: Path) -> None:
    run = applied_run(tmp_path)
    assert main(["review", str(run)]) == 0
    page = run / "review.html"
    text = page.read_text(encoding="utf-8")
    assert 'name="vlm"' in text
    values = re.findall(r'<input type="radio" name="vlm" value="([a-z]+)"( checked)?>', text)
    assert values == [("all", " checked"), ("flagged", ""), ("partly", ""), ("silent", ""), ("unchecked", "")]
    assert "model raised no warning flag, not verified" in text and "model raised nothing" not in text
    tags = card_tags(text)
    assert len(tags) == 3
    assert all(re.search(r' data-vlm="(flagged|partly|silent|unchecked)"', tag) for tag in tags)
    limits = html.escape(STATEMENT_OF_LIMITS, quote=True)
    must = re.search(r'<div class="must">(.*?)</div>', text, re.S)
    assert must and limits in must.group(1) and must.group(1).count("<p>") == 3
    for key in ("p001_fig01", "p001_fig02", "p001_fig03"):
        card = card_of(text, key)
        assert 'data-vlm="unchecked"' not in card  # every figure got an answer
        assert limits in card
    assert len(parse(page).scripts) == 1
    assert text.count("<script>") == 1 and text.count("<style>") == 2
    assert "wantVlm" in text
    assert_links_resolve(page)


def test_block_shows_verdict_differences_and_problems(tmp_path: Path) -> None:
    run = applied_run(tmp_path)
    text = write_review_page(run, tmp_path / "p.html").read_text(encoding="utf-8")
    card = card_of(text, "p001_fig01")
    assert 'data-vlm="flagged"' in card
    assert "Vision-model cross-check" in card and "needs_review" in card
    rows = re.findall(r"<tr>.*?</tr>", card, re.S)
    assert any("Retention time (min)" in row and "Elution volume (mL)" in row for row in rows)
    assert "vlm_axis_title_differs" in card and "vlm_checker_flagged" in card
    assert "fake server: no canned answer" in card
    assert "vision-model record" in card and "paper/vlm/p001_fig01.json" in card
    assert SILENT not in card
    # the model's flags stay out of the search text of the card
    search = re.search(r'data-search="([^"]*)"', card).group(1)
    assert "vlm_" not in search


def test_differences_fall_back_to_the_block_sentences_without_the_record(tmp_path: Path) -> None:
    run = applied_run(tmp_path)
    (run / "paper" / "vlm" / "p001_fig01.json").unlink()
    text = write_review_page(run, tmp_path / "p.html").read_text(encoding="utf-8")
    card = card_of(text, "p001_fig01")
    assert "<table" not in card
    assert html.escape("panel a, x axis: axis title differs (pipeline 'Retention time (min)', model 'Elution volume (mL)')") in card
    assert "vision-model record" not in card
    assert_links_resolve(tmp_path / "p.html")


def test_figures_without_an_answer_show_not_checked(tmp_path: Path) -> None:
    run = applied_run(tmp_path, drop=(("reader", "paper__p001_fig03"), ("checker", "paper__p001_fig03")))
    text = write_review_page(run, tmp_path / "p.html").read_text(encoding="utf-8")
    card = card_of(text, "p001_fig03")
    assert 'data-vlm="unchecked"' in card
    assert f"{NOT_CHECKED}: reader: no answer file; checker: no answer file" in card
    assert "raised nothing" not in card
    assert STATEMENT_OF_LIMITS not in card


def test_figure_without_a_block_on_an_applied_run_is_not_checked(tmp_path: Path) -> None:
    run = applied_run(tmp_path)
    path = run / "paper" / "metadata" / "p001_fig02.json"
    raw = path.read_bytes()
    meta = json.loads(raw)
    del meta[BLOCK_KEY]
    path.write_bytes(dump_metadata(meta, newline_of(raw)))
    card = card_of(write_review_page(run, tmp_path / "p.html").read_text(encoding="utf-8"), "p001_fig02")
    assert 'data-vlm="unchecked"' in card
    assert f"{NOT_CHECKED}: no answer was applied to this figure" in card


OK_CHECK = {"verdict": "ok", "contains_plot_data": "yes", "panels": [], "problems": [], "confidence": "high"}
AGREEING = reader_answer(reader_panel("a", x_title="Retention time (min)", x_ticks=["0", "5", "10"],
                                      series_labels=["PS 10k", "PS 20k"]))
NO_WARNING = "The vision model raised no warning flag. This is not a verification."


def test_silent_figure_says_it_is_not_verified(tmp_path: Path) -> None:
    run = applied_run(tmp_path, canned={FID: {"reader": AGREEING, "checker": OK_CHECK}})
    block = json.loads((run / "paper" / "metadata" / "p001_fig01.json").read_text(encoding="utf-8"))[BLOCK_KEY]
    assert block["checked"] == "yes" and block["flags"] == [] and block["unpaired"] == []
    card = card_of(write_review_page(run, tmp_path / "p.html").read_text(encoding="utf-8"), "p001_fig01")
    assert 'data-vlm="silent"' in card
    assert SILENT in card and html.escape(STATEMENT_OF_LIMITS) in card
    assert "Not applied" not in card and "Checked only in part" not in card


def test_one_part_missing_is_never_raised_nothing(tmp_path: Path) -> None:
    # the reader agrees and the checker never answered (a job stopped after the reader stage)
    run = applied_run(tmp_path, canned={FID: {"reader": AGREEING}}, drop=(("checker", FID),))
    block = json.loads((run / "paper" / "metadata" / "p001_fig01.json").read_text(encoding="utf-8"))[BLOCK_KEY]
    assert block["checked"] == "yes" and block["flags"] == []
    card = card_of(write_review_page(run, tmp_path / "p.html").read_text(encoding="utf-8"), "p001_fig01")
    assert 'data-vlm="partly"' in card
    assert "raised nothing" not in card and NO_WARNING not in card
    assert html.escape("Checked only in part: the checker's answer was not applied.") in card
    assert "checker: no answer file" in card and html.escape(STATEMENT_OF_LIMITS) in card
    report = (run / "vlm_report.md").read_text(encoding="utf-8")
    assert "## Figures checked only in part" in report
    assert f"- {FID}: checker: no answer file" in report
    assert re.search(r"^- of these checked only in part \(one part not applied, or a panel not paired\): [1-9]", report, re.M)


def test_unpaired_panel_is_named_and_never_raised_nothing(tmp_path: Path) -> None:
    # the reader's box overlaps the run's panel by less than IOU_MIN; title, scale and series count all differ
    far = reader_answer(reader_panel("", (0.0, 0.0, 0.2, 0.2), x_title="Something else", x_scale="log",
                                     series_labels=["x", "y", "z"]))
    run = applied_run(tmp_path, canned={FID: {"reader": far, "checker": OK_CHECK}})
    block = json.loads((run / "paper" / "metadata" / "p001_fig01.json").read_text(encoding="utf-8"))[BLOCK_KEY]
    assert block["flags"] == [] and block["verdict"] == "ok"
    assert block["unpaired"] == ["panel 1 of the reading: not paired with a panel of the run, nothing compared",
                                 "panel a: not paired with a panel of the model's reading, nothing compared"]
    card = card_of(write_review_page(run, tmp_path / "p.html").read_text(encoding="utf-8"), "p001_fig01")
    assert 'data-vlm="partly"' in card
    assert "raised nothing" not in card and NO_WARNING not in card
    assert html.escape("panel a: not paired with a panel of the model's reading, nothing compared") in card
    assert html.escape("Checked only in part: 2 panels could not be paired with the model's reading.") in card
    report = (run / "vlm_report.md").read_text(encoding="utf-8")
    # fig01 has 2, and the fake server's minimal answer (no panel) leaves the one panel of fig02 unpaired
    assert "- panels not paired, so nothing compared: 3 (in 2 figures)" in report
    assert f"- {FID}: panel 1 of the reading: not paired" in report


def test_raised_nothing_only_without_any_flag_or_finding(tmp_path: Path) -> None:
    # verdict minor_issues with named problems and no warning flag: the problems are listed, never "raised nothing"
    minor = {"verdict": "minor_issues", "contains_plot_data": "yes", "confidence": "high",
             "problems": ["the y axis has no title", "one tick label is unclear"],
             "panels": [{"panel_id": "a", "all_series_captured": "yes", "missing_series": [], "non_data_exported": [],
                         "bad_traces": [], "wrong_type": [], "label_problems": [],
                         "axis_problems": [{"axis": "x", "problem": "tick_values"}],
                         "panel_problems": ["plot_area_wrong"], "confidence": "medium"}]}
    run = applied_run(tmp_path, canned={FID: {"reader": AGREEING, "checker": minor}})
    card = card_of(write_review_page(run, tmp_path / "p.html").read_text(encoding="utf-8"), "p001_fig01")
    assert 'data-vlm="silent"' in card
    assert "Problems the checker named" in card and "the y axis has no title" in card
    assert SILENT not in card and NO_WARNING in card
    # an info flag alone: listed, and "no warning flag", not "nothing"
    titled = reader_answer(reader_panel("a", x_title="Retention time (min)", x_ticks=["0", "5", "10"],
                                        y_title="Signal", series_labels=["PS 10k", "PS 20k"]))
    run = applied_run(tmp_path / "info", canned={FID: {"reader": titled, "checker": OK_CHECK}})
    card = card_of(write_review_page(run, tmp_path / "p2.html").read_text(encoding="utf-8"), "p001_fig01")
    assert 'data-vlm="silent"' in card and "vlm_axis_title_seen" in card
    assert SILENT not in card and NO_WARNING in card


def test_vlm_state() -> None:
    fig = review_page._Figure(output_dir="paper", figure_key="k")
    state = review_page._vlm_state
    both = {"reader": {"state": "applied"}, "checker": {"state": "applied"}}
    assert state(fig) == "unchecked"
    fig.vlm = {}
    assert state(fig) == "unchecked"
    fig.vlm = {"checked": "rejected", "flags": [{"code": "vlm_checker_flagged", "severity": "warning"}]}
    assert state(fig) == "unchecked"
    fig.vlm = {"checked": "yes", "parts": both, "flags": [{"code": "vlm_axis_title_seen", "severity": "info"}]}
    assert state(fig) == "silent"
    fig.vlm = {"checked": "yes", "parts": both, "flags": [{"code": "vlm_axis_title_seen", "severity": "info"}, {"code": "vlm_scale_differs", "severity": "warning"}]}
    assert state(fig) == "flagged"
    fig.vlm = {"checked": "yes", "parts": both, "flags": "garbage"}
    assert state(fig) == "silent"
    fig.vlm = {"checked": "yes", "parts": {"reader": {"state": "applied"}, "checker": {"state": "no_answer"}}, "flags": []}
    assert state(fig) == "partly"
    fig.vlm = {"checked": "yes", "flags": []}  # parts not recorded: not shown as both applied
    assert state(fig) == "partly"
    fig.vlm = {"checked": "yes", "parts": both, "flags": [], "unpaired": ["panel p1: not paired"]}
    assert state(fig) == "partly"
    fig.vlm = {"checked": "yes", "parts": {"reader": {"state": "rejected"}, "checker": {"state": "applied"}},
               "flags": [{"code": "vlm_checker_flagged", "severity": "warning"}]}
    assert state(fig) == "flagged"


def test_malformed_block_keeps_the_card(tmp_path: Path) -> None:
    run = applied_run(tmp_path)
    path = run / "paper" / "metadata" / "p001_fig01.json"
    raw = path.read_bytes()
    meta = json.loads(raw)
    meta[BLOCK_KEY] = "garbage"
    path.write_bytes(dump_metadata(meta, newline_of(raw)))
    card = card_of(write_review_page(run, tmp_path / "p.html").read_text(encoding="utf-8"), "p001_fig01")
    assert "Synthetic figure 1." in card
    assert "Vision-model cross-check block has an unexpected structure" in card
    assert 'data-vlm="unchecked"' in card
    assert "<table" not in card


def test_malformed_block_without_the_stage_adds_nothing(tmp_path: Path) -> None:
    run = applied_run(tmp_path)
    path = run / "paper" / "metadata" / "p001_fig01.json"
    raw = path.read_bytes()
    meta = json.loads(raw)
    meta[BLOCK_KEY] = "garbage"
    path.write_bytes(dump_metadata(meta, newline_of(raw)))
    (run / "vlm" / "vlm_manifest.json").unlink()
    text = write_review_page(run, tmp_path / "p.html").read_text(encoding="utf-8")
    assert "Synthetic figure 1." in card_of(text, "p001_fig01")
    for absent in ("Vision-model", "data-vlm", 'name="vlm"', STATEMENT_OF_LIMITS):
        assert absent not in text, absent


def test_model_text_is_escaped_and_bidi_controls_removed(tmp_path: Path) -> None:
    hostile = reader_answer(reader_panel("a", x_title='<script>alert(1)</script>‮"x', x_ticks=["0", "5", "10"],
                                         series_labels=["PS 10k", "PS 20k"]))
    run = applied_run(tmp_path, canned={FID: {"reader": hostile}})
    page = write_review_page(run, tmp_path / "p.html")
    text = page.read_text(encoding="utf-8")
    assert "&lt;script&gt;alert(1)&lt;/script&gt;&quot;x" in text
    assert "‮" not in text
    assert len(parse(page).scripts) == 1


def test_page_after_remove_equals_page_before_apply(tmp_path: Path) -> None:
    run = small_run(tmp_path / "run")
    build(run, tmp_path / "b", job_folder=False)
    ans = fake_answers(tmp_path / "b", tmp_path / "ans", canned={FID: {"reader": READING}})
    before = write_review_page(run, tmp_path / "before.html").read_bytes()
    apply_answers(run, ans)
    during = write_review_page(run, tmp_path / "during.html").read_bytes()
    assert during != before
    remove_answers(run)
    assert write_review_page(run, tmp_path / "after.html").read_bytes() == before
