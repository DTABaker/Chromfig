"""Tests of the HTML review page, on small run folders built by hand (no PDFs needed)."""

from __future__ import annotations

import csv
import json
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Optional
from urllib.parse import unquote, urlsplit

import pytest

from chromfig import cli
from chromfig import review_page
from chromfig.cli import main
from chromfig.export import SUMMARY_COLUMNS
from chromfig.review_page import AUDIT_SENTENCE, NUMBERS_SENTENCE, write_review_page

PNG = b"\x89PNG\r\n\x1a\n"  # existence is all the page needs; it never decodes images


class _Page(HTMLParser):
    """Collects cards (id, group, text) and every href/src of a page."""

    def __init__(self) -> None:
        super().__init__()
        self.refs: list[tuple[str, str, str]] = []
        self.cards: list[dict[str, str]] = []
        self.scripts: list[str] = []
        self._in_script = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        values = {key: value or "" for key, value in attrs}
        for key in ("href", "src"):
            if key in values:
                self.refs.append((tag, key, values[key]))
        if tag == "article":
            self.cards.append({"id": values.get("id", ""), "group": values.get("data-group", ""), "search": values.get("data-search", "")})
        self._in_script = tag == "script"

    def handle_endtag(self, tag: str) -> None:
        self._in_script = False

    def handle_data(self, data: str) -> None:
        if self._in_script:
            self.scripts.append(data)


def parse(path: Path) -> _Page:
    page = _Page()
    page.feed(path.read_text(encoding="utf-8"))
    page.close()
    return page


def add_figure(
    run: Path,
    folder: str,
    key: str,
    *,
    status: str = "digitized",
    review: bool = False,
    reasons: tuple[str, ...] = (),
    n_error: int = 0,
    n_warning: int = 0,
    page: int = 1,
    caption: str = "Fig. 1. A chromatogram.",
    pdf: Optional[str] = None,
    overlay: bool = True,
    metadata: bool = True,
    panels: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Write the files of one figure the way export.py lays them out; return its summary row."""
    root = run / folder
    for sub in ("figures", "overlays", "data", "metadata"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    (root / "figures" / f"{key}.png").write_bytes(PNG)
    outputs: dict[str, Optional[str]] = {"figure_png": f"{folder}/figures/{key}.png", "csv": None, "overlay": None}
    if overlay:
        (root / "overlays" / f"{key}_overlay.png").write_bytes(PNG)
        outputs["overlay"] = f"{folder}/overlays/{key}_overlay.png"
    if status in ("digitized", "partial"):
        (root / "data" / f"{key}.csv").write_text("figure_key,x,y\n", encoding="utf-8")
        outputs["csv"] = f"{folder}/data/{key}.csv"
    outputs["metadata"] = f"{folder}/metadata/{key}.json"
    pdf_name = pdf or f"{folder}.pdf"
    if metadata:
        meta = {
            "status": status,
            "status_reason": "" if status == "digitized" else f"reason for {status}",
            "review_recommended": review,
            "review_reasons": list(reasons),
            "audit": {"enabled": True},
            "source": {"pdf_file_name": pdf_name},
            "figure": {"figure_key": key, "page": page, "figure_label": f"Fig. {key[-1]}", "caption": caption},
            "classification": {"label": "chromatogram", "subtype": None, "score": 0.9},
            "panels": panels if panels is not None else [
                {"panel_id": "main", "printed_label": None, "classification": {"label": "chromatogram", "subtype": None},
                 "outcome": {"state": "digitized" if status == "digitized" else "failed", "reason": ""}, "audit": None, "flags": [], "axes": [], "series": []}
            ],
            "flags": [],
            "outputs": outputs,
        }
        (root / "metadata" / f"{key}.json").write_text(json.dumps(meta), encoding="utf-8")
    return {
        "pdf_file": pdf_name, "output_dir": folder, "figure_key": key, "page": page, "figure_label": f"Fig. {key[-1]}",
        "status": status, "review_recommended": "yes" if review else "no",
        "review_reasons": ";".join(r.rsplit(": ", 1)[-1] for r in reasons), "class_label": "chromatogram",
        "n_warning_flags": n_warning, "n_error_flags": n_error, "flags": "",
        "figure_png": outputs["figure_png"], "csv": outputs["csv"] or "", "metadata": outputs["metadata"], "overlay": outputs["overlay"] or "",
    }


def write_summary(run: Path, rows: list[dict[str, Any]], manifest: Optional[dict[str, Any]] = None) -> None:
    with (run / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SUMMARY_COLUMNS), lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    data = manifest or {"n_pdfs": len({r["output_dir"] for r in rows}), "n_figures": len(rows), "pdfs": [], "run": {}}
    (run / "run_manifest.json").write_text(json.dumps(data), encoding="utf-8")


def assert_links_resolve(page_path: Path) -> list[tuple[str, str, str]]:
    refs = [ref for ref in parse(page_path).refs if not ref[2].startswith("#")]
    for tag, attribute, value in refs:
        parts = urlsplit(value)
        assert not parts.scheme and not parts.netloc, f"{tag} {attribute}={value} is not relative"
        assert (page_path.parent / unquote(parts.path)).is_file(), f"{tag} {attribute}={value} does not resolve"
    return refs


@pytest.fixture
def mixed_run(tmp_path: Path) -> Path:
    run = tmp_path / "run"
    run.mkdir()
    rows = [
        add_figure(run, "paper", "p001_fig1", status="digitized"),
        add_figure(run, "paper", "p002_fig2", status="partial", review=True, reasons=("panel main, y axis: calibration_failed",), n_warning=3, page=2),
        add_figure(run, "paper", "p003_fig3", status="failed", page=3),
        add_figure(run, "paper", "p004_fig4", status="partial", review=True, reasons=("panel main, series s1: audit_series_on_frame",), n_error=1, n_warning=1, page=4),
        add_figure(run, "paper", "p005_fig5", status="unsupported", page=5),
        add_figure(run, "paper", "p006_fig6", status="partial", review=True, reasons=("figure: caption_match_uncertain",), n_warning=5, page=6),
    ]
    write_summary(run, rows)
    return run


def test_cards_are_ordered_review_first_by_errors_then_warnings(mixed_run: Path) -> None:
    page = parse(write_review_page(mixed_run))
    order = [card["search"].split()[2] for card in page.cards]
    assert order == ["p004_fig4", "p006_fig6", "p002_fig2", "p001_fig1", "p003_fig3", "p005_fig5"]
    assert [card["group"] for card in page.cards] == ["review", "review", "review", "clean", "nodata", "nodata"]


def test_review_reasons_use_plain_flag_descriptions_with_the_code(mixed_run: Path) -> None:
    text = write_review_page(mixed_run).read_text(encoding="utf-8")
    assert "The series is a straight line on the plot frame or an axis line, not data." in text
    assert '<code class="code sev-error" title="error">audit_series_on_frame</code>' in text


def test_required_sentences_and_no_remote_resource(mixed_run: Path) -> None:
    path = write_review_page(mixed_run)
    text = path.read_text(encoding="utf-8")
    assert NUMBERS_SENTENCE in text and AUDIT_SENTENCE in text
    assert "digitized estimates" in NUMBERS_SENTENCE and "not the original measurements" in NUMBERS_SENTENCE
    assert "warning layer" in AUDIT_SENTENCE and "does not mean the figure is correct" in AUDIT_SENTENCE
    assert "http://" not in text and "https://" not in text
    assert not re.search(r"<(link|iframe|object|embed)\b", text) and not re.search(r"<script[^>]*\bsrc=", text)
    assert "data:image" not in text
    page = parse(path)
    assert all(ref[0] != "img" or 'loading="lazy"' in text for ref in page.refs)
    assert len([r for r in page.refs if r[0] == "img"]) == 12  # crop and overlay of six figures


def test_every_link_and_image_resolves(mixed_run: Path) -> None:
    refs = assert_links_resolve(write_review_page(mixed_run))
    assert {value.rsplit("/", 1)[-1] for _, _, value in refs} >= {"p001_fig1.csv", "p001_fig1.json", "p001_fig1.png", "p001_fig1_overlay.png"}


def test_escaping_of_captions_and_quoting_of_hostile_file_names(tmp_path: Path) -> None:
    run = tmp_path / "out dir"
    run.mkdir()
    folder = "[289] 10.1016j.chroma.2014.12.022"
    row = add_figure(run, folder, "p001_fig1", caption='Fig. 1. <script>alert("x")</script> & <b>bold</b>', pdf=f"{folder}.pdf")
    write_summary(run, [row])
    path = write_review_page(run)
    text = path.read_text(encoding="utf-8")
    assert "<script>alert" not in text and "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;" in text
    assert "<b>bold</b>" not in text
    assert "%5B289%5D%2010.1016j.chroma.2014.12.022/data/p001_fig1.csv" in text
    assert f'href="{folder}' not in text  # never an unquoted bracket or space in a URL
    assert len(parse(path).scripts) == 1  # only the page's own filter script
    assert_links_resolve(path)


def test_missing_overlay_and_missing_metadata_are_reported(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    rows = [add_figure(run, "paper", "p001_fig1", overlay=False), add_figure(run, "paper", "p002_fig2", metadata=False, page=2)]
    rows[0]["overlay"] = "paper/overlays/p001_fig1_overlay.png"  # listed in the summary, but not on disk
    write_summary(run, rows)
    path = write_review_page(run)
    text = path.read_text(encoding="utf-8")
    assert "Overlay image not found: paper/overlays/p001_fig1_overlay.png" in text
    assert "Overlay not available" in text
    assert "Metadata JSON not found: paper/metadata/p002_fig2.json" in text
    assert "the caption, the panels and the full review reasons are not available" in text
    assert len(parse(path).cards) == 2
    assert_links_resolve(path)


def test_run_without_summary_is_rebuilt_from_metadata(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    add_figure(run, "paper", "p001_fig1", status="partial", review=True, reasons=("panel main: no_series_found",))
    text = write_review_page(run).read_text(encoding="utf-8")
    assert "summary.csv not found" in text and "run_manifest.json not found" in text
    assert "Axes were found but no data series could be recovered." in text


def test_empty_run(tmp_path: Path) -> None:
    run = tmp_path / "empty"
    run.mkdir()
    write_summary(run, [], {"n_pdfs": 1, "n_figures": 0, "pdfs": [{"file_name": "blank.pdf", "n_figures": 0, "status_counts": {}}], "run": {}})
    path = write_review_page(run)
    text = path.read_text(encoding="utf-8")
    assert "No figure was found in this run folder" in text and "blank.pdf" in text
    assert parse(path).cards == []


def test_missing_run_folder_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        write_review_page(tmp_path / "nothing here")


def test_folder_run_with_two_pdfs(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    rows = [
        add_figure(run, "[2] Beta 2020", "p001_fig1", pdf="[2] Beta 2020.pdf"),
        add_figure(run, "[1] Alpha 2019", "p003_fig2", pdf="[1] Alpha 2019.pdf", page=3),
        add_figure(run, "[1] Alpha 2019", "p001_fig1", pdf="[1] Alpha 2019.pdf"),
    ]
    manifest = {"n_pdfs": 2, "n_figures": 3, "run": {}, "pdfs": [
        {"file_name": "[2] Beta 2020.pdf", "n_figures": 1, "status_counts": {"digitized": 1}},
        {"file_name": "[1] Alpha 2019.pdf", "n_figures": 2, "status_counts": {"digitized": 2}},
    ]}
    write_summary(run, rows, manifest)
    path = write_review_page(run)
    cards = parse(path).cards
    assert [card["search"].split(".pdf")[0] for card in cards] == ["[1] alpha 2019", "[1] alpha 2019", "[2] beta 2020"]
    assert "p001_fig1" in cards[0]["search"] and "p003_fig2" in cards[1]["search"]
    assert "Per PDF (2)" in path.read_text(encoding="utf-8")
    assert_links_resolve(path)


def test_page_elsewhere_links_back_into_the_run(mixed_run: Path, tmp_path: Path) -> None:
    path = write_review_page(mixed_run, tmp_path / "pages" / "mine.html")
    assert path == tmp_path / "pages" / "mine.html"
    assert any(value.startswith("../run/") for _, _, value in parse(path).refs)
    assert_links_resolve(path)


def test_output_is_deterministic(mixed_run: Path, tmp_path: Path) -> None:
    first = write_review_page(mixed_run).read_bytes()
    second = write_review_page(mixed_run).read_bytes()
    assert first == second
    copy = tmp_path / "copy"
    copy.mkdir()
    write_review_page(mixed_run, copy / "review.html")
    assert (copy / "review.html").read_bytes() != first  # links differ, as they must for another folder


def test_filter_controls_are_hidden_without_javascript(mixed_run: Path) -> None:
    text = write_review_page(mixed_run).read_text(encoding="utf-8")
    assert '<div id="filters" hidden>' in text and "<noscript>" in text
    for value in ("all", "review", "clean", "nodata"):
        assert f'value="{value}"' in text


def test_review_command_writes_the_page_and_prints_its_path(mixed_run: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["review", str(mixed_run)]) == 0
    assert capsys.readouterr().out.strip() == str(mixed_run / "review.html")
    target = tmp_path / "elsewhere.html"
    assert main(["review", str(mixed_run), "-o", str(target)]) == 0
    assert target.is_file() and capsys.readouterr().out.strip() == str(target)
    with pytest.raises(SystemExit) as excinfo:
        main(["review", str(tmp_path / "missing run")])
    assert excinfo.value.code == 2


def _fake_run(monkeypatch: pytest.MonkeyPatch, calls: list[Path], error: Optional[Exception] = None) -> None:
    monkeypatch.setattr(cli, "process_paths", lambda paths, out, cfg, **kw: {"x.pdf": []})

    def writer(run_dir: Any, output: Any = None) -> Path:
        calls.append(Path(run_dir))
        if error is not None:
            raise error
        return Path(run_dir) / "review.html"

    monkeypatch.setattr(review_page, "write_review_page", writer)


def test_run_writes_the_page_unless_told_not_to(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    calls: list[Path] = []
    _fake_run(monkeypatch, calls)
    assert main(["run", str(pdf), "-o", str(tmp_path / "out"), "--no-ocr"]) == 0
    assert calls == [tmp_path / "out"]
    assert main(["run", str(pdf), "-o", str(tmp_path / "out"), "--no-ocr", "--no-review-page"]) == 0
    assert calls == [tmp_path / "out"]
    assert capsys.readouterr().out == "", "run keeps stdout empty; the page path is logged"


def test_a_failing_page_does_not_change_the_run_exit_code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    calls: list[Path] = []
    _fake_run(monkeypatch, calls, error=OSError("disk full"))
    with caplog.at_level("WARNING", logger="chromfig.cli"):
        assert main(["run", str(pdf), "-o", str(tmp_path / "out"), "--no-ocr"]) == 0
    assert calls and "review page not written: OSError: disk full" in caplog.text


def test_metadata_with_unexpected_structure_does_not_stop_the_page(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    rows = [add_figure(run, "paper", f"p00{i}_fig{i}", page=i) for i in range(1, 5)]
    write_summary(run, rows)
    edits = [{"panels": ["a string", 3]}, {"source": "text", "classification": ["x"]}, {"outputs": "x", "review_reasons": "one"},
             {"panels": [{"panel_id": "p", "audit": {"panel_flags": "x", "series_flags": {"s1": 5}}}]}]
    for row, edit in zip(rows, edits):
        path = run / row["metadata"]
        meta = json.loads(path.read_text(encoding="utf-8"))
        meta.update(edit)
        path.write_text(json.dumps(meta), encoding="utf-8")
    path = write_review_page(run)
    assert len(parse(path).cards) == 4
    assert_links_resolve(path)


def test_review_command_reports_an_unwritable_output_without_a_traceback(mixed_run: Path, tmp_path: Path) -> None:
    folder = tmp_path / "a folder"
    folder.mkdir()
    with pytest.raises(SystemExit) as excinfo:
        main(["review", str(mixed_run), "-o", str(folder)])
    assert excinfo.value.code == 2


def test_low_confidence_reason_reads_as_a_count_of_points(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    reasons = ("panel main, series s1: low_confidence points (3 of 9)",)
    write_summary(run, [add_figure(run, "paper", "p001_fig1", status="partial", review=True, reasons=reasons)])
    text = write_review_page(run).read_text(encoding="utf-8")
    assert "(3 of 9 points)" in text and "points (" not in text


# --- round 6: all warnings on every card, messages, grouping, bidirectional controls ------------------


def _panel(panel_id: str, series_flags: dict[str, list[dict[str, Any]]], panel_flags: Optional[list[dict[str, Any]]] = None) -> dict[str, Any]:
    return {
        "panel_id": panel_id, "printed_label": None, "classification": {"label": "chromatogram", "subtype": None},
        "outcome": {"state": "digitized", "reason": ""}, "audit": None, "flags": panel_flags or [], "axes": [],
        "series": [{"series_id": sid, "flags": flags} for sid, flags in series_flags.items()],
    }


def _flag(code: str, severity: str, message: str) -> dict[str, Any]:
    return {"code": code, "severity": severity, "message": message, "scope": "series", "details": {}}


def _block(text: str, heading: str) -> str:
    start = text.index(heading)
    return text[start:text.index("</div>", start)]


def test_a_card_without_review_reasons_still_lists_its_warnings_with_their_messages(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    clipped = _flag("curve_clipped_at_plot_limit", "warning", "Series s1 reaches the top of the plot frame between x = 12.1 and 12.4 min.")
    note = _flag("series_label_missing", "info", "A recovered series has no label.")
    row = add_figure(run, "paper", "p001_fig1", panels=[_panel("main", {"s1": [clipped, note]})])
    write_summary(run, [row])
    text = write_review_page(run).read_text(encoding="utf-8")
    block = _block(text, "Warnings on this figure")
    assert "curve_clipped_at_plot_limit" in block and "between x = 12.1 and 12.4 min" in block
    assert "panel main: series s1" in block
    assert "series_label_missing" not in block  # notes (info) are not warnings
    assert "Why review is recommended" not in text


def test_review_reasons_are_grouped_by_code_and_show_the_flag_messages(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    gap = lambda where: _flag("occlusion_gap", "warning", f"Columns hidden in {where}.")  # noqa: E731
    panels = [_panel("a", {"s1": [gap("a s1")], "s2": [gap("a s2")]}), _panel("b", {"s1": [gap("b s1")]})]
    reasons = ("panel a, series s1: occlusion_gap", "panel a, series s2: occlusion_gap", "panel b, series s1: occlusion_gap")
    write_summary(run, [add_figure(run, "paper", "p001_fig1", status="partial", review=True, reasons=reasons, panels=panels)])
    text = write_review_page(run).read_text(encoding="utf-8")
    block = _block(text, "Why review is recommended")
    assert block.count(">occlusion_gap</code>") == 1
    assert "panel a: series s1, s2; panel b: series s1" in block
    for where in ("a s1", "a s2", "b s1"):
        assert f"Columns hidden in {where}." in block
    assert "Other warnings on this figure" not in text  # every warning is already a review reason


def test_warnings_that_are_not_reasons_are_listed_beside_the_reasons(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    panels = [_panel("a", {"s1": [_flag("occlusion_gap", "warning", "gap"), _flag("curve_clipped_at_plot_limit", "warning", "clipped at the top")]})]
    reasons = ("panel a, series s1: occlusion_gap",)
    write_summary(run, [add_figure(run, "paper", "p001_fig1", status="partial", review=True, reasons=reasons, panels=panels)])
    text = write_review_page(run).read_text(encoding="utf-8")
    other = _block(text, "Other warnings on this figure")
    assert "curve_clipped_at_plot_limit" in other and "clipped at the top" in other and "occlusion_gap" not in other


def test_summary_only_figure_lists_warning_codes_that_are_not_reasons(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    row = add_figure(run, "paper", "p001_fig1", metadata=False)
    row["flags"] = "curve_clipped_at_plot_limit;multi_panel"
    write_summary(run, [row])
    text = write_review_page(run).read_text(encoding="utf-8")
    block = _block(text, "Warnings on this figure")
    assert "curve_clipped_at_plot_limit" in block and "multi_panel" not in block


def test_bidirectional_controls_from_the_pdf_are_removed_from_the_page(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    controls = "\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
    flag = _flag("curve_clipped_at_plot_limit", "warning", f"Series labelled \u202ePS 35k\u202c reaches the frame.")
    row = add_figure(run, "paper\u2067x", "p001_fig1", caption=f"Fig. 1. \u202eTHF\u202c gradient{controls}", panels=[_panel("main", {"s1": [flag]})])
    write_summary(run, [row])
    text = write_review_page(run).read_text(encoding="utf-8")
    assert not any(ch in text for ch in controls)
    assert "Fig. 1. THF gradient" in text and "Series labelled PS 35k reaches the frame." in text
    meta = json.loads((run / "paper\u2067x" / "metadata" / "p001_fig1.json").read_text(encoding="utf-8"))
    assert "\u202e" in meta["figure"]["caption"]  # the run's own files are left as read
