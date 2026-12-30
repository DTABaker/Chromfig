"""Tests for pdfio and figures: synthetic known answers, invariants and real-paper checks.

Synthetic PDFs are built in a temporary directory so that expected geometry is known
exactly. Real-paper checks read the read-only corpus and are skipped when it is absent.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pymupdf
import pytest
from PIL import Image

from chromfig.figures import FigureConfig, locate_figures, pdf_tokens_for_figure, render_figure
from chromfig.flags import FLAG_DEFINITIONS
from chromfig.models import FigureCandidate, TextToken
from chromfig.pdfio import PdfIoConfig, _Piece, _cluster_rows, open_pdf, page_images, page_text_lines, page_words, pdf_provenance

PAGE_W, PAGE_H = 595.0, 794.0
SENTENCE = (
    "The polymer samples were separated at critical conditions and the elution volume was recorded "
    "for every injection in the series of measurements reported in this section of the paper. "
)
BODY = SENTENCE * 40


def _png(width: int = 400, height: int = 300, seed: int = 1) -> bytes:
    """A noisy image, so that image regions have ink and cannot be confused with a blank page."""
    rng = np.random.default_rng(seed)
    data = (rng.random((height, width, 3)) * 200 + 40).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(data).save(buffer, format="PNG")
    return buffer.getvalue()


def _new_page(doc: pymupdf.Document, width: float = PAGE_W, height: float = PAGE_H) -> pymupdf.Page:
    return doc.new_page(width=width, height=height)


def _add_image(page: pymupdf.Page, rect: tuple[float, float, float, float], seed: int = 1, px: tuple[int, int] = (400, 300)) -> None:
    page.insert_image(pymupdf.Rect(rect), stream=_png(px[0], px[1], seed), keep_proportion=False)


def _add_text(
    page: pymupdf.Page, rect: tuple[float, float, float, float], text: str, fontsize: float = 9.0, fontname: str = "helv"
) -> None:
    """Fill a rectangle with word-wrapped text, truncating at the bottom (filler text may overflow)."""
    x0, y0, x1, y1 = rect
    leading = 1.15 * fontsize
    y = y0 + fontsize
    words = text.split()
    while words and y <= y1:
        line = words.pop(0)
        while words and pymupdf.get_text_length(f"{line} {words[0]}", fontname=fontname, fontsize=fontsize) <= x1 - x0:
            line = f"{line} {words.pop(0)}"
        page.insert_text((x0, y), line, fontsize=fontsize, fontname=fontname)
        y += leading


def _add_columns(
    page: pymupdf.Page,
    y0: float,
    y1: float,
    text: str = BODY,
    x_left: float = 40.0,
    x_right: float = 555.0,
    gutter: float = 18.0,
    fontsize: float = 9.0,
) -> None:
    """Fill two text columns between y0 and y1."""
    mid = 0.5 * (x_left + x_right)
    _add_text(page, (x_left, y0, mid - gutter / 2, y1), text, fontsize)
    _add_text(page, (mid + gutter / 2, y0, x_right, y1), text, fontsize)


def _save(doc: pymupdf.Document, directory: Path, name: str = "doc.pdf") -> Path:
    path = directory / name
    doc.save(path)
    doc.close()
    return path


def _locate(path: Path, cfg: FigureConfig | None = None, ocr=None) -> tuple[pymupdf.Document, list[FigureCandidate]]:
    doc = open_pdf(path)
    return doc, locate_figures(doc, path, cfg or FigureConfig(), ocr=ocr)


def _codes(cand: FigureCandidate) -> set[str]:
    return {flag.code for flag in cand.flags}


def _bbox_close(actual: tuple[float, ...], expected: tuple[float, ...], tolerance: float) -> bool:
    return all(abs(a - e) <= tolerance for a, e in zip(actual, expected))


def _contains(outer: tuple[float, ...], inner: tuple[float, ...], tolerance: float = 1.0) -> bool:
    return (
        outer[0] <= inner[0] + tolerance
        and outer[1] <= inner[1] + tolerance
        and outer[2] >= inner[2] - tolerance
        and outer[3] >= inner[3] - tolerance
    )


# ---------------------------------------------------------------------------
# pdfio
# ---------------------------------------------------------------------------


def test_open_pdf_and_provenance_on_hostile_path(tmp_path: Path) -> None:
    doc = pymupdf.open()
    _add_text(_new_page(doc), (40, 40, 500, 200), "Hello text in a document.")
    weird_dir = tmp_path / "a dir with [brackets]"
    weird_dir.mkdir()
    path = _save(doc, weird_dir, "[319] c5py 00278h.pdf")
    opened = open_pdf(path)
    assert opened.page_count == 1
    opened.close()
    info = pdf_provenance(path)
    assert info["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert info["page_count"] == 1
    assert info["size_bytes"] == path.stat().st_size


def test_open_pdf_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        open_pdf(tmp_path / "missing [1].pdf")


def test_text_lines_split_columns_and_build_reading_lines(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = _new_page(doc)
    _add_columns(page, 50, 400)
    path = _save(doc, tmp_path)
    opened = open_pdf(path)
    lines = page_text_lines(opened[0])
    assert len(lines) > 20
    # No line may cross the gutter (the centre of the page).
    centre = PAGE_W / 2
    crossing = [ln for ln in lines if ln.bbox_pt[0] < centre - 20 and ln.bbox_pt[2] > centre + 20]
    assert crossing == []
    # Lines are whitespace-normalised and carry the font size.
    assert all("  " not in ln.text for ln in lines)
    assert abs(np.median([ln.size for ln in lines]) - 9.0) < 0.2


def test_text_lines_keep_superscripts_on_their_line(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = _new_page(doc)
    baseline = 200.0
    page.insert_text((50, baseline), "The 1H NMR spectrum shows", fontsize=10)
    page.insert_text((175, baseline - 3.6), "13", fontsize=7)
    page.insert_text((183, baseline), "C signals at low field.", fontsize=10)
    path = _save(doc, tmp_path)
    lines = page_text_lines(open_pdf(path)[0])
    assert len(lines) == 1
    assert "13C" in lines[0].text.replace(" ", "")


def test_oversized_stray_glyph_does_not_swallow_neighbouring_lines() -> None:
    """Regression ([28] Fig. 2): one huge glyph in a hidden OCR layer must not pull axis labels and the caption into its row."""
    cfg = PdfIoConfig()

    def piece(text: str, x0: float, baseline: float, size: float, script: bool = False) -> _Piece:
        return _Piece(text, x0, baseline - size, x0 + 0.5 * size * len(text), baseline, baseline, size, "F", False, 0)

    pieces = [
        piece("-", 341.3, 492.0, 66.9),
        piece("3,5", 202.8, 501.2, 6.4),
        piece("Retention", 207.8, 509.8, 6.6),
        piece("Calibration", 116.4, 529.7, 8.2),
        piece("curves", 160.8, 529.7, 8.2),
    ]
    rows = _cluster_rows(pieces, cfg)
    by_text = {piece.text: row for row in rows for piece in row}
    assert len(by_text["-"]) == 1, "nothing may join the row of the oversized glyph"
    assert {p.text for p in by_text["Calibration"]} == {"Calibration", "curves"}


def test_superscripts_still_join_their_base_within_the_size_limit() -> None:
    def piece(text: str, x0: float, baseline: float, size: float) -> _Piece:
        return _Piece(text, x0, baseline - size, x0 + 0.5 * size * len(text), baseline, baseline, size, "F", False, 0)

    rows = _cluster_rows([piece("10", 100.0, 200.0, 8.0), piece("4", 108.0, 197.0, 5.0)], PdfIoConfig())
    assert len(rows) == 1 and {p.text for p in rows[0]} == {"10", "4"}


def test_text_lines_in_display_coordinates_on_rotated_page(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = _new_page(doc, 400, 600)
    page.insert_text((50, 100), "Upright words here", fontsize=12)
    page.set_rotation(90)
    path = _save(doc, tmp_path)
    opened = open_pdf(path)
    lines = page_text_lines(opened[0])
    assert len(lines) == 1
    # Displayed page is 600 wide; an upright point (x, y) lands at (600 - y, x).
    x0, y0, x1, y1 = lines[0].bbox_pt
    assert lines[0].rotation == 270  # the text now reads top to bottom on the displayed page
    assert 480 < x0 < 520 and x1 < 520
    assert 45 < y0 < 55 and y1 > 90


def test_page_words_marks_superscripts_and_rotation(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = _new_page(doc)
    page.insert_text((100, 300), "10", fontsize=10)
    page.insert_text((111.5, 296.4), "4", fontsize=7)
    page.insert_text((200, 300), "M", fontsize=10)
    page.insert_text((209.5, 302.5), "w", fontsize=7)
    page.insert_text((300, 400), "Signal", fontsize=10, rotate=90)
    path = _save(doc, tmp_path)
    words = page_words(open_pdf(path)[0])
    texts = {w.text: w for w in words}
    assert "10^4" in texts
    assert "M_w" in texts
    assert texts["Signal"].rotation == 90


def test_annotation_stamp_images_are_ignored(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = _new_page(doc)
    page.add_stamp_annot(pymupdf.Rect(100, 100, 400, 300), stamp=pymupdf.STAMP_Draft)
    path = _save(doc, tmp_path)
    opened = open_pdf(path)
    assert page_images(opened[0]) == []


# ---------------------------------------------------------------------------
# Locating figures: layouts
# ---------------------------------------------------------------------------


def test_side_by_side_figures_in_two_columns_bind_their_captions(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = _new_page(doc)
    _add_columns(page, 340, 760)
    _add_image(page, (40, 60, 280, 240), seed=1)
    _add_image(page, (315, 60, 555, 240), seed=2)
    _add_text(page, (40, 246, 285, 290), "Fig. 1. Critical diagram of molar mass versus elution volume on the Nucleosil column.", 8)
    _add_text(page, (315, 246, 555, 290), "Fig. 2. Chromatograms of the fractions collected at the critical point of adsorption.", 8)
    path = _save(doc, tmp_path)
    opened, cands = _locate(path)
    assert [c.figure_key for c in cands] == ["p001_fig01", "p001_fig02"]
    assert _bbox_close(cands[0].bbox_pt, (40, 60, 280, 240), 2.0)
    assert _bbox_close(cands[1].bbox_pt, (315, 60, 555, 240), 2.0)
    assert cands[0].caption.startswith("Fig. 1.") and "Nucleosil" in cands[0].caption
    assert cands[1].figure_label == "Fig. 2" and cands[1].figure_number == "2"
    assert all(c.storage == "raster_embedded" and c.n_images == 1 for c in cands)
    assert not _codes(cands[0]) & {"no_caption_found", "caption_match_uncertain"}


def test_full_width_figure_and_column_figure_on_one_page(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = _new_page(doc)
    _add_text(page, (40, 40, 555, 110), BODY, 9)
    _add_image(page, (60, 120, 540, 320), seed=3)
    _add_text(page, (40, 326, 555, 360), "Figure 1. Overlay of SEC and LCCC chromatograms of the samples, with detection by ELSD at 40 C.", 8)
    _add_columns(page, 370, 500)
    _add_image(page, (40, 510, 285, 690), seed=4)
    _add_text(page, (40, 696, 285, 740), "Figure 2. Calibration curve of the column set with polystyrene standards.", 8)
    _add_text(page, (315, 510, 555, 760), BODY, 9)
    path = _save(doc, tmp_path)
    _, cands = _locate(path)
    assert [c.figure_number for c in cands] == ["1", "2"]
    assert _bbox_close(cands[0].bbox_pt, (60, 120, 540, 320), 2.0)
    assert _bbox_close(cands[1].bbox_pt, (40, 510, 285, 690), 2.0)


def test_figure_with_several_images_and_one_caption_is_one_figure(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = _new_page(doc)
    _add_columns(page, 340, 760)
    _add_image(page, (60, 60, 280, 200), seed=5)
    _add_image(page, (300, 60, 520, 200), seed=6)
    _add_image(page, (60, 208, 280, 260), seed=7)
    _add_text(page, (40, 268, 555, 300), "Fig. 3. Panels (a), (b) and (c) of the separation under critical conditions.", 8)
    path = _save(doc, tmp_path)
    _, cands = _locate(path)
    assert len(cands) == 1
    assert cands[0].figure_number == "3"
    assert _bbox_close(cands[0].bbox_pt, (60, 60, 520, 260), 2.0)
    assert cands[0].n_images == 3


def test_caption_above_figure_for_scheme(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = _new_page(doc)
    _add_text(page, (40, 60, 555, 90), "Scheme 1. Synthesis of the block copolymer by anionic polymerization.", 9)
    _add_image(page, (120, 96, 480, 300), seed=8)
    _add_columns(page, 320, 760)
    path = _save(doc, tmp_path)
    _, cands = _locate(path)
    assert len(cands) == 1
    assert cands[0].figure_key == "p001_scheme01"
    assert cands[0].is_scheme
    assert _bbox_close(cands[0].bbox_pt, (120, 96, 480, 300), 2.0)


def test_stacked_figures_each_above_its_caption(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = _new_page(doc)
    _add_image(page, (100, 50, 500, 250), seed=9)
    _add_text(page, (40, 256, 555, 290), "Fig. 1. First figure on the page with its caption below it.", 8)
    _add_image(page, (100, 300, 500, 500), seed=10)
    _add_text(page, (40, 506, 555, 540), "Fig. 2. Second figure on the page with its caption below it.", 8)
    _add_columns(page, 560, 760)
    path = _save(doc, tmp_path)
    _, cands = _locate(path)
    assert [c.figure_number for c in cands] == ["1", "2"]
    assert _bbox_close(cands[0].bbox_pt, (100, 50, 500, 250), 2.0)
    assert _bbox_close(cands[1].bbox_pt, (100, 300, 500, 500), 2.0)


def test_caption_text_is_complete_and_dehyphenated(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = _new_page(doc)
    _add_columns(page, 300, 760)
    _add_image(page, (40, 50, 285, 200), seed=11)
    y = 208.0
    for line in (
        "Fig. 4. Elution of PS-b-PMMA samples of varying molar mass at critical con-",
        "ditions of the hPS-b-",
        "dPS block copolymer; flow 1 mL/min.",
    ):
        page.insert_text((40, y), line, fontsize=8)
        y += 9.5
    path = _save(doc, tmp_path)
    _, cands = _locate(path)
    assert len(cands) == 1
    caption = cands[0].caption
    assert caption.startswith("Fig. 4. Elution")
    assert "critical conditions" in caption  # broken word repaired
    assert "hPS-b-dPS" in caption  # a true hyphen is not removed
    assert caption.endswith("flow 1 mL/min.")
    assert "  " not in caption
    assert "\n" not in caption


def test_mentions_at_line_start_are_not_captions(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = _new_page(doc)
    y = 60.0
    # Each of these lines begins with a label but is running text inside a paragraph.
    filler = "The molar mass distribution of the polymer was narrow and the fractions eluted"
    sentences = [
        "Fig. 3 shows the elution profile of the fractions collected at critical conditions.",
        "Figure 4a-d shows the dependence of the peak molar mass on the elution time.",
        "as already presented in",
        "Fig. 5A. As mentioned earlier, the raw product has a bimodal distribution here.",
        "Figure 2 and Figure 3 are compared in the next paragraph of this section.",
    ]
    for sentence in sentences:
        page.insert_text((40, y), filler, fontsize=9)
        y += 10.5
        page.insert_text((40, y), sentence, fontsize=9)
        y += 10.5
    _add_image(page, (120, 400, 480, 600), seed=12)
    _add_text(page, (40, 606, 555, 640), "Fig. 5. The real caption of the only figure on this page of the document.", 8)
    path = _save(doc, tmp_path)
    _, cands = _locate(path)
    assert len(cands) == 1
    assert cands[0].figure_number == "5"
    assert cands[0].caption.startswith("Fig. 5. The real caption")


def test_list_of_figures_page_produces_no_candidates(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = _new_page(doc)
    y = 60.0
    page.insert_text((40, y), "List of Figures", fontsize=14)
    for number in range(1, 15):
        y += 20
        page.insert_text((40, y), f"Figure 2.{number} Chromatogram of sample {number} at critical conditions ...... {10 + number}", fontsize=9)
    path = _save(doc, tmp_path)
    _, cands = _locate(path)
    assert cands == []


def test_tables_are_not_figures_and_table_captions_do_not_bind(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = _new_page(doc)
    _add_text(page, (40, 60, 555, 80), "Table 1. Molar masses of the polystyrene standards used for calibration.", 9)
    # Horizontal rules and aligned cells, as typeset tables are drawn.
    y = 90.0
    page.draw_line((40, y), (555, y))
    for row in range(10):
        y += 14
        for col, x in enumerate((50, 170, 290, 410, 500)):
            page.insert_text((x, y), f"{(row + 1) * (col + 2)}", fontsize=8)
    page.draw_line((40, y + 6), (555, y + 6))
    _add_columns(page, y + 30, 500)
    # A figure lower on the page must pair with its own caption, not with the table caption.
    _add_image(page, (120, 510, 480, 700), seed=13)
    _add_text(page, (40, 706, 555, 740), "Fig. 1. Critical diagram of the samples listed in Table 1 of this paper.", 8)
    path = _save(doc, tmp_path)
    _, cands = _locate(path)
    assert len(cands) == 1
    assert cands[0].figure_number == "1"
    assert _bbox_close(cands[0].bbox_pt, (120, 510, 480, 700), 2.0)


def test_table_with_image_cells_is_not_a_figure(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = _new_page(doc)
    _add_text(page, (40, 50, 555, 66), "Table 2. Structures of the end groups observed by mass spectrometry.", 9)
    y = 72.0
    for row in range(4):
        _add_image(page, (140, y, 320, y + 34), seed=20 + row, px=(360, 68))
        page.insert_text((50, y + 16), f"A{row}", fontsize=8)
        page.insert_text((400, y + 16), f"{2113.2 + row * 44}", fontsize=8)
        y += 40
    _add_image(page, (100, y + 20, 500, y + 320), seed=30)
    page_y = y + 326
    _add_text(page, (40, page_y, 555, page_y + 30), "Fig. 4. Mass spectra of the fractions corresponding to the three peaks.", 8)
    path = _save(doc, tmp_path)
    _, cands = _locate(path)
    assert [c.figure_number for c in cands] == ["4"]
    assert cands[0].bbox_pt[1] > y + 5  # the crop starts below the table


def test_running_headers_and_footers_never_reach_a_region(tmp_path: Path) -> None:
    doc = pymupdf.open()
    for number in range(1, 5):
        page = _new_page(doc)
        page.insert_text((40, 30), "Journal of Important Results 12 (2020) 1-10", fontsize=8)
        page.insert_text((540, 30), str(number), fontsize=8)
        page.insert_text((230, 776), "www.journal-of-important-results.org", fontsize=8)
        _add_image(page, (100, 40, 500, 300), seed=40 + number)
        _add_text(page, (40, 306, 555, 330), f"Fig. {number}. Result of experiment {number} of the study.", 8)
        _add_columns(page, 340, 760)
    path = _save(doc, tmp_path)
    _, cands = _locate(path)
    assert [c.figure_key for c in cands] == [f"p{i:03d}_fig{i:02d}" for i in range(1, 5)]
    for cand in cands:
        assert cand.bbox_pt[1] > 35  # running head excluded


def test_vector_figure_with_text_labels_and_no_images(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = _new_page(doc)
    _add_columns(page, 330, 760)
    # Axes, ticks and a curve drawn as vector paths, labels as real text.
    x0, y0, x1, y1 = 120.0, 80.0, 470.0, 260.0
    page.draw_line((x0, y1), (x1, y1), width=1)
    page.draw_line((x0, y0), (x0, y1), width=1)
    for i in range(6):
        x = x0 + i * (x1 - x0) / 5
        page.draw_line((x, y1), (x, y1 + 5), width=0.8)
        page.insert_text((x - 3, y1 + 16), str(i), fontsize=8)
    for i in range(5):
        y = y1 - i * (y1 - y0) / 4
        page.draw_line((x0 - 5, y), (x0, y), width=0.8)
        page.insert_text((x0 - 22, y + 3), f"{i * 25}", fontsize=8)
    points = [(x0 + t, y1 - 150 * np.exp(-((t - 175.0) ** 2) / 1800)) for t in np.linspace(0, 350, 120)]
    for a, b in zip(points[:-1], points[1:]):
        page.draw_line(a, b, width=1, color=(1, 0, 0))
    page.insert_text((270, y1 + 30), "elution volume (mL)", fontsize=9)
    page.insert_text((x0 - 40, 200), "detector response", fontsize=9, rotate=90)
    _add_text(page, (40, y1 + 40, 555, y1 + 68), "Fig. 1. Vector chromatogram with labels stored as real text in the PDF.", 8)
    path = _save(doc, tmp_path)
    _, cands = _locate(path)
    assert len(cands) == 1
    cand = cands[0]
    assert cand.storage == "vector"
    assert cand.n_vector_paths > 100
    # The crop must include tick labels and both axis titles.
    assert cand.bbox_pt[0] <= x0 - 40 and cand.bbox_pt[2] >= x1 - 1
    assert cand.bbox_pt[3] >= y1 + 28  # x-axis title
    assert cand.bbox_pt[1] <= y0 + 1


def test_uncaptioned_large_graphic_is_returned_and_logos_are_rejected(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = _new_page(doc)
    # Masthead logos and a banner stay out, a large photo-like image is kept with a flag.
    _add_image(page, (40, 30, 95, 100), seed=50, px=(100, 120))
    _add_image(page, (500, 30, 555, 100), seed=51, px=(100, 120))
    _add_image(page, (150, 30, 450, 60), seed=52, px=(600, 60))
    _add_columns(page, 110, 400)
    _add_image(page, (120, 420, 480, 700), seed=53)
    path = _save(doc, tmp_path)
    _, cands = _locate(path)
    assert [c.figure_key for c in cands] == ["p001_unnumbered01"]
    cand = cands[0]
    assert "no_caption_found" in _codes(cand)
    assert _bbox_close(cand.bbox_pt, (120, 420, 480, 700), 2.0)
    assert cand.caption == "" and cand.caption_bbox_pt is None


def test_inline_symbols_in_captions_and_legends_do_not_make_figures(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = _new_page(doc)
    _add_columns(page, 340, 760)
    _add_image(page, (100, 60, 500, 280), seed=60)
    _add_text(page, (40, 288, 555, 320), "Fig. 1. Results for the samples shown as squares      and circles      in the plot.", 8)
    _add_image(page, (205, 289, 213, 297), seed=61, px=(16, 16))
    _add_image(page, (262, 289, 270, 297), seed=62, px=(16, 16))
    path = _save(doc, tmp_path)
    _, cands = _locate(path)
    assert len(cands) == 1
    assert cands[0].n_images == 1


def test_figure_key_uniqueness_for_repeated_numbers(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = _new_page(doc)
    _add_image(page, (100, 50, 500, 250), seed=70)
    _add_text(page, (40, 256, 555, 280), "Fig. 6. First panel of the figure printed with this number.", 8)
    _add_image(page, (100, 300, 500, 500), seed=71)
    _add_text(page, (40, 506, 555, 530), "Fig. 6. Second panel of the figure printed with this number.", 8)
    path = _save(doc, tmp_path)
    _, cands = _locate(path)
    keys = [c.figure_key for c in cands]
    assert len(keys) == len(set(keys))
    assert all(key.startswith("p001_fig06") for key in keys)


def test_caption_on_facing_page_binds_to_full_page_figure(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = _new_page(doc)
    _add_image(page, (40, 40, 555, 770), seed=80, px=(500, 700))
    second = _new_page(doc)
    _add_text(second, (40, 40, 555, 70), "Figure 3. Full-page chromatogram printed on the facing page of its caption text.", 9)
    _add_columns(second, 90, 760)
    path = _save(doc, tmp_path)
    _, cands = _locate(path)
    assert len(cands) == 1
    cand = cands[0]
    assert cand.page_number == 1 and cand.figure_number == "3"
    assert "caption_match_uncertain" in _codes(cand)


def test_caption_beside_figure(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = _new_page(doc)
    _add_columns(page, 340, 760)
    _add_image(page, (50, 60, 380, 300), seed=90)
    _add_text(page, (392, 220, 550, 300), "Figure 3. Gradient elution of a PPG mixture and three diblock copolymers.", 8)
    path = _save(doc, tmp_path)
    _, cands = _locate(path)
    assert len(cands) == 1
    assert cands[0].figure_number == "3"
    assert _bbox_close(cands[0].bbox_pt, (50, 60, 380, 300), 2.0)


# ---------------------------------------------------------------------------
# Rotation
# ---------------------------------------------------------------------------


def _table_page(tmp_path: Path) -> Path:
    """A table whose rows hold drawn structures, directly above a figure with its caption."""
    doc = pymupdf.open()
    page = _new_page(doc, 595, 800)
    page.insert_text((43, 60), "Table 2", fontsize=6.4)
    page.insert_text((43, 69), "Polymer structures found in the fractions and the theoretical masses.", fontsize=6.4)
    page.insert_text((49, 86), "Series", fontsize=6.4)
    page.insert_text((362, 86), "Number of repeat units", fontsize=6.4)
    shape = page.new_shape()
    shape.draw_line((42, 74), (564, 74))
    shape.draw_line((42, 96), (564, 96))
    shape.finish(color=(0, 0, 0), width=0.5)
    # Each row: a structure drawn as an embedded image (it fills the row gap) and two text cells.
    structure = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 175, 32))
    structure.clear_with(120)
    for row, y in enumerate((130.0, 195.0, 278.0)):  # the last structure touches the table's bottom rule, as in the real page
        page.insert_image(pymupdf.Rect(135, y - 32, 310, y), pixmap=structure)
        page.insert_text((49, y), "ABC"[row], fontsize=6.4)
        page.insert_text((362, y), str(7 + row), fontsize=6.4)
        page.insert_text((462, y), f"21{row}3.2", fontsize=6.4)
    shape.draw_line((42, 281), (564, 281))
    shape.finish(color=(0, 0, 0), width=0.5)
    # The figure, as an image, then its caption.
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 300, 200))
    pix.clear_with(200)
    page.insert_image(pymupdf.Rect(90, 290, 500, 563.3), pixmap=pix)  # within panel_max_gap_em of the table's last row, as on the real page
    page.insert_text((115, 580), "Fig. 4. Spectra of the fractions corresponding to the three peaks.", fontsize=6.4)
    shape.commit()
    return _save(doc, tmp_path)


def test_table_with_drawn_structures_stays_out_of_the_figure_below(tmp_path: Path) -> None:
    """Regression ([203] Fig. 4): structures in table rows must not join the figure placed under the table."""
    path = _table_page(tmp_path)
    cands = locate_figures(open_pdf(path), path, FigureConfig(), None)
    figure = next(c for c in cands if c.figure_number == "4")
    x0, y0, x1, y1 = figure.bbox_pt
    assert y0 >= 283.0, "the crop must start below the table's bottom rule"
    assert y0 >= 288.0 and y1 <= 575.0 and x0 <= 92.0 and x1 >= 498.0


def test_page_rotation_figure_found_in_display_coordinates(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = _new_page(doc, 400, 600)
    # Unrotated content; the page is then displayed rotated by 90 degrees.
    _add_image(page, (60, 80, 340, 300), seed=100)
    page.insert_text((60, 320), "Fig. 1. Figure on a page stored with a rotation flag.", fontsize=8)
    page.insert_textbox(pymupdf.Rect(40, 340, 360, 580), BODY, fontsize=9, fontname="helv")
    page.set_rotation(90)
    path = _save(doc, tmp_path)
    opened, cands = _locate(path)
    assert len(cands) == 1
    cand = cands[0]
    assert cand.page_size_pt == pytest.approx((600.0, 400.0))
    # An unrotated rectangle (x0, y0, x1, y1) displays as (600 - y1, x0, 600 - y0, x1).
    assert _bbox_close(cand.bbox_pt, (600 - 300, 60, 600 - 80, 340), 2.0)
    assert cand.rotation == 270  # the page rotation also turned the figure content
    raster = render_figure(opened, cand, FigureConfig())
    # The raster is upright: the wide side of the original image is horizontal.
    assert raster.width > raster.height


def test_landscape_figure_with_rotated_caption_is_turned_upright(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = _new_page(doc)
    # Portrait page with a landscape figure: image plus a caption rotated 90 degrees CCW.
    image_rect = pymupdf.Rect(150, 100, 450, 600)
    data = np.full((300, 500, 3), 230, dtype=np.uint8)
    data[10:60, 10:60] = (255, 0, 0)  # red marker in the image's top-left corner
    buffer = io.BytesIO()
    Image.fromarray(data).save(buffer, format="PNG")
    page.insert_image(image_rect, stream=buffer.getvalue(), rotate=90, keep_proportion=False)
    page.insert_text((470, 600), "Fig. 7. A landscape figure printed sideways on the page.", fontsize=8, rotate=90)
    path = _save(doc, tmp_path)
    opened, cands = _locate(path)
    assert len(cands) == 1
    cand = cands[0]
    assert cand.rotation == 90
    assert "rotated_figure" in _codes(cand)
    assert cand.caption.startswith("Fig. 7.")
    raster = render_figure(opened, cand, FigureConfig())
    # The red marker sat in the image's top-left corner and the figure is 500 x 300, wider than tall.
    assert raster.width > raster.height
    red = (raster.rgb[..., 0] > 200) & (raster.rgb[..., 1] < 60)
    rows, cols = np.nonzero(red)
    assert rows.mean() < raster.height / 2 and cols.mean() < raster.width / 2


def test_rotated_raster_maps_pixels_back_to_page_points(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = _new_page(doc)
    page.draw_rect(pymupdf.Rect(100, 100, 300, 500), color=(0, 0, 0), width=0.5)
    # A filled square at a known page location, inside the region.
    square = pymupdf.Rect(150, 200, 170, 220)
    page.draw_rect(square, color=(1, 0, 0), fill=(1, 0, 0))
    for y in np.linspace(120, 480, 60):
        page.draw_line((110, y), (290, y + 3), width=0.3)
    page.insert_text((320, 500), "Fig. 8. Landscape vector figure printed sideways on the page.", fontsize=8, rotate=90)
    path = _save(doc, tmp_path)
    opened, cands = _locate(path)
    assert len(cands) == 1 and cands[0].rotation == 90
    raster = render_figure(opened, cands[0], FigureConfig())
    assert raster.rotation == 90
    red = (raster.rgb[..., 0] > 180) & (raster.rgb[..., 1] < 80)
    rows, cols = np.nonzero(red)
    center_u, center_v = cols.mean(), rows.mean()
    x_pt, y_pt = raster.px_to_pt(center_u, center_v)
    assert x_pt == pytest.approx(160.0, abs=0.2)
    assert y_pt == pytest.approx(210.0, abs=0.2)
    u_back, v_back = raster.pt_to_px(x_pt, y_pt)
    assert u_back == pytest.approx(center_u, abs=1e-6)
    assert v_back == pytest.approx(center_v, abs=1e-6)


# ---------------------------------------------------------------------------
# Scanned pages
# ---------------------------------------------------------------------------


def _scanned_copy(source: Path, directory: Path, hidden_lines: bool, dpi: int = 150) -> Path:
    """Rasterise every page of a PDF into an image-only PDF, optionally with hidden text."""
    src = pymupdf.open(source)
    doc = pymupdf.open()
    for page in src:
        pix = page.get_pixmap(dpi=dpi)
        new = doc.new_page(width=page.rect.width, height=page.rect.height)
        new.insert_image(new.rect, stream=pix.tobytes("png"))
        if hidden_lines:
            for word in page.get_text("words"):
                new.insert_text((word[0], word[3] - 1.5), word[4], fontsize=(word[3] - word[1]) * 0.8, render_mode=3)
    src.close()
    return _save(doc, directory, "scan.pdf")


def _born_digital_two_figures(directory: Path) -> Path:
    doc = pymupdf.open()
    page = _new_page(doc)
    _add_columns(page, 340, 760)
    _add_image(page, (40, 60, 280, 240), seed=110)
    _add_image(page, (315, 60, 555, 240), seed=111)
    _add_text(page, (40, 246, 285, 280), "Fig. 1. Left figure of a page that gets scanned for this test.", 8)
    _add_text(page, (315, 246, 555, 280), "Fig. 2. Right figure of a page that gets scanned for this test.", 8)
    return _save(doc, directory, "source.pdf")


def test_scanned_page_with_hidden_text_locates_figures(tmp_path: Path) -> None:
    scan = _scanned_copy(_born_digital_two_figures(tmp_path), tmp_path, hidden_lines=True)
    opened, cands = _locate(scan)
    assert [c.figure_number for c in cands] == ["1", "2"]
    for cand, expected in zip(cands, ((40, 60, 280, 240), (315, 60, 555, 240))):
        assert cand.storage == "scanned_page"
        assert "scanned_source" in _codes(cand)
        assert _bbox_close(cand.bbox_pt, expected, 5.0)
        assert cand.native_dpi == pytest.approx(150, abs=2)
    raster = render_figure(opened, cands[0], FigureConfig())
    assert raster.dpi == 300.0  # floor applies to a 150 DPI scan
    assert pdf_tokens_for_figure(opened, cands[0], raster) == []  # hidden OCR is not trusted as print


class _FakeOcr:
    """Offline OCR stand-in that reports known words at known page positions."""

    available = True

    def __init__(self, words: list[tuple[str, tuple[float, float, float, float]]], dpi: float) -> None:
        self._words = words
        self._scale = dpi / 72.0
        self.calls = 0

    def words(self, image, psm=11, scale=None, whitelist=None, rotate=0, min_conf=0) -> list[TextToken]:
        self.calls += 1
        if rotate:
            return []
        return [
            TextToken(text, tuple(v * self._scale for v in bbox), 95.0, "ocr", 0)  # type: ignore[arg-type]
            for text, bbox in self._words
        ]


def test_page_without_text_layer_uses_ocr_fallback(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = _new_page(doc)
    # Page with a figure-sized drawing and no text at all, as OCR-only scans are.
    page.draw_rect(pymupdf.Rect(100, 100, 480, 400), color=(0, 0, 0), width=1)
    for x in np.linspace(120, 460, 40):
        page.draw_line((x, 120), (x + 5, 380), width=0.4)
    path = _save(doc, tmp_path, "notext.pdf")
    words = [("Fig.", (100, 412, 118, 422)), ("3.", (120, 412, 130, 422)), ("Recognised", (132, 412, 190, 422)), ("caption", (192, 412, 230, 422))]
    ocr = _FakeOcr(words, FigureConfig().pdfio.ocr_dpi)
    _, cands = _locate(path, ocr=ocr)
    assert ocr.calls >= 1
    assert len(cands) == 1
    assert cands[0].figure_number == "3"
    assert "page_ocr_used" in _codes(cands[0])
    assert cands[0].caption == "Fig. 3. Recognised caption"


def test_page_without_text_and_without_ocr_still_returns_graphic_with_flags(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = _new_page(doc)
    page.draw_rect(pymupdf.Rect(100, 100, 480, 400), color=(0, 0, 0), width=1)
    for x in np.linspace(120, 460, 40):
        page.draw_line((x, 120), (x + 5, 380), width=0.4)
    path = _save(doc, tmp_path, "notext.pdf")
    _, cands = _locate(path, ocr=None)
    assert len(cands) == 1
    codes = _codes(cands[0])
    # no reader was passed, so the true statement is "OCR was not used", not "the engine was not found"
    assert {"no_caption_found", "ocr_disabled"} <= codes and "ocr_unavailable" not in codes


def test_empty_pages_are_skipped_cheaply(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Pages with neither text captions nor graphics are not rendered at all."""
    doc = pymupdf.open()
    for _ in range(30):
        _add_text(_new_page(doc), (40, 40, 555, 760), BODY, 9)
    path = _save(doc, tmp_path)
    from chromfig import figures as figures_module

    calls = {"n": 0}
    original = figures_module.render_gray

    def counting(page, dpi):
        calls["n"] += 1
        return original(page, dpi)

    monkeypatch.setattr(figures_module, "render_gray", counting)
    _, cands = _locate(path)
    assert cands == []
    assert calls["n"] == 0


# ---------------------------------------------------------------------------
# Rendering and tokens
# ---------------------------------------------------------------------------


def _single_vector_candidate(tmp_path: Path) -> tuple[pymupdf.Document, FigureCandidate]:
    doc = pymupdf.open()
    page = _new_page(doc)
    _add_columns(page, 320, 760)
    # A rectangle frame whose edges are at known coordinates.
    page.draw_rect(pymupdf.Rect(100.25, 60.75, 400.25, 240.75), color=(0, 0, 0), width=0.6)
    for x in np.linspace(120, 380, 30):
        page.draw_line((x, 70), (x + 8, 230), width=0.3)
    page.insert_text((230, 262), "Elution volume (mL)", fontsize=9)
    page.insert_text((90, 250), "10", fontsize=8)
    page.insert_text((99, 246.4), "5", fontsize=5.6)
    page.insert_text((70, 200), "Signal", fontsize=9, rotate=90)
    _add_text(page, (40, 272, 555, 300), "Fig. 1. Frame at known coordinates, used to test the raster mapping.", 8)
    path = _save(doc, tmp_path, "vector.pdf")
    opened = open_pdf(path)
    cands = locate_figures(opened, path, FigureConfig())
    assert len(cands) == 1
    return opened, cands[0]


def test_render_vector_at_600_dpi_and_pixel_centre_mapping_is_exact(tmp_path: Path) -> None:
    opened, cand = _single_vector_candidate(tmp_path)
    assert cand.storage == "vector"
    raster = render_figure(opened, cand, FigureConfig())
    assert raster.dpi == 600.0
    assert raster.source_dpi is None
    # The left frame edge is a vertical line centred at x = 100.25 pt. Its darkness centroid in
    # pixel-centre coordinates, mapped back through px_to_pt, must recover that value.
    gray = raster.rgb.mean(axis=2)
    v_mid = raster.height // 2
    profile = 255.0 - gray[v_mid - 200 : v_mid + 200, :].mean(axis=0)
    # Restrict the search to the neighbourhood of the expected column.
    expected_u, _ = raster.pt_to_px(100.25, 150.0)
    window = np.arange(int(expected_u) - 20, int(expected_u) + 21)
    weights = profile[window]
    centroid_u = float((window * weights).sum() / weights.sum())
    x_pt, _ = raster.px_to_pt(centroid_u, 0.0)
    assert x_pt == pytest.approx(100.25, abs=0.03)  # 0.25 px at 600 DPI
    # The same for the top edge along y.
    profile_v = 255.0 - gray[:, raster.width // 2 - 100 : raster.width // 2 + 100].mean(axis=1)
    _, expected_v = raster.pt_to_px(250.0, 60.75)
    window_v = np.arange(int(expected_v) - 20, int(expected_v) + 21)
    weights_v = profile_v[window_v]
    centroid_v = float((window_v * weights_v).sum() / weights_v.sum())
    _, y_pt = raster.px_to_pt(0.0, centroid_v)
    assert y_pt == pytest.approx(60.75, abs=0.03)


def test_render_dpi_rules(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = _new_page(doc)
    _add_columns(page, 340, 760)
    _add_image(page, (40, 60, 280, 240), seed=120, px=(2000, 1500))  # 600 DPI
    _add_image(page, (315, 60, 555, 240), seed=121, px=(500, 375))  # 150 DPI
    _add_text(page, (40, 246, 285, 280), "Fig. 1. High resolution raster figure.", 8)
    _add_text(page, (315, 246, 555, 280), "Fig. 2. Low resolution raster figure.", 8)
    path = _save(doc, tmp_path)
    opened, cands = _locate(path)
    high, low = cands
    assert high.native_dpi == pytest.approx(600, abs=2)
    assert low.native_dpi == pytest.approx(150, abs=2)
    assert render_figure(opened, high, FigureConfig()).dpi == pytest.approx(600, abs=2)
    low_raster = render_figure(opened, low, FigureConfig())
    assert low_raster.dpi == 300.0
    assert low_raster.source_dpi == pytest.approx(150, abs=2)
    capped = FigureCandidate(**{**high.__dict__, "native_dpi": 1200.0})
    assert render_figure(opened, capped, FigureConfig()).dpi == 800.0
    low_flagged = "low_resolution_source" in _codes(low)
    assert low_flagged is False  # 150 DPI meets the configured floor
    very_low = locate_figures(opened, path, FigureConfig(low_res_floor_dpi=200.0))
    assert "low_resolution_source" in _codes(very_low[1])


def test_pdf_tokens_are_in_figure_pixels_with_rotation_and_scripts(tmp_path: Path) -> None:
    opened, cand = _single_vector_candidate(tmp_path)
    raster = render_figure(opened, cand, FigureConfig())
    tokens = pdf_tokens_for_figure(opened, cand, raster)
    by_text = {t.text: t for t in tokens}
    assert "10^5" in by_text
    assert by_text["Signal"].rotation == 90
    assert by_text["Elution"].source == "pdf_text" and by_text["Elution"].conf == 100.0
    # The word "Elution" starts at x = 230 pt.
    assert by_text["Elution"].bbox[0] == pytest.approx(raster.pt_to_px(230.0, 0.0)[0], abs=3.0)
    assert all(t.bbox[2] > t.bbox[0] and t.bbox[3] > t.bbox[1] for t in tokens)
    # Caption text is outside the region.
    assert "Frame" not in by_text


def test_locate_is_deterministic(tmp_path: Path) -> None:
    path = _born_digital_two_figures(tmp_path)
    first = locate_figures(open_pdf(path), path, FigureConfig())
    second = locate_figures(open_pdf(path), path, FigureConfig())
    assert [c.__dict__ for c in first] == [c.__dict__ for c in second]


def test_all_flags_are_declared_and_lists_are_sorted(tmp_path: Path) -> None:
    path = _born_digital_two_figures(tmp_path)
    _, cands = _locate(path)
    assert [c.bbox_pt[1] for c in cands] == sorted(c.bbox_pt[1] for c in cands)
    for cand in cands:
        assert all(flag.code in FLAG_DEFINITIONS for flag in cand.flags)


# ---------------------------------------------------------------------------
# Mentions
# ---------------------------------------------------------------------------


def test_mentions_cover_lists_ranges_and_panels(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = _new_page(doc)
    text = (
        "The separation of the polymer samples is shown in Fig. 1 of this paper. "
        "Figs. 2 and 3 compare the column sets used in the study of blends. "
        "As seen in Figs. 2-4 the elution order is reversed at low temperature. "
        "The ELSD response in Fig. 1a,b illustrates the end group effect clearly. "
        "No figures are cited in this sentence at all, even though it has e.g. et al. abbreviations. "
        "Scheme 1 outlines the synthesis, while Fig. 4 is discussed later in detail."
    )
    _add_text(page, (40, 50, 300, 700), text * 2, 10)
    _add_image(page, (320, 50, 555, 150), seed=130)
    _add_text(page, (320, 152, 555, 175), "Fig. 1. The first figure.", 8)
    _add_image(page, (320, 180, 555, 280), seed=131)
    _add_text(page, (320, 282, 555, 305), "Fig. 2. The second figure.", 8)
    _add_image(page, (320, 310, 555, 410), seed=132)
    _add_text(page, (320, 412, 555, 435), "Fig. 3. The third figure.", 8)
    _add_image(page, (320, 440, 555, 540), seed=133)
    _add_text(page, (320, 542, 555, 565), "Fig. 4. The fourth figure.", 8)
    _add_image(page, (320, 570, 555, 670), seed=134)
    _add_text(page, (320, 672, 555, 695), "Scheme 1. The first scheme.", 8)
    path = _save(doc, tmp_path)
    _, cands = _locate(path)
    by_number = {(c.figure_number, c.is_scheme): c for c in cands}
    assert set(by_number) == {("1", False), ("2", False), ("3", False), ("4", False), ("1", True)}
    fig1 = by_number[("1", False)].mentions
    fig2 = by_number[("2", False)].mentions
    fig3 = by_number[("3", False)].mentions
    fig4 = by_number[("4", False)].mentions
    scheme = by_number[("1", True)].mentions
    assert any("shown in Fig. 1" in s for s in fig1)
    assert any("Fig. 1a,b" in s for s in fig1)
    assert any("Figs. 2 and 3" in s for s in fig2) and any("Figs. 2 and 3" in s for s in fig3)
    assert any("Figs. 2-4" in s for s in fig3) and any("Figs. 2-4" in s for s in fig4)
    assert any(s.startswith("Scheme 1 outlines") for s in scheme)
    # Scheme and figure citations stay apart: "Fig. 1" sentences never land on Scheme 1.
    assert all("Scheme 1" in s for s in scheme)
    # Sentences are not cut at abbreviations such as "Fig." or "e.g.".
    assert all(not s.endswith("Fig.") and not s.endswith("Figs.") for m in (fig1, fig2) for s in m)
    assert all("No figures" not in s for s in fig1)


# ---------------------------------------------------------------------------
# Real papers (read-only corpus)
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
GOLD_DIR = Path(__file__).resolve().parents[1] / "validation" / "gold"
# CHROMFIG_PDF_DIRS (os.pathsep-separated: the folder of example PDFs, then the full set) points
# copies of the project outside the repository at the corpus.
_ENV_DIRS = [Path(p) for p in os.environ.get("CHROMFIG_PDF_DIRS", "").split(os.pathsep) if p]
TEST_PDFS = ROOT / "data" if (ROOT / "data").is_dir() or not _ENV_DIRS else _ENV_DIRS[0]
_FULL_SET_DEFAULT = ROOT.parent.parent.parent / "Dataset Papers" / "Full-Set"
FULL_SET = _FULL_SET_DEFAULT if _FULL_SET_DEFAULT.is_dir() or len(_ENV_DIRS) < 2 else _ENV_DIRS[1]


def _holdout_names() -> frozenset[str] | None:
    """Names listed under "holdout" in split.json; None when the split cannot be read.

    Hold-out papers must never be opened by development tests, and their census entries
    never loaded. Papers under "holdout_touched" are allowed. Without a readable split
    nothing is known to be safe, so the real-paper tests then use no paper at all.
    """
    try:
        split = json.loads((GOLD_DIR / "split.json").read_text(encoding="utf-8"))
        return frozenset(split["holdout"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


HOLDOUT = _holdout_names()


def _allowed(name: str) -> bool:
    return HOLDOUT is not None and name not in HOLDOUT


_RUN_SPLITS = ("dev", "holdout_touched")  # the splits whose papers development tests may use


def _census() -> dict[str, list[dict]]:
    """Census figures of the "dev" and "holdout_touched" papers only.

    Entries are taken through ``evaluate.load_census_split``, which keeps an entry by its
    ``pdf`` key alone, so no hold-out entry is ever handed to a test. Papers listed in no
    split are left out too. Without a readable split nothing is loaded.
    """
    from chromfig.benchmark.evaluate import load_census_split

    if HOLDOUT is None:
        return {}
    split_file = GOLD_DIR / "split.json"
    try:
        defined = set(json.loads(split_file.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError):
        return {}
    files = sorted(GOLD_DIR.glob("census_*.json"))
    out: dict[str, list[dict]] = {}
    for split in _RUN_SPLITS:
        if split in defined:
            for entry in load_census_split(files, split_file, split):
                if _allowed(entry["pdf"]):
                    out[entry["pdf"]] = entry["figures"]
    return out


def _run_names() -> frozenset[str]:
    """Names listed under "dev" or "holdout_touched" in split.json; empty when it cannot be read."""
    try:
        split = json.loads((GOLD_DIR / "split.json").read_text(encoding="utf-8"))
        return frozenset(name for key in _RUN_SPLITS for name in split.get(key) or [])
    except (OSError, ValueError, TypeError, AttributeError):
        return frozenset()


REAL_PDFS = sorted(p for p in TEST_PDFS.iterdir() if p.name in _run_names() and _allowed(p.name)) if TEST_PDFS.is_dir() else []
SCANNED_NAMES = ["[28] Braun1998.pdf", "[80] Pasch1993.pdf", "[47] Pasch1993.pdf", "[251] Trathnigg2005.pdf"]
SCANNED_PDFS = [FULL_SET / name for name in SCANNED_NAMES if _allowed(name) and (FULL_SET / name).is_file()]


def test_real_paper_tests_never_use_holdout_papers() -> None:
    """The real-paper list and the census used here exclude every hold-out paper."""
    if HOLDOUT is None:
        pytest.skip("validation/gold/split.json is not readable; no real paper is used")
    assert HOLDOUT, "split.json lists no hold-out paper"
    assert not {p.name for p in REAL_PDFS + SCANNED_PDFS} & HOLDOUT
    assert not set(_census()) & HOLDOUT


def test_holdout_filter_drops_listed_papers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A hold-out paper in the corpus folder or the census is skipped (generated stand-ins)."""
    gold = tmp_path / "gold"
    gold.mkdir()
    (gold / "split.json").write_text(
        json.dumps({"dev": ["[1] a.pdf"], "holdout": ["[2] secret.pdf"], "holdout_touched": ["[3] t.pdf"]}), encoding="utf-8"
    )
    (gold / "census_x.json").write_text(
        json.dumps([{"pdf": n, "figures": []} for n in ("[1] a.pdf", "[2] secret.pdf", "[3] t.pdf")]), encoding="utf-8"
    )
    module = sys.modules[__name__]
    monkeypatch.setattr(module, "GOLD_DIR", gold)
    monkeypatch.setattr(module, "HOLDOUT", _holdout_names())
    assert module.HOLDOUT == {"[2] secret.pdf"}
    assert set(_census()) == {"[1] a.pdf", "[3] t.pdf"}
    (gold / "split.json").write_text("not json", encoding="utf-8")
    monkeypatch.setattr(module, "HOLDOUT", _holdout_names())
    assert module.HOLDOUT is None and _census() == {}
_CENSUS_LABEL = re.compile(r"(fig(?:ure)?|scheme)\W*\s*(s?\d+\w*)", re.I)


def _census_ids(figures: list[dict]) -> set[tuple[str, str, int]]:
    ids = set()
    for figure in figures:
        match = _CENSUS_LABEL.search(figure["figure_id"])
        assert match, figure["figure_id"]
        kind = "scheme" if match.group(1).lower().startswith("sch") else "fig"
        ids.add((kind, match.group(2).upper(), figure["page"]))
    return ids


@pytest.mark.parametrize("pdf", REAL_PDFS + SCANNED_PDFS, ids=lambda p: p.name[:24])
def test_real_paper_numbered_figures_match_census(pdf: Path) -> None:
    census = _census().get(pdf.name)
    doc = open_pdf(pdf)
    cands = locate_figures(doc, pdf, FigureConfig())
    numbered = {
        ("scheme" if c.is_scheme else "fig", (c.figure_number or "").upper(), c.page_number) for c in cands if c.figure_number
    }
    if census is None:
        pytest.skip("no census entry for this PDF yet")
    assert numbered == _census_ids(census)
    assert all(c.bbox_pt[2] - c.bbox_pt[0] > 60 and c.bbox_pt[3] - c.bbox_pt[1] > 40 for c in cands)
    doc.close()


def test_real_paper_in_text_mentions_rejected_and_details() -> None:
    path = TEST_PDFS / "[301] c7ra08804c.pdf"
    if not path.is_file():
        pytest.skip("corpus not available")
    doc = open_pdf(path)
    cands = locate_figures(doc, path, FigureConfig())
    fig5 = next(c for c in cands if c.figure_number == "5")
    assert fig5.figure_label == "Fig. 5" and fig5.page_number == 7
    assert fig5.caption.startswith("Fig. 5 (A) Elugrams")
    assert "calibration" in fig5.caption
    assert any("Fig. 5" in sentence for sentence in fig5.mentions)
    doc.close()


def test_real_paper_critical_diagram_crops_include_axis_titles() -> None:
    """Every crop in this PDF stays inside its column and clear of its caption."""
    path = TEST_PDFS / "[319] c5py00278h.pdf"
    if not path.is_file():
        pytest.skip("corpus not available")
    doc = open_pdf(path)
    cands = locate_figures(doc, path, FigureConfig())
    assert len([c for c in cands if c.figure_number]) == 14
    for cand in cands:
        if cand.caption_bbox_pt is None:
            continue
        a, b = cand.bbox_pt, cand.caption_bbox_pt
        assert min(a[3], b[3]) - max(a[1], b[1]) <= 1.0, cand.figure_key  # no vertical overlap with the caption
    fig6 = next(c for c in cands if c.figure_number == "6")
    raster = render_figure(doc, fig6, FigureConfig())
    assert raster.dpi >= 300
    doc.close()


# ---------------------------------------------------------------------------
# Repair round 5 (foundation): nothing located may vanish without a record
# ---------------------------------------------------------------------------

_LINE = "Body text line on the separation of polymers by liquid chromatography at critical conditions."


def _mpl_plot(figsize=(6.0, 4.5), shift: float = 0.0, label: str | None = None, minor: bool = True) -> pymupdf.Document:
    """A matplotlib vector chromatogram (one PDF page): axes frame, ticks, three peaks."""
    import matplotlib.pyplot as plt

    x = np.linspace(0, 30, 400)
    fig, ax = plt.subplots(figsize=figsize)
    for centre, width in ((10 + shift, 1.0), (14 + shift, 1.3), (20.0, 0.8)):
        ax.plot(x, np.exp(-(((x - centre) / width) ** 2) / 2), lw=1)
    if minor:
        ax.minorticks_on()
    ax.set_xlabel("Elution volume (mL)")
    ax.set_ylabel("RI response (a.u.)")
    if label:
        ax.text(0.05, 0.9, label, transform=ax.transAxes)
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="pdf")
    plt.close(fig)
    return pymupdf.open("pdf", buffer.getvalue())


def _body(page: pymupdf.Page, y: float, n: int) -> None:
    for _ in range(n):
        page.insert_text((72, y), _LINE, fontsize=10)
        y += 13


def _report(path: Path, cfg: FigureConfig | None = None):
    from chromfig.figures import locate_figures_report

    return locate_figures_report(open_pdf(path), path, cfg or FigureConfig())


def test_tick_marks_are_not_table_rules() -> None:
    """foundation-1: a tick is a short stroke; a table rule spans at least one text height."""
    from chromfig.figures import _is_table_rule
    from chromfig.pdfio import PagePath

    def path(bbox, curve=False):
        return PagePath(bbox=bbox, n_items=1, has_curve=curve, has_diagonal=False)

    em = 10.0
    assert not _is_table_rule(path((100.0, 400.0, 100.8, 403.5)), em)  # major tick, 3.5 pt
    assert not _is_table_rule(path((100.0, 400.0, 102.0, 400.5)), em)  # minor tick, 2 pt
    assert not _is_table_rule(path((100.0, 400.0, 109.0, 400.5)), em)  # just below one em
    assert _is_table_rule(path((100.0, 400.0, 110.0, 400.5)), em)  # exactly one em long
    assert _is_table_rule(path((100.0, 400.0, 160.0, 400.5)), em)  # a rule under a table cell
    assert not _is_table_rule(path((100.0, 400.0, 160.0, 401.0), curve=True), em)


def test_uncaptioned_vector_plot_with_many_ticks_is_kept(tmp_path: Path) -> None:
    """foundation-1: a matplotlib chromatogram (most paths are tick strokes) is a figure, not a table."""
    doc = pymupdf.open()
    page = _new_page(doc, 595, 842)
    _body(page, 60, 4)
    page.show_pdf_page(pymupdf.Rect(60, 120, 540, 480), _mpl_plot(), 0)
    _body(page, 520, 18)
    report = _report(_save(doc, tmp_path))
    assert len(report.candidates) == 1 and report.unplaced == []
    cand = report.candidates[0]
    assert cand.figure_number is None and "no_caption_found" in _codes(cand)
    assert _contains(cand.bbox_pt, (90, 140, 520, 460), tolerance=25)


def test_uncaptioned_ruled_grid_is_rejected_but_reported(tmp_path: Path) -> None:
    """A plot-sized grid of long rules is still taken for a table, and the rejection is on record."""
    doc = pymupdf.open()
    page = _new_page(doc, 595, 842)
    _body(page, 60, 4)
    for k in range(26):
        page.draw_line((100, 150 + 12 * k), (500, 150 + 12 * k), width=0.5)
    for k in range(9):
        page.draw_line((100 + 50 * k, 150), (100 + 50 * k, 450), width=0.5)
    _body(page, 520, 18)
    report = _report(_save(doc, tmp_path))
    assert report.candidates == []
    assert [(u.kind, u.page_number, u.reason_code) for u in report.unplaced] == [("rejected_region", 1, "table_like_rules")]
    assert _contains(report.unplaced[0].bbox_pt, (100, 150, 500, 450), tolerance=2) and report.unplaced[0].reason


def test_caption_without_figure_is_returned_as_unplaced(tmp_path: Path) -> None:
    """foundation-1: a caption for which no region is found is reported, with its label and text."""
    doc = pymupdf.open()
    page = _new_page(doc, 595, 842)
    _body(page, 60, 10)
    page.insert_text((72, 250), "Fig. 6. Critical diagram of PMMA in THF/ACN (figure not printed).", fontsize=9)
    _body(page, 280, 20)
    path = _save(doc, tmp_path)
    report = _report(path)
    assert report.candidates == [] and locate_figures(open_pdf(path), path, FigureConfig()) == []
    [item] = report.unplaced
    assert (item.kind, item.page_number, item.reason_code) == ("orphan_caption", 1, "no_figure_region")
    assert (item.figure_label, item.figure_number, item.is_scheme) == ("Fig. 6", "6", False)
    assert item.caption.startswith("Fig. 6. Critical diagram of PMMA")
    assert _contains((60, 235, 400, 260), item.bbox_pt)


def test_caption_on_next_page_of_uncaptioned_plot_is_on_record(tmp_path: Path) -> None:
    """foundation-1 reproduction: the plot is kept (unnumbered) and the caption is reported, not dropped.

    The plot covers about a quarter of the page and is followed by body text, too little to
    pair across pages with confidence; the unplaced caption names the page of the candidate.
    """
    doc = pymupdf.open()
    first = _new_page(doc, 595, 842)
    first.insert_text((72, 60), "Journal of Testing 12 (2024) 1-2", fontsize=8)
    first.show_pdf_page(pymupdf.Rect(60, 120, 540, 480), _mpl_plot(), 0)
    _body(first, 520, 18)
    second = _new_page(doc, 595, 842)
    second.insert_text((72, 80), "Fig. 4. Chromatograms of three polystyrene standards (shown on the previous page).", fontsize=9)
    _body(second, 120, 30)
    report = _report(_save(doc, tmp_path))
    assert [(c.page_number, c.figure_number) for c in report.candidates] == [(1, None)]
    [item] = report.unplaced
    assert (item.kind, item.page_number, item.figure_label) == ("orphan_caption", 2, "Fig. 4")
    assert "page 1" in item.reason


def _two_panels(tmp_path: Path, gap: float, name: str) -> Path:
    """Two matplotlib panels, 180 pt wide, side by side under one caption naming (a) and (b)."""
    doc = pymupdf.open()
    page = _new_page(doc, 612, 792)
    _body(page, 60, 6)
    width = 180.0
    x0 = 306 - gap / 2 - width
    page.show_pdf_page(pymupdf.Rect(x0, 160, x0 + width, 330), _mpl_plot((3, 2.6), 0, "(a)", False), 0)
    page.show_pdf_page(pymupdf.Rect(306 + gap / 2, 160, 306 + gap / 2 + width, 330), _mpl_plot((3, 2.6), 5, "(b)", False), 0)
    page.insert_text((72, 370), "Fig. 2. (a) Chromatogram of sample A; (b) chromatogram of sample B at the critical point.", fontsize=9)
    _body(page, 400, 20)
    return _save(doc, tmp_path, name)


# The plotted components (axes with their tick labels, 162.7 pt wide) lie 16.4 pt further apart
# than the placement gap (measured: 95.0-257.8 pt and its mirror image at a gap of 80). The join
# limit is half the narrower component, 81.4 pt: a placement gap of 60 (76.4 pt) joins; 70 (86.4 pt,
# checked by hand) and 80 (96.4 pt), just above the limit, are left out and flagged instead.
@pytest.mark.parametrize("gap", [20.0, 40.0, 60.0])
def test_side_by_side_panels_join_across_a_gap_wider_than_four_em(tmp_path: Path, gap: float) -> None:
    """foundation-2: panel gutters narrower than half a panel join the captioned figure."""
    report = _report(_two_panels(tmp_path, gap, f"panels{gap:.0f}.pdf"))
    [cand] = report.candidates
    assert cand.figure_number == "2" and report.unplaced == []
    width = 180.0
    left, right = 306 - gap / 2 - width, 306 + gap / 2 + width
    assert cand.bbox_pt[0] <= left + 25 and cand.bbox_pt[2] >= right - 25  # both panels
    assert "possible_missing_panel" not in _codes(cand)


@pytest.mark.parametrize("gap", [80.0, 120.0, 200.0])
def test_far_panel_left_out_is_flagged_as_possibly_missing(tmp_path: Path, gap: float) -> None:
    """foundation-2: a plot-sized graphic left out beside a caption that names panels raises a flag."""
    report = _report(_two_panels(tmp_path, gap, f"far{gap:.0f}.pdf"))
    [cand] = report.candidates
    assert cand.figure_number == "2"
    flag = next(f for f in cand.flags if f.code == "possible_missing_panel")
    assert flag.severity == "warning"
    [item] = report.unplaced
    assert (item.kind, item.reason_code) == ("rejected_region", "few_vector_paths")
    [box] = flag.details["discarded_regions_pt"]
    assert list(box) == pytest.approx(list(item.bbox_pt), abs=0.1)


def test_caption_naming_panels() -> None:
    from chromfig.figures import _caption_names_panels

    assert _caption_names_panels("Fig. 2. (a) Chromatograms of PS; (b) critical diagram")
    assert _caption_names_panels("Figure 3 a) PS b) PMMA")
    assert not _caption_names_panels("Fig. 2. Chromatograms of PS (dotted line) at 30 C")
    assert not _caption_names_panels("Fig. 2. Chromatogram (a) of PS")


@pytest.mark.parametrize("where", ["top", "bottom"])
def test_cross_page_caption_looks_first_at_the_nearer_page(tmp_path: Path, where: str) -> None:
    """A caption at the top of a page belongs to the figure before it; at the bottom, to the one after."""
    doc = pymupdf.open()
    first = _new_page(doc, 595, 842)
    first.show_pdf_page(pymupdf.Rect(60, 60, 540, 780), _mpl_plot((6, 9)), 0)
    second = _new_page(doc, 595, 842)
    if where == "top":
        second.insert_text((72, 80), "Fig. 4. Chromatograms of three standards.", fontsize=9)
        _body(second, 120, 50)
    else:
        _body(second, 60, 52)
        second.insert_text((72, 760), "Fig. 4. Chromatograms of three standards.", fontsize=9)
    third = _new_page(doc, 595, 842)
    third.show_pdf_page(pymupdf.Rect(60, 60, 540, 780), _mpl_plot((6, 9), 4), 0)
    report = _report(_save(doc, tmp_path))
    numbered = [(c.page_number, c.figure_number) for c in report.candidates]
    assert numbered == ([(1, "4"), (3, None)] if where == "top" else [(1, None), (3, "4")])
    assert "caption_match_uncertain" in _codes(next(c for c in report.candidates if c.figure_number))


def test_caption_claims_a_full_page_plot_drawn_with_few_paths(tmp_path: Path) -> None:
    """A full-page plot below the uncaptioned path minimum is found when a caption on the next page names it."""
    doc = pymupdf.open()
    first = _new_page(doc, 595, 842)
    first.draw_rect(pymupdf.Rect(80, 80, 520, 760), width=0.8)
    first.draw_polyline([(80 + 4.4 * k, 700 - 500 * np.exp(-(((k - 50) / 8) ** 2))) for k in range(101)], width=0.8)
    for k in range(6):
        first.draw_line((80 + 88 * k, 760), (80 + 88 * k, 764), width=0.5)
        first.insert_text((76 + 88 * k, 776), str(5 * k), fontsize=8)
    second = _new_page(doc, 595, 842)
    second.insert_text((72, 80), "Fig. 9. Chromatogram on the previous page.", fontsize=9)
    _body(second, 120, 50)
    report = _report(_save(doc, tmp_path))
    [cand] = report.candidates
    assert (cand.page_number, cand.figure_number) == (1, "9") and "caption_match_uncertain" in _codes(cand)
    assert report.unplaced == []


def test_plural_figure_word_is_not_read_as_a_supplementary_label() -> None:
    """'Figs 3 and 4 ...' (no dot) is a mention, not the caption of figure S3."""
    from chromfig.figures import _parse_label

    cfg = FigureConfig()
    assert _parse_label("Figs 3 and 4 show the elution of the samples", False, cfg) is None
    assert _parse_label("Figures 3 and 4 show the elution", False, cfg) is None
    assert _parse_label("Fig. S3. Supplementary chromatogram", False, cfg).number == "S3"
    assert _parse_label("Figure S12 Elution profiles", False, cfg).number == "S12"
    assert _parse_label("Fig. 3. Elution profiles", False, cfg).number == "3"


def test_render_resolution_is_capped_by_pixel_count(tmp_path: Path) -> None:
    """foundation-11: a poster-sized vector figure is rendered below 600 dpi, and the reduction is flagged."""
    from chromfig.figures import _render_dpi

    doc = pymupdf.open()
    page = _new_page(doc, 2000, 2000)
    page.show_pdf_page(pymupdf.Rect(100, 100, 1900, 1500), _mpl_plot(), 0)
    page.insert_text((100, 1550), "Fig. 1. Chromatogram printed on a poster page.", fontsize=24)
    path = _save(doc, tmp_path)
    cfg = FigureConfig()
    [cand] = locate_figures(open_pdf(path), path, cfg)
    width, height = cand.bbox_pt[2] - cand.bbox_pt[0], cand.bbox_pt[3] - cand.bbox_pt[1]
    dpi = _render_dpi(cand, cfg)
    assert dpi < cfg.render_vector_dpi
    assert (width * dpi / 72) * (height * dpi / 72) <= cfg.render_max_pixels
    assert (width * (dpi + 0.2) / 72) * (height * (dpi + 0.2) / 72) > cfg.render_max_pixels  # lowered no further than needed
    flag = next(f for f in cand.flags if f.code == "render_resolution_reduced")
    assert flag.details["render_dpi"] == dpi and flag.details["wanted_dpi"] == cfg.render_vector_dpi
    # A small cap is rendered for real (the default cap is not rendered here, to spare memory).
    small = FigureConfig(render_max_pixels=2e6)
    [small_cand] = locate_figures(open_pdf(path), path, small)
    raster = render_figure(open_pdf(path), small_cand, small)
    assert raster.dpi == _render_dpi(small_cand, small)
    assert raster.rgb.shape[0] * raster.rgb.shape[1] <= 2e6 * 1.01  # pixel rounding at the edges


def test_journal_page_figures_are_not_capped(tmp_path: Path) -> None:
    """A whole A4 page at the 800 dpi ceiling stays under the cap, so journal figures keep their resolution."""
    path = _born_digital_two_figures(tmp_path)
    for cand in locate_figures(open_pdf(path), path, FigureConfig()):
        assert "render_resolution_reduced" not in _codes(cand)
    assert (595 * 800 / 72) * (842 * 800 / 72) <= FigureConfig().render_max_pixels


def test_pdf_tokens_use_the_configured_text_settings(tmp_path: Path) -> None:
    """foundation-6: tick-label words follow figures.pdfio, the settings the configuration hash records."""
    opened, cand = _single_vector_candidate(tmp_path)
    raster = render_figure(opened, cand, FigureConfig())
    default = {t.text for t in pdf_tokens_for_figure(opened, cand, raster, FigureConfig())}
    assert "10^5" in default
    # With a script size ratio of 0.5, the 5.6 pt "5" beside the 8 pt "10" (ratio 0.7) is not a superscript.
    no_scripts = FigureConfig(pdfio=PdfIoConfig(script_size_ratio=0.5))
    changed = {t.text for t in pdf_tokens_for_figure(opened, cand, raster, no_scripts)}
    assert "10^5" not in changed
