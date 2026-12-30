"""Tests for pdfio: page text rebuilt from OCR words, and the record of damaged PDFs.

Every PDF is generated with PyMuPDF in a temporary folder, so the expected text and
geometry are known exactly.
"""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from chromfig.figures import FigureConfig, locate_figures_report
from chromfig.models import TextToken
from chromfig.pdfio import (
    PdfIoConfig,
    _ocr_pieces,
    _pieces_to_lines,
    open_pdf,
    page_text_lines,
    pdf_health,
    pdf_provenance,
    take_mupdf_warnings,
    to_reading_frame,
)

PAGE = (595.0, 842.0)

# One printed caption line as Tesseract boxes it (points; measured by the review on a real
# Tesseract 5.3.4 read of a 9 pt line): box heights follow the letters, so "of", "a" and
# "standard" (no descender) are much lower than "polystyrene"; word gaps are about 3 pt.
CAPTION_WORDS = [
    ("Figure", 72.0, 8.55),
    ("1.", 104.0, 6.40),
    ("Chromatogram", 116.0, 8.55),
    ("of", 176.0, 6.96),
    ("a", 186.8, 5.17),
    ("polystyrene", 194.2, 8.75),
    ("standard", 242.9, 6.96),
    ("measured", 280.6, 6.96),
]
WIDTH_PER_CHAR = 4.3  # pt, a 9 pt serif


def _tokens(words, baseline: float = 100.0, scale: float = 1.0) -> list[TextToken]:
    """OCR tokens in render pixels (``scale`` px per pt) with box bottoms on the baseline (descenders ignored)."""
    out = []
    for text, x0, height in words:
        x1 = x0 + WIDTH_PER_CHAR * len(text)
        out.append(TextToken(text, (x0 * scale, (baseline - height) * scale, x1 * scale, baseline * scale), 95.0, "ocr"))
    return out


def test_ocr_words_of_x_height_letters_are_not_glued_to_their_neighbours() -> None:
    """foundation-5: words with only x-height letters were taken for subscripts and glued on."""
    pieces = _ocr_pieces(_tokens(CAPTION_WORDS), 1.0, PAGE, 0)
    lines = _pieces_to_lines(pieces, PAGE, "ocr", PdfIoConfig())
    assert [line.text for line in lines] == ["Figure 1. Chromatogram of a polystyrene standard measured"]
    # One printed line has one text size: the tallest box of the line.
    assert {round(p.size, 2) for p in pieces} == {8.75}
    assert all(p.space_before for p in pieces)


def test_two_ocr_lines_with_x_height_words_stay_two_lines() -> None:
    """The review saw "The molar" / "mass of ..." split apart; each printed line must stay whole."""
    first = [("The", 72.0, 8.6), ("molar", 92.0, 8.6), ("mass", 121.0, 5.2), ("of", 143.0, 7.0), ("a", 155.0, 5.2), ("sample", 163.0, 8.7)]
    second = [("was", 72.0, 5.2), ("determined", 92.0, 8.6), ("as", 143.0, 5.2), ("described", 157.0, 8.6)]
    tokens = _tokens(first, baseline=100.0) + _tokens(second, baseline=114.0)
    lines = _pieces_to_lines(_ocr_pieces(tokens, 1.0, PAGE, 0), PAGE, "ocr", PdfIoConfig())
    assert sorted(line.text for line in lines) == ["The molar mass of a sample", "was determined as described"]


def test_ocr_line_height_is_not_shared_across_a_column_gutter() -> None:
    """Words of two columns at the same height keep their own line heights."""
    # The left column is body text (most words on the page), the right one a short heading,
    # so the page median (and its 0.8 floor) is set by the body text, as on a real page.
    left = [("small", 60.0, 5.0), ("print", 85.0, 7.0), ("body", 110.0, 7.0), ("text", 132.0, 7.0), ("here", 154.0, 7.0)]
    right = [("Large", 320.0, 14.0), ("heading", 350.0, 14.0)]
    pieces = _ocr_pieces(_tokens(left) + _tokens(right), 1.0, PAGE, 0)
    sizes = {p.text: p.size for p in pieces}
    assert sizes["small"] == pytest.approx(sizes["print"]) and sizes["small"] < 10.0
    assert sizes["Large"] == pytest.approx(14.0)


@pytest.mark.parametrize("rotation", [90, 270])
def test_rotated_page_ocr_sizes_come_from_text_height_not_word_length(rotation: int) -> None:
    """foundation-12: on sideways pages the display-frame box height is the length of the word."""
    upright = _ocr_pieces(_tokens(CAPTION_WORDS), 1.0, PAGE, 0)
    tokens = []
    for piece in upright:
        # Place each word as it appears on a page whose text reads sideways, in display coordinates.
        frame = (piece.x0, piece.y0, piece.x1, piece.y1)
        from chromfig.pdfio import from_reading_frame

        display = from_reading_frame(frame, rotation, PAGE)
        tokens.append(TextToken(piece.text, display, 95.0, "ocr", rotation))
    turned = _ocr_pieces(tokens, 1.0, PAGE, rotation)
    assert {round(p.size, 2) for p in turned} == {8.75}
    lines = _pieces_to_lines(turned, PAGE, "ocr", PdfIoConfig())
    assert [line.text for line in lines] == ["Figure 1. Chromatogram of a polystyrene standard measured"]
    assert all(line.rotation == rotation for line in lines)
    assert to_reading_frame(lines[0].bbox_pt, rotation, PAGE)[0] == pytest.approx(72.0)


def _image_only_page(tmp_path: Path) -> Path:
    """A born-digital caption page rasterised at 200 dpi into an image-only PDF (as the review did)."""
    source = pymupdf.open()
    page = source.new_page(width=PAGE[0], height=PAGE[1])
    texts = [
        "Figure 1. Chromatogram of a polystyrene standard measured at the critical point.",
        "The molar mass of a sample was determined as described in the text above.",
    ]
    y = 100.0
    for text in texts:
        page.insert_text((72, y), text, fontsize=9, fontname="tiro")
        y += 14
    for _ in range(10):
        page.insert_text((72, y + 20), "Body text on the critical diagram of a polymer series in a column.", fontsize=10, fontname="tiro")
        y += 14
    pixmap = page.get_pixmap(dpi=200)
    doc = pymupdf.open()
    scan = doc.new_page(width=PAGE[0], height=PAGE[1])
    scan.insert_image(scan.rect, pixmap=pixmap)
    path = tmp_path / "scan.pdf"
    doc.save(path)
    return path


def test_real_tesseract_page_text_keeps_word_spaces(tmp_path: Path) -> None:
    from chromfig.ocr import OcrEngine

    engine = OcrEngine()
    if not engine.available:
        pytest.skip("Tesseract is not installed")
    doc = pymupdf.open(_image_only_page(tmp_path))
    lines = [line.text for line in page_text_lines(doc[0], engine, PdfIoConfig())]
    doc.close()
    assert "Figure 1. Chromatogram of a polystyrene standard measured at the critical point." in lines
    assert "The molar mass of a sample was determined as described in the text above." in lines


# ---------------------------------------------------------------------------
# Damaged PDFs (foundation-3)
# ---------------------------------------------------------------------------


def _figure_pdf(tmp_path: Path) -> Path:
    doc = pymupdf.open()
    page = doc.new_page(width=PAGE[0], height=PAGE[1])
    page.draw_rect(pymupdf.Rect(100, 100, 450, 360), width=0.8)
    for k in range(40):
        x = 110 + 8 * k
        page.draw_line((x, 340 - 4 * (k % 9)), (x + 8, 340 - 4 * ((k + 1) % 9)), width=0.6)
    for k in range(8):
        page.insert_text((110 + 40 * k, 375), str(10 * k), fontsize=8)
    page.insert_text((80, 400), "Fig. 1. Chromatogram of a polystyrene standard at the critical point of adsorption.", fontsize=9)
    y = 430
    for _ in range(20):
        page.insert_text((72, y), "Body text line about the separation of polymers by liquid chromatography.", fontsize=10)
        y += 13
    path = tmp_path / "intact.pdf"
    doc.save(path, garbage=0, deflate=False)
    return path


def test_intact_pdf_is_not_reported_as_damaged(tmp_path: Path) -> None:
    path = _figure_pdf(tmp_path)
    assert pdf_provenance(path)["mupdf"] == {"repaired": False, "content_errors": 0, "n_warnings": 0, "warnings": []}
    report = locate_figures_report(open_pdf(path), path, FigureConfig())
    assert not report.pdf_damaged and len(report.candidates) == 1
    assert "pdf_damaged" not in {f.code for f in report.candidates[0].flags}


def test_truncated_pdf_is_recorded_as_repaired_with_lost_content(tmp_path: Path) -> None:
    """A third of a PDF opens after a silent repair; the repair and the lost streams are recorded."""
    data = _figure_pdf(tmp_path).read_bytes()
    path = tmp_path / "truncated.pdf"
    path.write_bytes(data[: len(data) // 3])
    provenance = pdf_provenance(path)
    assert provenance["mupdf"]["repaired"] is True
    assert provenance["mupdf"]["n_warnings"] >= 1 and provenance["mupdf"]["warnings"]
    report = locate_figures_report(open_pdf(path), path, FigureConfig())
    assert report.pdf_damaged and report.pdf["repaired"] is True


def test_repaired_pdf_figures_carry_the_damage_flag(tmp_path: Path) -> None:
    """A broken cross-reference pointer is repaired; the figure survives and says the file was repaired."""
    data = _figure_pdf(tmp_path).read_bytes()
    position = data.rindex(b"startxref")
    path = tmp_path / "bad_xref.pdf"
    path.write_bytes(data[:position] + b"startxref\n999999\n%%EOF\n")
    report = locate_figures_report(open_pdf(path), path, FigureConfig())
    assert report.pdf["repaired"] is True
    assert len(report.candidates) == 1
    flag = next(f for f in report.candidates[0].flags if f.code == "pdf_damaged")
    assert flag.severity == "warning" and flag.details["repaired"] is True


def test_warning_store_is_cleared_when_a_pdf_is_opened(tmp_path: Path) -> None:
    data = _figure_pdf(tmp_path).read_bytes()
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(data[: len(data) // 3])
    open_pdf(broken).close()
    intact = open_pdf(_figure_pdf(tmp_path))
    health = pdf_health(intact, take_mupdf_warnings())
    assert health.warnings == () and not health.damaged
