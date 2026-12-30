"""Integration of the ink audit (audit.py) and the selectable OCR engine (textread.py, ocr_rapid.py).

End-to-end tests run the real pipeline on a generated benchmark PDF (text layer only, no OCR).
Tests that need RapidOCR are skipped when it is not installed; tests that need it to be
missing are skipped when it is installed.
"""

from __future__ import annotations

import importlib.util
import json
import os
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from chromfig import pipeline
from chromfig.benchmark.generate import generate_cases, list_cases
from chromfig.cli import main
from chromfig.config import OCR_ENGINES, ConfigError, PipelineConfig, load_config
from chromfig.export import AUDIT_STATEMENT
from chromfig.flags import FLAG_DEFINITIONS, make_flag
from chromfig.models import Axis, AxisCalibration, FigureCandidate, FigureRaster, FigureResult, Panel, Series, TextToken
from chromfig.ocr import OcrConfig
from chromfig.ocr_rapid import RapidOcrConfig, RapidOcrEngine, tighten_box
from chromfig.overlay import _PALETTE, AUDIT_COLOURS, write_overlay
from chromfig.pipeline import _set_status, panel_outcome, process_pdf
from chromfig.textread import ENGINE_ROUTES, EngineReader, OcrEngineUnavailable, make_reader, require_engine

RAPID_INSTALLED = importlib.util.find_spec("rapidocr") is not None and importlib.util.find_spec("onnxruntime") is not None
CASE = "err_cd_xerr__vector"  # three series, vector route, tick labels in the text layer
NO_OCR = {"use_ocr": False}


@pytest.fixture(scope="module")
def case_pdf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("integ_bench")
    generate_cases([c for c in list_cases("smoke") if c.case_id == CASE], out, seed=20261108)
    return out / "pdfs" / f"{CASE}.pdf"


def _metadata(out: Path) -> dict[str, Any]:
    found = sorted(out.rglob("*.json"))
    found = [p for p in found if p.name != "run_manifest.json"]
    assert len(found) == 1, found
    return json.loads(found[0].read_text(encoding="utf-8"))


def _drop_last_series(monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulate an extractor that loses one trace, so that the audit has something to find."""
    vector, raster = pipeline.extract_vector_series, pipeline.extract_raster_series
    monkeypatch.setattr(pipeline, "extract_vector_series", lambda *a, **k: vector(*a, **k)[:-1])
    monkeypatch.setattr(pipeline, "extract_raster_series", lambda *a, **k: raster(*a, **k)[:-1])


# ---------------------------------------------------------------------------
# Part A: the audit stage in the pipeline
# ---------------------------------------------------------------------------


def test_audit_runs_end_to_end_and_its_flags_reach_metadata_and_review(case_pdf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _drop_last_series(monkeypatch)
    out = tmp_path / "out"
    [result] = process_pdf(case_pdf, out, load_config(NO_OCR))
    panel = result.panels[0]
    assert panel.audit is not None and panel.audit["metrics"]["n_series"] == len(panel.series) == 2
    audit_codes = [f.code for f in panel.flags if f.code.startswith("audit_")] + [f.code for s in panel.series for f in s.flags if f.code.startswith("audit_")]
    assert audit_codes, "the lost trace must be flagged"
    assert result.review_recommended
    assert any("audit_" in reason for reason in result.review_reasons)
    assert panel.outcome.state == "doubtful"
    data = _metadata(out)
    assert data["audit"]["enabled"] is True and data["audit"]["statement"] == AUDIT_STATEMENT
    assert "not a validation" in data["audit"]["role"]
    assert data["audit"]["summary"]["look_at_overlay_first"] is True
    meta_panel = data["panels"][0]
    assert meta_panel["audit"]["metrics"]["n_flags"] >= 1
    assert {f["code"] for f in meta_panel["flags"]} >= {c for c in audit_codes if c in {f.code for f in panel.flags}}
    assert any("audit_" in reason for reason in data["review_reasons"])


def test_quiet_audit_is_recorded_but_is_not_a_validation(case_pdf: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    [result] = process_pdf(case_pdf, out, load_config(NO_OCR))
    [quiet] = process_pdf(case_pdf, tmp_path / "off", load_config({**NO_OCR, "run_audit": False}))
    assert result.panels[0].audit is not None and quiet.panels[0].audit is None
    # the audit never upgrades a status and never changes values
    assert result.status == quiet.status
    for a, b in zip(result.panels[0].series, quiet.panels[0].series):
        assert np.array_equal(a.x, b.x) and np.array_equal(a.y, b.y, equal_nan=True)
    data = _metadata(out)
    assert "93 of 120" in data["audit"]["statement"] and "in-sample" in data["audit"]["statement"]


def test_an_audit_exception_does_not_lose_the_figure(case_pdf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    [reference] = process_pdf(case_pdf, tmp_path / "ref", load_config({**NO_OCR, "run_audit": False}))

    def explode(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("audit exploded")

    monkeypatch.setattr(pipeline, "audit_panel", explode)
    out = tmp_path / "out"
    [result] = process_pdf(case_pdf, out, load_config(NO_OCR))
    assert [len(p.series) for p in result.panels] == [len(p.series) for p in reference.panels]
    flag = next(f for f in result.panels[0].flags if f.code == "audit_failed")
    # a warning since repair round 7 (lead decision): the safety net did not run, so the panel is sent to review
    assert flag.severity == "warning" and "audit exploded" in flag.message
    assert any("audit_failed" in r for r in result.review_reasons) and result.review_recommended
    assert reference.status in ("digitized", "partial") and result.status == "partial", "the same data, never called digitized without review"
    data = _metadata(out)
    assert "error" in data["panels"][0]["audit"] and data["audit"]["n_panels_audit_failed"] == 1
    assert list(out.rglob("*.csv")), "the figure's data were still written"


def _calibration() -> AxisCalibration:
    return AxisCalibration(scale="linear", slope=1.0, intercept=0.0, method="tick_labels", n_ticks_used=4, rms_px=0.1, max_abs_px=0.2)


def _plain_panel(*flags_on_series: str) -> Panel:
    made = Panel(panel_id="main", bbox=(20.0, 10.0, 480.0, 340.0), plot_rect=(50.0, 100.0, 450.0, 300.0),
                 axes=[Axis("x", "bottom", calibration=_calibration(), line_pos=300.0, line_start=50.0, line_end=450.0),
                       Axis("y", "left", calibration=_calibration(), line_pos=50.0, line_start=100.0, line_end=300.0)])
    item = Series("s1", "continuous_curve", np.array([100.0, 200.0, 300.0]), np.array([150.0, 200.0, 250.0]))
    item.x, item.y = item.u.copy(), item.v.copy()
    item.flags = [make_flag(code, scope="series") for code in flags_on_series]
    made.series = [item]
    return made


def test_straight_line_note_does_not_trigger_review() -> None:
    assert FLAG_DEFINITIONS["audit_series_straight"][0] == "info"
    noted = _plain_panel("audit_series_straight")
    assert panel_outcome(noted).state == "digitized" and not panel_outcome(noted).review_reasons
    result = FigureResult(candidate=FigureCandidate("p001_fig01", "paper.pdf", 1, (600.0, 800.0), (0.0, 0.0, 100.0, 100.0)), panels=[noted])
    _set_status(result, True)
    pipeline._set_review(result)
    assert result.status == "digitized" and not result.review_recommended
    # a real audit warning on the same panel does make it doubtful
    warned = _plain_panel("audit_series_straight", "audit_points_off_ink")
    assert panel_outcome(warned).state == "doubtful" and panel_outcome(warned).review_reasons == ["series s1: audit_points_off_ink"]


def test_audit_switch_enters_the_hash_and_is_on_by_default() -> None:
    base = PipelineConfig()
    assert base.run_audit is True
    assert base.with_overrides({"run_audit": False}).stable_hash() != base.stable_hash()
    assert base.with_overrides({"audit": {"ink_contrast": 70.0}}).stable_hash() != base.stable_hash()


def test_overlay_outlines_audit_regions_in_colours_not_used_for_series(tmp_path: Path) -> None:
    def rgb(code: str) -> np.ndarray:
        return np.array([int(code[i : i + 2], 16) for i in (1, 3, 5)], float)

    for colour in set(AUDIT_COLOURS.values()):
        assert min(np.linalg.norm(rgb(colour) - rgb(p)) for p in _PALETTE) >= 100
    item = _plain_panel()
    item.audit = {"panel_id": "main", "metrics": {"n_flags": 1}, "regions": [{"kind": "missed_trace", "bbox": [120.0, 130.0, 260.0, 220.0]}, {"kind": "curve_remain", "bbox": [300.0, 130.0, 400.0, 220.0]}]}
    result = FigureResult(candidate=FigureCandidate("p001_fig01", "paper.pdf", 1, (600.0, 800.0), (0.0, 0.0, 100.0, 100.0)), panels=[item], status="partial")
    raster = FigureRaster(rgb=np.full((400, 500, 3), 255, dtype=np.uint8), dpi=300.0, origin_pt=(0.0, 0.0))
    path = tmp_path / "overlay.png"
    write_overlay(result, raster, path)
    image = np.asarray(Image.open(path).convert("RGB")).astype(float)
    maroon = np.linalg.norm(image - rgb(AUDIT_COLOURS["missed_trace"]), axis=2) < 60
    rows, cols = np.nonzero(maroon)
    assert rows.size > 20
    assert 115 <= cols.min() and cols.max() <= 265 and 125 <= rows.min() and rows.max() <= 225  # only the drawn region
    # the diagnostic region kind is not drawn
    assert not maroon[:, 290:].any()


# ---------------------------------------------------------------------------
# Part B: engine selection
# ---------------------------------------------------------------------------


def test_engine_setting_is_validated_and_enters_the_hash() -> None:
    base = PipelineConfig()
    assert base.ocr_engine == "tesseract" and OCR_ENGINES == ("tesseract", "rapid", "combined", "tesseract_rapid_titles")
    hashes = {base.with_overrides({"ocr_engine": name}).stable_hash() for name in OCR_ENGINES}
    assert len(hashes) == len(OCR_ENGINES)  # every engine choice gives its own configuration hash
    assert base.with_overrides({"rapid": {"tighten_margin_px": 2.0}}).stable_hash() != base.stable_hash()
    with pytest.raises(ConfigError):
        base.with_overrides({"ocr_engine": "paddle"})


def test_default_reader_is_tesseract_with_provenance_keys() -> None:
    reader = make_reader(PipelineConfig())
    assert isinstance(reader, EngineReader) and reader.name == "tesseract"
    versions = reader.versions()
    assert set(versions) == {"ocr_engine", "tesseract", "rapidocr", "onnxruntime"}
    assert versions["ocr_engine"] == "tesseract" and versions["rapidocr"] is None
    assert make_reader(load_config(NO_OCR)) is None


def test_provenance_records_engine_and_versions(case_pdf: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    pipeline.process_paths([case_pdf], out, load_config(NO_OCR))
    manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    for software in (manifest["software"], _metadata(out)["software"]):
        assert {"ocr_engine", "tesseract", "rapidocr", "onnxruntime"} <= set(software)
    assert manifest["config"]["ocr_engine"] == "tesseract"
    assert _metadata(out)["ocr"] == {"engine": None, "routes": None}  # use_ocr is false


@pytest.mark.skipif(RAPID_INSTALLED, reason="RapidOCR is installed")
@pytest.mark.parametrize("engine", ["rapid", "combined"])
def test_missing_rapidocr_stops_with_a_clear_message(engine: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(OcrEngineUnavailable, match="chromfig\\[rapid\\]"):
        require_engine(engine)
    with pytest.raises(OcrEngineUnavailable):
        make_reader(load_config({"ocr_engine": engine}))
    with pytest.raises(OcrEngineUnavailable):
        pipeline.process_paths([tmp_path / "none.pdf"], tmp_path / "out", load_config({"ocr_engine": engine}))
    with pytest.raises(SystemExit) as stopped:
        main(["run", str(tmp_path), "-o", str(tmp_path / "out"), "--ocr-engine", engine])
    assert stopped.value.code == 2 and "RapidOCR" in capsys.readouterr().err
    require_engine("tesseract")  # never needs RapidOCR
    pipeline.process_paths([], tmp_path / "noocr", load_config({"ocr_engine": engine, "use_ocr": False}))  # no OCR, no check


class _Recorder:
    """A stand-in engine that records which reads reach it."""

    def __init__(self, name: str) -> None:
        self.name, self.calls, self.available, self.version, self.failures, self.cfg = name, [], True, f"{name} 1", 0, OcrConfig()

    def figure_tokens(self, rgb: Any) -> list[TextToken]:
        self.calls.append("figure_tokens")
        return [TextToken(self.name, (0.0, 0.0, 10.0, 10.0), 90.0, "ocr", 0)]

    def words(self, image: Any, **kwargs: Any) -> list[TextToken]:
        self.calls.append("words")
        return []

    def read_line(self, image: Any, **kwargs: Any) -> tuple[str, float]:
        self.calls.append("read_line")
        return "1", 90.0

    def targeted_number(self, image: Any, rotate: int = 0) -> tuple[str, float]:
        self.calls.append("targeted_number")
        return "1", 90.0


@pytest.mark.parametrize("name", ["tesseract", "rapid", "combined", "tesseract_rapid_titles"])
def test_each_read_goes_to_the_engine_the_route_names(name: str) -> None:
    tess, rapid = _Recorder("tesseract"), _Recorder("rapid")
    merger = types.SimpleNamespace(merge=lambda t, r: [*t, *r])
    reader = EngineReader(name, tesseract=tess, rapid=rapid if name != "tesseract" else None, combined=merger if name == "combined" else None)
    image = np.zeros((4, 4, 3), np.uint8)
    reader.figure_tokens(image)
    reader.title_words(image, rotate=90)
    reader.words(image)
    reader.read_line(image, whitelist="0123456789")
    reader.targeted_number(image)
    route = ENGINE_ROUTES[name]
    for read in ("title_words", "words", "read_line", "targeted_number"):
        engine = route[read].rstrip("*")
        called = (tess if engine == "tesseract" else rapid).calls
        assert ("words" if read == "title_words" else read) in called, (name, read)
    # The stand-ins read nothing: only "rapid_else_tesseract" asks Tesseract after RapidOCR's empty title read.
    expected = (route["words"] == "tesseract") + (route["title_words"] in ("tesseract", "rapid_else_tesseract"))
    assert tess.calls.count("words") == expected, (name, tess.calls)
    assert reader.title_reads == {"tesseract": 0, "rapid": 0, "none": 1}  # nothing usable was read by either engine
    if name == "combined":
        assert "figure_tokens" in tess.calls and "figure_tokens" in rapid.calls
    assert reader.cfg is tess.cfg  # separator thresholds stay Tesseract's


def test_a_rapidocr_error_is_a_failed_read_not_a_lost_figure() -> None:
    tess, rapid = _Recorder("tesseract"), _Recorder("rapid")

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("onnx went away")

    rapid.figure_tokens = boom  # type: ignore[method-assign]
    reader = EngineReader("combined", tesseract=tess, rapid=rapid, combined=types.SimpleNamespace(merge=lambda t, r: [*t, *r]))
    assert [t.text for t in reader.figure_tokens(np.zeros((4, 4, 3), np.uint8))] == ["tesseract"]
    assert reader.failures == 1


# ---------------------------------------------------------------------------
# Box tightening: text next to a curve
# ---------------------------------------------------------------------------


def _font(size: int) -> Any:
    for path in (r"C:\Windows\Fonts\arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def _label_beside_curve() -> tuple[np.ndarray, tuple[float, float, float, float], np.ndarray]:
    """A label with a horizontal curve 6 px above its ink; returns image, label ink box and curve mask."""
    img = Image.new("RGB", (400, 160), "white")
    d = ImageDraw.Draw(img)
    d.text((80, 70), "PS 35k", fill="black", font=_font(26))
    arr = np.asarray(img).copy()
    ys, xs = np.nonzero(arr.min(axis=2) < 128)
    ink = (xs.min() - 0.5, ys.min() - 0.5, xs.max() + 0.5, ys.max() + 0.5)
    curve = np.zeros(arr.shape[:2], bool)
    top = int(ys.min()) - 7
    curve[top : top + 2, 40:360] = True  # a 2 px trace running just above the label
    arr[curve] = (200, 30, 30)
    return arr, ink, curve


def test_tighten_box_drops_the_margin_where_a_curve_runs() -> None:
    arr, ink, curve = _label_beside_curve()
    height = ink[3] - ink[1]
    loose = (ink[0] - 0.5 * height, ink[1] - 0.5 * height, ink[2] + 0.5 * height, ink[3] + 0.5 * height)  # like the detector polygon
    rows, cols = np.nonzero(curve)
    assert ((rows >= loose[1]) & (rows <= loose[3])).any(), "the setup must put the curve inside the loose box"
    gray = arr.min(axis=2)
    tight = tighten_box(gray, loose, 0, RapidOcrConfig())
    margin = RapidOcrConfig().tighten_margin_px
    assert tight[1] >= ink[1] - margin - 0.01 and tight[3] <= ink[3] + margin + 0.01
    assert tight[0] >= ink[0] - margin - 0.01 and tight[2] <= ink[2] + margin + 0.01
    covered = (rows >= tight[1] + 0.5) & (rows <= tight[3] - 0.5) & (cols >= tight[0] + 0.5) & (cols <= tight[2] - 0.5)
    assert not covered.any(), "the tightened box must not mask the curve"
    # sideways text: the same rule across x
    turned = np.ascontiguousarray(np.rot90(gray, k=1))
    w = gray.shape[1]  # numpy.rot90 k=1: (row, col) -> (w - 1 - col, row)
    loose90 = (loose[1], w - 1 - loose[2], loose[3], w - 1 - loose[0])
    t90 = tighten_box(turned, loose90, 90, RapidOcrConfig())
    assert t90[2] - t90[0] <= (ink[3] - ink[1]) + 2 * margin + 0.01
    # a box over blank paper is left alone
    assert tighten_box(np.full((50, 50), 255, np.uint8), (5.0, 5.0, 40.0, 40.0), 0) == (5.0, 5.0, 40.0, 40.0)


@pytest.mark.skipif(not RAPID_INSTALLED, reason="RapidOCR is not installed")
def test_rapidocr_tokens_leave_the_adapter_tight_to_the_ink() -> None:
    arr, ink, curve = _label_beside_curve()
    engine = RapidOcrEngine(RapidOcrConfig(intra_op_threads=2))
    tokens = [t for t in engine.figure_tokens(arr) if t.rotation == 0]
    assert tokens, "RapidOCR read nothing"
    rows, cols = np.nonzero(curve)
    margin = RapidOcrConfig().tighten_margin_px
    for t in tokens:
        assert t.bbox[3] - t.bbox[1] <= (ink[3] - ink[1]) + 2 * margin + 0.01, t
        covered = (rows >= t.bbox[1] + 0.5) & (rows <= t.bbox[3] - 0.5) & (cols >= t.bbox[0] + 0.5) & (cols <= t.bbox[2] - 0.5)
        assert not covered.any(), t
    loose = RapidOcrEngine(RapidOcrConfig(intra_op_threads=2, tighten_boxes=False)).figure_tokens(arr)
    assert max(t.bbox[3] - t.bbox[1] for t in loose) > max(t.bbox[3] - t.bbox[1] for t in tokens)
    words = engine.words(arr)
    assert words and all(t.bbox[3] - t.bbox[1] <= (ink[3] - ink[1]) + 2 * margin + 0.01 for t in words)


@pytest.mark.skipif(not RAPID_INSTALLED, reason="RapidOCR is not installed")
def test_combined_reader_builds_and_reports_versions() -> None:
    reader = make_reader(load_config({"ocr_engine": "combined"}))
    versions = reader.versions()
    assert versions["ocr_engine"] == "combined" and versions["rapidocr"] == "3.10.0" and versions["onnxruntime"]
    assert reader.available
