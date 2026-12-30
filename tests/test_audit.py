"""Tests of the independent audit stage (chromfig.audit) on synthetic figures.

Every check is tested in both directions: it fires on the defect and stays quiet
on the correct case. A final test checks that the audit never changes the series.
"""

from __future__ import annotations

import copy
import json
import math

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from chromfig.audit import AuditConfig, PanelAudit, attach_audit, audit_panel, summarise
from chromfig.flags import FLAG_DEFINITIONS
from chromfig.models import Axis, Panel, Series, TextToken, Tick

W, H = 640, 460
PLOT = (60.0, 30.0, 600.0, 400.0)  # x0, y0, x1, y1 of the plot area
BLACK = (0, 0, 0)
RED = (220, 30, 30)
BLUE = (30, 60, 220)


def canvas() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = PLOT
    d.line([(x0, y1), (x1, y1)], fill=BLACK, width=2)  # x axis
    d.line([(x0, y0), (x0, y1)], fill=BLACK, width=2)  # y axis
    for k in range(6):
        u = x0 + k * (x1 - x0) / 5
        d.line([(u, y1), (u, y1 + 8)], fill=BLACK, width=2)
    for k in range(5):
        v = y1 - k * (y1 - y0) / 4
        d.line([(x0 - 8, v), (x0, v)], fill=BLACK, width=2)
    return img, d


def make_panel(series: list[Series], **kw) -> Panel:
    x0, y0, x1, y1 = PLOT
    xt = [Tick(pos=x0 + k * (x1 - x0) / 5, length_px=8) for k in range(6)]
    yt = [Tick(pos=y1 - k * (y1 - y0) / 4, length_px=8) for k in range(5)]
    axes = [
        Axis("x", "bottom", line_pos=y1, line_start=x0, line_end=x1, thickness=2, ticks=xt),
        Axis("y", "left", line_pos=x0, line_start=y0, line_end=y1, thickness=2, ticks=yt),
    ]
    return Panel(panel_id="main", bbox=(0, 0, W, H), plot_rect=PLOT, axes=axes, series=series, **kw)


def gauss_curve(center: float, height: float, width: float, u0: float = 70, u1: float = 590) -> tuple[np.ndarray, np.ndarray]:
    u = np.arange(u0, u1 + 1, 1.0)
    v = PLOT[3] - 10 - height * np.exp(-0.5 * ((u - center) / width) ** 2)
    return u, v


def draw_curve(d: ImageDraw.ImageDraw, u: np.ndarray, v: np.ndarray, colour=BLACK, width: int = 2) -> None:
    d.line(list(zip(u.tolist(), v.tolist())), fill=colour, width=width)


def curve_series(sid: str, u: np.ndarray, v: np.ndarray, colour=BLACK, width: float = 2.0, step: int = 1) -> Series:
    return Series(series_id=sid, series_type="continuous_curve", u=u[::step].copy(), v=v[::step].copy(), color_rgb=colour,
                  stroke_width_px=width, sampling={"method": "column_centroid"})


def marker_series(sid: str, pts: list[tuple[float, float]], colour=BLACK, d: float = 12.0, filled: bool = True, **kw) -> Series:
    arr = np.asarray(pts, float)
    return Series(series_id=sid, series_type="measured_marker", u=arr[:, 0].copy(), v=arr[:, 1].copy(), color_rgb=colour,
                  marker_shape="circle", marker_filled=filled, sampling={"method": "marker_centroid", "marker_diameter_px": d}, **kw)


def draw_markers(d: ImageDraw.ImageDraw, pts, colour=BLACK, size: float = 12.0, filled: bool = True, shape: str = "circle") -> None:
    r = size / 2
    for (u, v) in pts:
        box = (u - r, v - r, u + r, v + r)
        if shape == "square":
            d.rectangle(box, fill=colour if filled else None, outline=colour, width=2)
        else:
            d.ellipse(box, fill=colour if filled else None, outline=colour, width=2)


def codes(audit: PanelAudit) -> list[str]:
    return [f.code for f in audit.flags]


def rgb(img: Image.Image) -> np.ndarray:
    return np.asarray(img, dtype=np.uint8)


MARKER_PTS = [(100 + 45 * k, 360 - 25 * k) for k in range(10)]


def font(size: int = 22):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


# --- 1. unexplained ink ------------------------------------------------------------------


def test_missed_trace_fires_and_correct_case_quiet():
    img, d = canvas()
    u1, v1 = gauss_curve(220, 250, 30)
    u2, v2 = gauss_curve(420, 180, 40)
    draw_curve(d, u1, v1)
    draw_curve(d, u2, v2)
    both = audit_panel(rgb(img), make_panel([curve_series("s1", u1, v1), curve_series("s2", u2, v2)]))
    assert codes(both) == []
    assert both.metrics["ink"]["unexplained_frac"] < 0.05
    one = audit_panel(rgb(img), make_panel([curve_series("s1", u1, v1)]))
    assert "audit_trace_missed" in codes(one)
    assert any(r["kind"] == "missed_trace" for r in one.regions)


def test_missed_stretch_names_the_series():
    img, d = canvas()
    u, v = gauss_curve(300, 260, 45)
    draw_curve(d, u, v)
    half = u <= 300
    a = audit_panel(rgb(img), make_panel([curve_series("s1", u[half], v[half])]))
    assert "audit_trace_stretch_missed" in codes(a)
    assert "s1" in a.series_flags


def test_missed_markers_fire_and_correct_case_quiet():
    img, d = canvas()
    u, v = gauss_curve(300, 120, 60)
    draw_curve(d, u, v)
    draw_markers(d, MARKER_PTS, colour=BLUE, size=12)
    curve_only = audit_panel(rgb(img), make_panel([curve_series("s1", u, v)]))
    assert "audit_markers_missed" in codes(curve_only)
    full = audit_panel(rgb(img), make_panel([curve_series("s1", u, v), marker_series("s2", MARKER_PTS, BLUE, 12)]))
    assert codes(full) == []


def test_unexplained_ink_mass_fires_and_correct_case_quiet():
    # a main peak drawn by many overlapping thick traces is a dense mass of ink, not a thin curve
    img, d = canvas()
    tangle = [gauss_curve(300 + 3 * k, 240 - 6 * k, 22 + 2 * k, u0=200, u1=420) for k in range(8)]
    for u, v in tangle:
        draw_curve(d, u, v, width=5)
    side_u, side_v = gauss_curve(520, 90, 15, u0=460, u1=590)
    draw_curve(d, side_u, side_v, width=5)
    lost = audit_panel(rgb(img), make_panel([curve_series("s1", side_u, side_v, width=5.0)]))
    assert "audit_ink_mass_unexplained" in codes(lost)
    assert any(r["kind"] == "missed_mass" for r in lost.regions)
    found = [curve_series(f"t{k}", u, v, width=5.0) for k, (u, v) in enumerate(tangle)] + [curve_series("s1", side_u, side_v, width=5.0)]
    full = audit_panel(rgb(img), make_panel(found))
    assert "audit_ink_mass_unexplained" not in codes(full)


def test_unread_annotation_text_does_not_raise_lost_data():
    img, d = canvas()
    u, v = gauss_curve(300, 200, 40)
    draw_curve(d, u, v)
    d.text((420, 80), "PS 10 kg/mol", fill=BLACK, font=font(22))
    d.text((90, 120), "THF, 30 C", fill=BLACK, font=font(22))
    a = audit_panel(rgb(img), make_panel([curve_series("s1", u, v)]), tokens=[TextToken("10", (0, 410, 20, 432), 100, "pdf_text")])
    assert codes(a) == []
    assert a.metrics["ink"]["text_like_frac"] > 0


# --- 2. points off ink -----------------------------------------------------------------


def test_points_off_ink_fire_when_displaced():
    img, d = canvas()
    u, v = gauss_curve(300, 200, 40)
    draw_curve(d, u, v)
    a = audit_panel(rgb(img), make_panel([curve_series("s1", u, v - 25)]))
    assert "audit_points_off_ink" in codes(a)
    assert a.metrics["off_ink"]["s1"]["no_ink_frac"] > 0.5


def test_points_off_ink_quiet_on_hollow_markers_and_colour():
    img, d = canvas()
    draw_markers(d, MARKER_PTS, colour=RED, size=16, filled=False)
    a = audit_panel(rgb(img), make_panel([marker_series("s1", MARKER_PTS, RED, 16, filled=False)]))
    assert "audit_points_off_ink" not in codes(a)
    # the same points with a colour that is not drawn there are off ink
    b = audit_panel(rgb(img), make_panel([marker_series("s1", MARKER_PTS, BLUE, 16, filled=False)]))
    assert "audit_points_off_ink" in codes(b)


# --- 3. points on text or legend -------------------------------------------------------


def test_points_on_legend_key_fire():
    img, d = canvas()
    draw_markers(d, MARKER_PTS, colour=BLUE, size=12)
    key = (480.0, 50.0, 500.0, 70.0)
    draw_markers(d, [(490, 60)], colour=BLUE, size=12)
    d.text((510, 48), "PMMA", fill=BLACK, font=font(18))
    entries = [{"label": "PMMA", "text_bbox": [508, 46, 590, 72], "key_bbox": list(key), "color_rgb": list(BLUE)}]
    legend = (476.0, 44.0, 594.0, 74.0)
    bad = audit_panel(rgb(img), make_panel([marker_series("s1", MARKER_PTS + [(490, 60)], BLUE, 12)], legend_bbox=legend, legend_entries=entries))
    assert "audit_points_on_legend_key" in codes(bad)
    assert any(f.severity == "error" for f in bad.flags)
    good = audit_panel(rgb(img), make_panel([marker_series("s1", MARKER_PTS, BLUE, 12)], legend_bbox=legend, legend_entries=entries))
    assert codes(good) == []


def test_points_on_unread_text_fire_by_glyph_evidence():
    img, d = canvas()
    draw_markers(d, MARKER_PTS, colour=BLACK, size=12)
    d.text((380, 60), "abcde fg", fill=BLACK, font=font(26))
    # the first letter is a compact blob; a marker exported on it is text, not data
    arr = np.asarray(img.convert("L")) < 128
    sub = arr[55:100, 378:400]
    rows, cols = np.nonzero(sub)
    letter = (378 + float(cols.mean()), 55 + float(rows.mean()))
    bad = audit_panel(rgb(img), make_panel([marker_series("s1", MARKER_PTS + [letter], BLACK, 12)]))
    assert "audit_points_on_text" in codes(bad)
    good = audit_panel(rgb(img), make_panel([marker_series("s1", MARKER_PTS, BLACK, 12)]))
    assert "audit_points_on_text" not in codes(good)


def test_points_in_token_box_fire():
    img, d = canvas()
    u, v = gauss_curve(300, 200, 40)
    draw_curve(d, u, v)
    d.text((440, 60), "Polystyrene", fill=BLACK, font=font(22))
    tok = TextToken("Polystyrene", (440, 62, 560, 84), 100, "pdf_text")
    text_pts = np.arange(445, 555, 2.0)
    s_bad = curve_series("s2", text_pts, np.full(text_pts.size, 73.0))
    bad = audit_panel(rgb(img), make_panel([curve_series("s1", u, v), s_bad]), tokens=[tok])
    assert "audit_points_on_text" in [f.code for f in bad.series_flags.get("s2", [])]
    assert "s1" not in bad.series_flags
    good = audit_panel(rgb(img), make_panel([curve_series("s1", u, v)]), tokens=[tok])
    assert codes(good) == []


# --- 4. shapes that are not data -------------------------------------------------------


def test_series_on_frame_and_rule():
    img, d = canvas()
    u, v = gauss_curve(300, 200, 40)
    draw_curve(d, u, v)
    d.line([(PLOT[0], 215), (PLOT[2], 215)], fill=(120, 120, 120), width=1)  # a grid line
    frame_u = np.arange(PLOT[0] + 5, PLOT[2] - 5, 1.0)
    frame = curve_series("s2", frame_u, np.full(frame_u.size, PLOT[3]))
    rule = Series("s3", "continuous_curve", frame_u.copy(), np.full(frame_u.size, 215.0), color_rgb=(120, 120, 120), stroke_width_px=1.0)
    bad = audit_panel(rgb(img), make_panel([curve_series("s1", u, v), frame, rule]))
    assert [f.code for f in bad.series_flags["s2"]] == ["audit_series_on_frame"]
    assert "audit_series_rule_like" in [f.code for f in bad.series_flags["s3"]]
    assert "s1" not in bad.series_flags
    good = audit_panel(rgb(img), make_panel([curve_series("s1", u, v)]))
    assert codes(good) == []


def test_curve_round_outlines_and_duplicates():
    img, d = canvas()
    draw_markers(d, MARKER_PTS, colour=BLACK, size=16, filled=False)
    # a "curve" that runs round each hollow marker
    t = np.linspace(0, 2 * math.pi, 24, endpoint=False)
    uu = np.concatenate([pu + 8 * np.cos(t) for pu, _ in MARKER_PTS])
    vv = np.concatenate([pv + 8 * np.sin(t) for _, pv in MARKER_PTS])
    loop = Series("s1", "continuous_curve", uu, vv, color_rgb=BLACK, stroke_width_px=2.0, extraction="vector")
    a = audit_panel(rgb(img), make_panel([loop]))
    assert "audit_series_loops" in codes(a)
    img2, d2 = canvas()
    u, v = gauss_curve(300, 200, 40)
    draw_curve(d2, u, v)
    twins = audit_panel(rgb(img2), make_panel([curve_series("s1", u, v), curve_series("s2", u.copy(), v.copy())]))
    assert "audit_series_duplicate" in codes(twins)
    single = audit_panel(rgb(img2), make_panel([curve_series("s1", u, v)]))
    assert codes(single) == []


def test_crossing_curves_are_not_duplicates():
    img, d = canvas()
    u1, v1 = gauss_curve(260, 220, 40)
    u2, v2 = gauss_curve(330, 220, 40)
    draw_curve(d, u1, v1)
    draw_curve(d, u2, v2)
    a = audit_panel(rgb(img), make_panel([curve_series("s1", u1, v1), curve_series("s2", u2, v2)]))
    assert "audit_series_duplicate" not in codes(a)


# --- 5. counts -------------------------------------------------------------------------


def test_legend_count_and_marker_count():
    img, d = canvas()
    u, v = gauss_curve(300, 200, 40)
    draw_curve(d, u, v)
    entries = [{"label": f"L{k}", "text_bbox": None, "key_bbox": [500, 40 + 20 * k, 520, 50 + 20 * k]} for k in range(3)]
    a = audit_panel(rgb(img), make_panel([curve_series("s1", u, v)], legend_bbox=(495, 35, 595, 100), legend_entries=entries))
    assert "audit_legend_count_mismatch" in codes(a)
    ok = audit_panel(rgb(img), make_panel([curve_series("s1", u, v)], legend_bbox=(495, 35, 595, 100), legend_entries=entries[:1]))
    assert "audit_legend_count_mismatch" not in codes(ok)

    img2, d2 = canvas()
    draw_markers(d2, MARKER_PTS, colour=BLUE, size=12)
    few = audit_panel(rgb(img2), make_panel([marker_series("s1", MARKER_PTS[:3], BLUE, 12)]))
    assert "audit_marker_count_low" in codes(few)
    assert few.metrics["counts"]["markers"]["s1"]["like_symbols_unexplained"] >= 6
    allm = audit_panel(rgb(img2), make_panel([marker_series("s1", MARKER_PTS, BLUE, 12)]))
    assert codes(allm) == []


# --- 6. error bars ---------------------------------------------------------------------


def test_error_bars_without_stroke_fire_and_drawn_bars_quiet():
    pts = MARKER_PTS[:6]
    ext = np.full(len(pts), 20.0)
    img, d = canvas()
    draw_markers(d, pts, colour=BLACK, size=10)
    s_bad = marker_series("s1", pts, BLACK, 10, err_v_low=ext.copy(), err_v_high=ext.copy())
    bad = audit_panel(rgb(img), make_panel([s_bad]))
    assert "audit_error_bar_no_stroke" in codes(bad)
    img2, d2 = canvas()
    for (pu, pv) in pts:
        d2.line([(pu, pv - 20), (pu, pv + 20)], fill=BLACK, width=2)
        d2.line([(pu - 5, pv - 20), (pu + 5, pv - 20)], fill=BLACK, width=2)
        d2.line([(pu - 5, pv + 20), (pu + 5, pv + 20)], fill=BLACK, width=2)
    draw_markers(d2, pts, colour=BLACK, size=10)
    s_good = marker_series("s1", pts, BLACK, 10, err_v_low=ext.copy(), err_v_high=ext.copy())
    good = audit_panel(rgb(img2), make_panel([s_good]))
    assert codes(good) == []


# --- the audit never changes the series; output contract ------------------------------------


def test_audit_never_modifies_series_and_output_is_json():
    img, d = canvas()
    u, v = gauss_curve(300, 200, 40)
    draw_curve(d, u, v)
    draw_markers(d, MARKER_PTS, colour=BLUE, size=12)
    s1 = curve_series("s1", u, v - 25)  # off ink, so flags are produced
    s2 = marker_series("s2", MARKER_PTS[:3], BLUE, 12, err_v_low=np.full(3, 15.0), err_v_high=np.full(3, 15.0))
    s2.point_flags = ["", "", ""]
    panel = make_panel([s1, s2], legend_bbox=(495, 35, 595, 100), legend_entries=[{"label": "x", "key_bbox": [500, 40, 520, 50], "text_bbox": None}] * 3)
    before = copy.deepcopy(panel)
    a = audit_panel(rgb(img), panel)
    assert a.flags  # something was found
    for s_new, s_old in zip(panel.series, before.series):
        for name in ("u", "v", "x", "y", "err_v_low", "err_v_high", "err_u_low", "err_u_high"):
            a_new, a_old = getattr(s_new, name), getattr(s_old, name)
            assert (a_new is None and a_old is None) or np.array_equal(a_new, a_old, equal_nan=True)
        assert s_new.flags == s_old.flags and s_new.point_flags == s_old.point_flags and s_new.sampling == s_old.sampling
    assert panel.flags == before.flags and panel.legend_entries == before.legend_entries
    text = json.dumps(a.to_dict(), allow_nan=False)
    assert "metrics" in json.loads(text)
    for f in a.flags:
        assert f.code in FLAG_DEFINITIONS and f.message and f.severity in ("warning", "error", "info")
        assert f.severity == FLAG_DEFINITIONS[f.code][0]
    # attach_audit only appends flags; values stay the same
    attach_audit(panel, a)
    assert np.array_equal(panel.series[0].u, before.series[0].u) and np.array_equal(panel.series[0].v, before.series[0].v)
    assert len(panel.flags) + sum(len(s.flags) for s in panel.series) == len(a.flags)
    summary = summarise([a])
    assert summary["look_at_overlay_first"] and summary["n_panels_flagged"] == 1 and summary["reasons"]
    assert summarise([a.to_dict()])["flag_counts"] == summary["flag_counts"]


def test_audit_is_deterministic_and_handles_empty_panel():
    img, d = canvas()
    u, v = gauss_curve(300, 200, 40)
    draw_curve(d, u, v)
    p = make_panel([curve_series("s1", u, v - 25)])
    a1, a2 = audit_panel(rgb(img), p), audit_panel(rgb(img), p)
    assert a1.to_dict() == a2.to_dict()
    empty = audit_panel(rgb(img), make_panel([]))
    assert "audit_trace_missed" in codes(empty)
    tiny = Panel(panel_id="x", plot_rect=(0, 0, 2, 2))
    assert audit_panel(rgb(img), tiny).flags == []


def test_speed_on_a_large_figure():
    import time

    w, h = 1500, 1100
    img = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(img)
    plot = (150.0, 60.0, 1450.0, 950.0)
    series = []
    for k in range(6):
        u = np.arange(160, 1440, 1.0)
        v = 930 - (700 - 80 * k) * np.exp(-0.5 * ((u - 300 - 180 * k) / 50) ** 2)
        d.line(list(zip(u.tolist(), v.tolist())), fill=(40 * k, 0, 200 - 30 * k), width=3)
        series.append(Series(f"s{k}", "continuous_curve", u, v, color_rgb=(40 * k, 0, 200 - 30 * k), stroke_width_px=3.0))
    panel = Panel("main", bbox=(0, 0, w, h), plot_rect=plot, series=series,
                  axes=[Axis("x", "bottom", line_pos=950, line_start=150, line_end=1450, thickness=2), Axis("y", "left", line_pos=150, line_start=60, line_end=950, thickness=2)])
    arr = rgb(img)
    audit_panel(arr, panel)
    t = time.perf_counter()
    audit_panel(arr, panel)
    assert time.perf_counter() - t < 2.0


def test_column_trace_hugging_symbol_outlines_zigzags():
    img, d = canvas()
    pts = [(100 + 40 * k, 250.0) for k in range(12)]
    draw_markers(d, pts, colour=BLACK, size=16, filled=False, shape="square")
    d.line([(100, 250), (540, 250)], fill=BLACK, width=1)
    # one point per column; inside each square it alternates between the top and bottom edges
    u = np.arange(95, 546, 1.0)
    v = np.full(u.size, 250.0)
    for (pu, _) in pts:
        inside = np.abs(u - pu) <= 7
        v[inside] = np.where(np.arange(inside.sum()) % 2 == 0, 242.0, 258.0)
    bad = audit_panel(rgb(img), make_panel([Series("s1", "continuous_curve", u, v, color_rgb=BLACK, stroke_width_px=1.0)]))
    assert "audit_series_zigzag" in codes(bad)
    img2, d2 = canvas()
    uc, vc = gauss_curve(300, 200, 40)
    draw_curve(d2, uc, vc)
    rng = np.random.default_rng(0)
    noisy = vc + rng.normal(0, 0.7, vc.size)  # ordinary jitter of a column trace
    good = audit_panel(rgb(img2), make_panel([curve_series("s1", uc, noisy)]))
    assert "audit_series_zigzag" not in codes(good)


def test_missed_marker_series_of_another_colour_is_not_charged_to_an_exported_one():
    img, d = canvas()
    red_pts = [(100 + 45 * k, 120 + 10 * k) for k in range(10)]
    draw_markers(d, red_pts, colour=RED, size=12)
    draw_markers(d, MARKER_PTS, colour=BLUE, size=12)
    a = audit_panel(rgb(img), make_panel([marker_series("s1", red_pts, RED, 12)]))
    assert "audit_markers_missed" in codes(a)
    assert "audit_marker_count_low" not in codes(a)


def test_straight_arrow_traced_as_curve_fires_and_a_peak_stays_quiet():
    img, d = canvas()
    u, v = gauss_curve(250, 200, 35)
    draw_curve(d, u, v)
    d.line([(380, 80), (520, 300)], fill=RED, width=3)  # an arrow shaft
    au = np.arange(380, 521, 1.0)
    av = 80 + (au - 380) * (220 / 140)
    arrow = Series("s2", "continuous_curve", au, av, color_rgb=RED, stroke_width_px=3.0)
    bad = audit_panel(rgb(img), make_panel([curve_series("s1", u, v), arrow]))
    assert "audit_series_straight" in [f.code for f in bad.series_flags.get("s2", [])]
    assert "s1" not in bad.series_flags
    # review condition: the straight-line check is an informational note, not a reason to look first
    straight = [f for f in bad.series_flags["s2"] if f.code == "audit_series_straight"]
    assert all(f.severity == "info" for f in straight)
    if all(f.code == "audit_series_straight" for f in bad.flags):
        summary = summarise([bad])
        assert not summary["look_at_overlay_first"] and summary["n_notes"] >= 1 and not summary["reasons"]


def test_off_ink_message_names_the_contrast_threshold():
    img, d = canvas()
    u, v = gauss_curve(300, 200, 40)
    draw_curve(d, u, v)
    a = audit_panel(rgb(img), make_panel([curve_series("s1", u, v - 25)]))
    flags = [f for f in a.series_flags.get("s1", []) if f.code == "audit_points_off_ink"]
    assert flags and "contrast threshold" in flags[0].message and "no ink at all" not in flags[0].message
    assert "contrast threshold" in FLAG_DEFINITIONS["audit_points_off_ink"][1]

# --- round 6: legend keys that are not symbols; straight lines expected from the axis roles -------


def test_tall_key_box_over_a_marker_line_is_not_taken_for_a_legend_symbol():
    # an annotation ("t = 4.64 min") beside a dashed vertical line through a peak top: the legend reader
    # may pair the annotation with the peak top as its 'key'; a box taller than a text line is no symbol
    img, d = canvas()
    u, v = gauss_curve(300, 250, 40)
    draw_curve(d, u, v, colour=RED)
    for y in range(60, 390, 12):
        d.line([(300, y), (300, y + 6)], fill=BLACK, width=2)
    d.text((360, 120), "4.64 min", fill=BLACK, font=font(20))
    peak_v = float(v.min())
    tall = {"label": "4.64 min", "text_bbox": [360, 120, 450, 142], "key_bbox": [270, peak_v - 20, 340, peak_v + 60], "color_rgb": list(RED)}
    quiet = audit_panel(rgb(img), make_panel([curve_series("s1", u, v, RED)], legend_entries=[tall]))
    assert "audit_points_on_legend_key" not in codes(quiet)
    # a key box of symbol height on the same curve is still tested
    short = dict(tall, key_bbox=[270, peak_v - 8, 340, peak_v + 8])
    fired = audit_panel(rgb(img), make_panel([curve_series("s1", u, v, RED)], legend_entries=[short]))
    assert "audit_points_on_legend_key" in codes(fired)


def _straight_line_panel(x_title, y_title, label):
    from chromfig.models import Classification

    img, d = canvas()
    d.line([(100, 360), (560, 70)], fill=BLUE, width=2)
    lu = np.arange(100, 561, 2.0)
    lv = 360 + (lu - 100) * (70 - 360) / 460
    panel = make_panel([Series("s1", "continuous_curve", lu, lv, color_rgb=BLUE, stroke_width_px=2.0)])
    panel.axes[0].title_raw = x_title
    panel.axes[1].title_raw = y_title
    panel.classification = Classification(label=label)
    return img, panel


@pytest.mark.parametrize("x_title,y_title", [("Elution volume (mL)", "log M"), ("Time (min)", "Molar mass (g/mol)"), ("THF (vol%)", "log k")])
def test_straight_calibration_line_is_not_flagged_when_the_axis_roles_expect_it(x_title, y_title):
    # the first-look label of such panels is often 'uncertain': the axis titles decide
    img, panel = _straight_line_panel(x_title, y_title, "uncertain")
    a = audit_panel(rgb(img), panel)
    assert "audit_series_straight" not in [f.code for f in a.series_flags.get("s1", [])]


def test_straight_line_on_a_chromatogram_axis_pair_is_still_flagged():
    img, panel = _straight_line_panel("Elution volume (mL)", "RI response (mV)", "uncertain")
    a = audit_panel(rgb(img), panel)
    assert "audit_series_straight" in [f.code for f in a.series_flags.get("s1", [])]


@pytest.mark.parametrize("x_title,y_title", [("log M", "dw/dlogM"), ("Molar mass (g/mol)", "Normalized intensity")])
def test_straight_line_on_a_molar_mass_distribution_is_still_flagged(x_title, y_title):
    # a molar-mass axis alone does not make straight lines normal: against a response or a weight
    # fraction it is a distribution, whose curves are not straight by nature
    img, panel = _straight_line_panel(x_title, y_title, "uncertain")
    a = audit_panel(rgb(img), panel)
    assert "audit_series_straight" in [f.code for f in a.series_flags.get("s1", [])]


def test_every_audit_warning_reaches_the_review_reasons_and_notes_do_not():
    # the decision is made in pipeline._review_reasons (_counts_against): any warning or error not in
    # _CAVEAT_FLAGS counts; this pins that no audit warning was made a caveat by mistake
    from chromfig.flags import make_flag
    from chromfig.models import AxisCalibration
    from chromfig.pipeline import panel_outcome

    for code, (severity, _) in sorted(FLAG_DEFINITIONS.items()):
        if not code.startswith("audit_"):
            continue
        u = np.arange(100, 200, 5.0)
        s1 = curve_series("s1", u, 300 - 0 * u)
        s1.x, s1.y = u * 0.1, (300 - 0 * u) * 0.1
        panel = make_panel([s1])
        for ax in panel.axes:
            ax.calibration = AxisCalibration("linear", 0.1, 0.0, "tick_labels", n_ticks_used=6)
        audit = PanelAudit("main", series_flags={"s1": [make_flag(code, scope="series")]}, panel_flags=[make_flag(code, scope="panel")])
        attach_audit(panel, audit)
        reasons = panel_outcome(panel).review_reasons
        if severity in ("warning", "error"):
            assert f"series s1: {code}" in reasons and f"panel: {code}" in reasons, code
        else:
            assert not any(code in r for r in reasons), code
