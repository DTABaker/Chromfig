"""Tests for chromfig.axes on synthetic plots with exactly known tick positions and labels."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from chromfig.axes import AxisConfig, _estimate_skew, deskew, detect_panels
from chromfig.models import FigureRaster, TextToken


# --- Drawing helpers ------------------------------------------------------------------------


class Canvas:
    """A white image with helpers for axes, ticks and text tokens."""

    def __init__(self, height: int = 800, width: int = 1000) -> None:
        self.rgb = np.full((height, width, 3), 255, dtype=np.uint8)
        self.tokens: list[TextToken] = []

    def raster(self, dpi: float = 300.0) -> FigureRaster:
        return FigureRaster(rgb=self.rgb, dpi=dpi, origin_pt=(0.0, 0.0))

    def hline(self, row: int, u0: int, u1: int, thickness: int = 3, value: int = 0) -> None:
        self.rgb[row - thickness // 2 : row - thickness // 2 + thickness, u0:u1 + 1] = value

    def vline(self, col: int, v0: int, v1: int, thickness: int = 3, value: int = 0) -> None:
        self.rgb[v0 : v1 + 1, col - thickness // 2 : col - thickness // 2 + thickness] = value

    def tick_x(self, row: int, col: int, length: int = 14, thickness: int = 3, side: str = "down") -> None:
        v0, v1 = (row + 1, row + length) if side == "down" else (row - length, row - 1)
        self.rgb[v0:v1 + 1, col - thickness // 2 : col - thickness // 2 + thickness] = 0

    def tick_y(self, col: int, row: int, length: int = 14, thickness: int = 3, side: str = "left") -> None:
        u0, u1 = (col - length, col - 1) if side == "left" else (col + 1, col + length)
        self.rgb[row - thickness // 2 : row - thickness // 2 + thickness, u0:u1 + 1] = 0

    def text(self, text: str, cx: float, cy: float, w: float = 44.0, h: float = 24.0, conf: float = 95.0, rotation: int = 0) -> None:
        self.tokens.append(TextToken(text=text, bbox=(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), conf=conf, source="ocr", rotation=rotation))

    def ink_blob(self, cx: float, cy: float, w: float, h: float) -> None:
        """Draw a dark rectangle where a label sits, so that slot crops contain ink."""
        self.rgb[int(cy - h / 2) : int(cy + h / 2), int(cx - w / 2) : int(cx + w / 2)] = 0


X_ROW = 640
Y_COL = 150
X_TICKS = [150, 300, 450, 600, 750, 900]
X_VALUES = ["0", "5", "10", "15", "20", "25"]
Y_TICKS = [640, 490, 340, 190]
Y_VALUES = ["0.0", "0.5", "1.0", "1.5"]


def l_plot(tick_side_x: str = "down", tick_side_y: str = "left", y_labels: bool = True) -> Canvas:
    """L-shaped axes with six x ticks and four y ticks, with labels on the outer side."""
    c = Canvas()
    c.hline(X_ROW, Y_COL - 1, 930)
    c.vline(Y_COL, 100, X_ROW + 1)
    for col, label in zip(X_TICKS, X_VALUES):
        c.tick_x(X_ROW, col, side=tick_side_x)
        c.text(label, col, X_ROW + 45)
    for row, label in zip(Y_TICKS, Y_VALUES):
        c.tick_y(Y_COL, row, side=tick_side_y)
        if y_labels:
            c.text(label, Y_COL - 70, row)
    for word, cx in (("Elution", 450), ("volume", 560), ("(mL)", 650)):
        c.text(word, cx, X_ROW + 95, w=90)
    c.text("RI", 50, 500, w=26, h=40, rotation=90)
    c.text("signal", 50, 420, w=26, h=70, rotation=90)
    return c


def run(canvas: Canvas, ocr=None, cfg: AxisConfig | None = None):
    return detect_panels(canvas.raster(), canvas.tokens, cfg or AxisConfig(), ocr)


# --- deskew ------------------------------------------------------------------------------------


def _rotated(canvas: Canvas, angle_deg: float) -> np.ndarray:
    from scipy import ndimage

    rgb = canvas.rgb
    cos, sin = np.cos(np.deg2rad(angle_deg)), np.sin(np.deg2rad(angle_deg))
    matrix = np.array([[cos, sin], [-sin, cos]])
    centre = (np.array(rgb.shape[:2], dtype=float) - 1.0) / 2.0
    offset = centre - matrix @ centre
    return np.stack([ndimage.affine_transform(rgb[..., c], matrix, offset=offset, order=1, cval=255.0) for c in range(3)], axis=2)


def test_deskew_recovers_a_known_rotation() -> None:
    skewed = _rotated(l_plot(), 0.7)
    raster = FigureRaster(rgb=skewed, dpi=300.0, origin_pt=(12.0, 34.0))
    fixed = deskew(raster, AxisConfig())
    assert fixed.deskew_deg == pytest.approx(-0.7, abs=0.08)  # rotation applied is opposite the skew
    assert abs(_estimate_skew(fixed.rgb, AxisConfig())) < 0.1
    assert fixed.rgb.shape[0] > skewed.shape[0]  # the canvas is padded so that nothing is cut off
    assert fixed.origin_pt != raster.origin_pt


def test_deskew_leaves_a_straight_raster_unchanged() -> None:
    raster = l_plot().raster()
    fixed = deskew(raster, AxisConfig())
    assert fixed is raster
    assert fixed.deskew_deg == 0.0


# --- Axis lines, ticks, labels, calibration --------------------------------------------------


def test_l_axes_give_exact_ticks_values_and_calibration() -> None:
    panels = run(l_plot())
    assert len(panels) == 1
    panel = panels[0]
    assert panel.panel_id == "main"
    x_axis, y_axis = panel.axis("x"), panel.axis("y")
    assert x_axis is not None and y_axis is not None
    assert (x_axis.side, y_axis.side) == ("bottom", "left")
    assert x_axis.title_raw == "Elution volume (mL)"
    assert x_axis.quantity == "Elution volume"
    assert x_axis.unit == "mL"
    assert y_axis.title_raw == "RI signal"
    assert all(t.side == "out" for t in x_axis.ticks)
    # Every printed tick is found within one pixel, with its exact value.
    for col, label in zip(X_TICKS, X_VALUES):
        tick = min(x_axis.ticks, key=lambda t: abs(t.pos - col))
        assert abs(tick.pos - col) <= 1.0
        assert tick.value == pytest.approx(float(label))
    for row, label in zip(Y_TICKS, Y_VALUES):
        tick = min(y_axis.ticks, key=lambda t: abs(t.pos - row))
        assert abs(tick.pos - row) <= 1.0
        assert tick.value == pytest.approx(float(label))
    cal = x_axis.calibration
    assert cal is not None and cal.scale == "linear"
    assert float(cal.px_to_value(900.0)) == pytest.approx(25.0, abs=0.05)
    assert float(cal.px_to_value(150.0)) == pytest.approx(0.0, abs=0.05)
    assert y_axis.calibration is not None
    assert float(y_axis.calibration.px_to_value(340.0)) == pytest.approx(1.0, abs=0.01)
    assert panel.plot_rect[0] == pytest.approx(Y_COL, abs=2.0)
    assert panel.plot_rect[3] == pytest.approx(X_ROW, abs=2.0)


def test_inward_and_mirrored_ticks_in_a_frame() -> None:
    c = Canvas()
    top, right = 100, 900
    c.hline(X_ROW, Y_COL - 1, right)
    c.hline(top, Y_COL - 1, right)
    c.vline(Y_COL, top, X_ROW + 1)
    c.vline(right, top, X_ROW + 1)
    for col, label in zip(X_TICKS[:-1], X_VALUES):
        c.tick_x(X_ROW, col, side="up")
        c.tick_x(top, col, side="down")  # mirrored ticks on the top line
        c.text(label, col, X_ROW + 40)
    for row, label in zip(Y_TICKS, Y_VALUES):
        c.tick_y(Y_COL, row, side="right")
        c.text(label, Y_COL - 60, row)
    panels = run(c)
    assert len(panels) == 1
    x_axis = panels[0].axis("x")
    assert x_axis is not None and x_axis.calibration is not None
    assert {t.side for t in x_axis.ticks if t.value is not None} == {"in"}
    assert float(x_axis.calibration.px_to_value(450.0)) == pytest.approx(10.0, abs=0.05)
    assert panels[0].plot_rect == pytest.approx((Y_COL, top, right, X_ROW), abs=2.5)


def test_labels_at_a_frame_corner_get_ticks_from_the_corner() -> None:
    """Ticks that coincide with the frame corners cannot be drawn apart from the frame lines."""
    c = Canvas()
    c.hline(X_ROW, Y_COL - 1, 901)
    c.hline(100, Y_COL - 1, 901)
    c.vline(Y_COL, 100, X_ROW + 1)
    c.vline(900, 100, X_ROW + 1)
    columns = [150, 300, 450, 600, 750, 900]
    for col, label in zip(columns, X_VALUES):
        if col not in (150, 900):
            c.tick_x(X_ROW, col, side="up")
        c.text(label, col, X_ROW + 45)
    for row, label in zip(Y_TICKS, Y_VALUES):
        c.tick_y(Y_COL, row, side="right")
        c.text(label, Y_COL - 60, row)
    panels = run(c)
    x_axis = panels[0].axis("x")
    values = {round(t.value, 3) for t in x_axis.ticks if t.value is not None}
    assert values == {0.0, 5.0, 10.0, 15.0, 20.0, 25.0}  # both corner labels are used
    assert float(x_axis.calibration.px_to_value(900.0)) == pytest.approx(25.0, abs=0.1)


def test_secondary_right_axis_and_title_keep_left_as_primary() -> None:
    c = l_plot()
    right = 900
    c.vline(right, 100, X_ROW + 1)
    c.hline(100, Y_COL - 1, right)
    for row, label in zip([640, 465, 290, 115], ["0", "10", "20", "30"]):
        c.tick_y(right, row, side="right")
        c.text(label, right + 45, row)
    c.text("MTBE", right + 100, 340, w=26, h=70, rotation=270)
    c.text("(wt%)", right + 100, 430, w=26, h=70, rotation=270)
    panels = run(c)
    assert len(panels) == 1
    panel = panels[0]
    primary, secondary = panel.axis("y", "primary"), panel.axis("y", "secondary")
    assert primary is not None and secondary is not None
    assert (primary.side, secondary.side) == ("left", "right")
    assert secondary.title_raw == "MTBE (wt%)"
    assert float(secondary.calibration.px_to_value(465.0)) == pytest.approx(10.0, abs=0.1)
    assert any(f.code == "secondary_y_present" for f in panel.flags)


def test_right_only_y_axis_is_primary() -> None:
    c = Canvas()
    left, right = 150, 900
    c.hline(X_ROW, left, right + 1)
    c.hline(100, left, right + 1)
    c.vline(left, 100, X_ROW + 1)  # a bare frame line: no ticks, no labels, no title
    c.vline(right, 100, X_ROW + 1)
    for col, label in zip(X_TICKS[1:5], X_VALUES[1:5]):
        c.tick_x(X_ROW, col)
        c.text(label, col, X_ROW + 45)
    for row, label in zip([640, 465, 290, 115], ["0", "10", "20", "30"]):
        c.tick_y(right, row, side="right")
        c.text(label, right + 45, row)
    panels = run(c)
    assert len(panels) == 1
    y_axis = panels[0].axis("y")
    assert y_axis is not None and y_axis.side == "right"
    assert y_axis.calibration is not None
    assert panels[0].plot_rect[2] == pytest.approx(900, abs=2.5)


def test_log_axis_from_power_labels() -> None:
    c = Canvas()
    c.hline(X_ROW, Y_COL - 1, 900)
    c.vline(Y_COL, 100, X_ROW + 1)
    decades = [640, 460, 280, 100]
    labels = ["10^3", "10^4", "10^5", "10^6"]
    for row, label in zip(decades, labels):
        c.tick_y(Y_COL, row, length=16)
        if row != 100:
            c.text(label, Y_COL - 70, row, w=70)
    c.text(labels[-1], Y_COL - 70, 100, w=70)
    # Minor ticks at 2..9 of each decade make the log lattice visible.
    for start, stop in zip(decades[:-1], decades[1:]):
        span = start - stop
        for m in range(2, 10):
            c.tick_y(Y_COL, int(round(start - span * np.log10(m))), length=8)
    for col, label in zip(X_TICKS[:-1], X_VALUES):
        c.tick_x(X_ROW, col)
        c.text(label, col, X_ROW + 45)
    panels = run(c)
    assert len(panels) == 1
    y_axis = panels[0].axis("y")
    assert y_axis.calibration is not None
    assert y_axis.calibration.scale == "log10"
    assert float(y_axis.calibration.px_to_value(460.0)) == pytest.approx(1e4, rel=0.02)
    assert float(y_axis.calibration.px_to_value(280.0)) == pytest.approx(1e5, rel=0.02)


def test_multiplier_is_recorded_and_flagged_not_applied() -> None:
    c = l_plot()
    c.tokens = [t for t in c.tokens if t.text not in ("Elution", "volume", "(mL)")]
    c.text("M", 300, X_ROW + 95, w=30)
    c.text("x", 345, X_ROW + 95, w=20)
    c.text("10^3", 410, X_ROW + 95, w=70)
    c.text("(g/mol)", 520, X_ROW + 95, w=110)
    panels = run(c)
    x_axis = panels[0].axis("x")
    assert x_axis.multiplier is not None
    assert any(f.code == "axis_multiplier_not_applied" for f in x_axis.flags)
    # Values remain as printed on the ticks.
    assert float(x_axis.calibration.px_to_value(900.0)) == pytest.approx(25.0, abs=0.05)


def test_axis_without_numeric_labels_stays_uncalibrated() -> None:
    panels = run(l_plot(y_labels=False))
    assert len(panels) == 1
    y_axis = panels[0].axis("y")
    assert y_axis is not None
    assert y_axis.calibration is None
    assert any(f.code == "y_axis_uncalibrated" for f in y_axis.flags)
    assert panels[0].axis("x").calibration is not None


def test_stacked_traces_in_one_frame_are_one_panel() -> None:
    c = l_plot()
    c.vline(Y_COL + 1, 100, X_ROW + 1)  # thicker spine portion
    for row in (200, 320, 440):
        c.hline(row, Y_COL + 40, 780, thickness=2)  # long flat baselines without ticks or labels
    panels = run(c)
    assert len(panels) == 1
    assert panels[0].plot_rect[3] == pytest.approx(X_ROW, abs=2.0)


def test_two_panels_side_by_side_are_ordered_left_to_right() -> None:
    c = Canvas(height=700, width=1800)
    for origin, letter in ((150, "a"), (1000, "b")):
        c.hline(600, origin - 1, origin + 700)
        c.vline(origin, 100, 601)
        for k, col in enumerate(range(origin, origin + 701, 175)):
            c.tick_x(600, col)
            c.text(str(10 * k), col, 645)
        for k, row in enumerate(range(600, 99, -125)):
            c.tick_y(origin, row)
            c.text(str(k), origin - 60, row, w=24)
        c.text(letter, origin - 20, 70, w=24)
    panels = run(c)
    assert [p.panel_id for p in panels] == ["a", "b"]
    assert panels[0].plot_rect[0] < panels[1].plot_rect[0]
    for panel, expected in zip(panels, (40.0, 40.0)):
        cal = panel.axis("x").calibration
        assert float(cal.px_to_value(panel.axis("x").line_end)) == pytest.approx(expected, abs=0.2)


def test_panel_with_only_an_x_axis() -> None:
    c = Canvas()
    c.hline(X_ROW, 150, 930)
    for col, label in zip(X_TICKS, X_VALUES):
        c.tick_x(X_ROW, col)
        c.text(label, col, X_ROW + 45)
    c.rgb[300:600, 400:404] = 0  # some data above the axis, not a y axis
    panels = run(c)
    assert len(panels) == 1
    panel = panels[0]
    assert panel.axis("y") is None
    assert any(f.code == "axis_y_missing" for f in panel.flags)
    assert panel.axis("x").calibration is not None


def test_figure_without_a_plot_returns_no_panels() -> None:
    c = Canvas()
    # A box with text and a table-like grid: no ticks, and no scale printed along any line.
    c.hline(100, 100, 900)
    c.hline(600, 100, 900)
    c.vline(100, 100, 600)
    c.vline(900, 100, 600)
    c.hline(200, 100, 900, thickness=2)
    c.text("Scheme", 500, 150, w=120)
    c.text("polymer", 300, 300, w=120)
    c.text("12.5", 300, 240, w=70)
    c.text("7", 700, 240, w=24)
    assert run(c) == []


def test_repeated_axis_is_split_into_panels() -> None:
    c = Canvas(width=1400)
    c.hline(X_ROW, 149, 1290)
    c.vline(150, 100, X_ROW + 1)
    segments = [(150, 480), (540, 870), (930, 1260)]
    values = ["200", "400", "600"]
    for start, stop in segments:
        for col, label in zip(np.linspace(start + 30, stop - 30, 3).astype(int), values):
            c.tick_x(X_ROW, int(col))
            c.text(label, int(col), X_ROW + 45, w=60)
    panels = run(c)
    assert len(panels) == 3
    assert all(any(f.code == "broken_axis" for f in p.axis("x").flags) for p in panels)
    for panel in panels:
        cal = panel.axis("x").calibration
        assert cal is not None and cal.scale == "linear"
        ticks = sorted((t for t in panel.axis("x").ticks if t.value is not None), key=lambda t: t.pos)
        assert [round(t.value) for t in ticks] == [200, 400, 600]
        step = (ticks[1].value - ticks[0].value) / (ticks[1].pos - ticks[0].pos)
        assert float(cal.slope) == pytest.approx(step, rel=0.02)
    # Pieces after the first borrow the y axis of the first piece.
    assert panels[1].axis("y") is not None
    assert any(f.code == "shared_axis_calibration" for f in panels[1].axis("y").flags)


def test_aligned_stacked_panels_share_the_x_calibration() -> None:
    c = Canvas(height=1100, width=1000)
    for bottom, top in ((500, 120), (1000, 620)):
        c.hline(bottom, Y_COL - 1, 900)
        c.vline(Y_COL, top, bottom + 1)
        for k, row in enumerate(range(bottom, top - 1, -100)):
            c.tick_y(Y_COL, row)
            c.text(str(k), Y_COL - 60, row, w=24)
        for col in range(150, 901, 150):
            c.tick_x(bottom, col)
    for col, label in zip(range(150, 901, 150), X_VALUES):
        c.text(label, col, 1000 + 45)
    panels = run(c)
    assert len(panels) == 2
    upper, lower = sorted(panels, key=lambda p: p.plot_rect[1])
    assert lower.axis("x").calibration is not None
    assert upper.axis("x").calibration is not None
    assert upper.axis("x").calibration.method.startswith("shared:")
    assert any(f.code == "shared_axis_calibration" for f in upper.axis("x").flags)
    assert float(upper.axis("x").calibration.px_to_value(900.0)) == pytest.approx(25.0, abs=0.1)


def test_inset_is_reported_with_its_parent() -> None:
    c = l_plot()
    c.hline(X_ROW, Y_COL - 1, 930)
    # A small framed inset with its own ticks and labels, inside the main plot.
    left, right, top, bottom = 560, 880, 170, 430
    c.hline(bottom, left - 1, right + 1)
    c.hline(top, left - 1, right + 1)
    c.vline(left, top, bottom + 1)
    c.vline(right, top, bottom + 1)
    for k, col in enumerate(range(left, right + 1, 80)):
        c.tick_x(bottom, col, length=8)
        c.text(str(2 * k), col, bottom + 30, w=24)
    for k, row in enumerate(range(bottom, top - 1, -65)):
        c.tick_y(left, row, length=8)
        c.text(str(k), left - 30, row, w=20)
    panels = run(c)
    assert len(panels) == 2
    main = next(p for p in panels if p.inset_of is None)
    inset = next(p for p in panels if p.inset_of is not None)
    assert inset.inset_of == main.panel_id
    assert inset.axis("x").calibration is not None
    assert any(f.code == "inset_present" for f in main.flags)


# --- Difficult labels --------------------------------------------------------------------------


def test_rounded_repeating_labels_keep_only_the_regular_ticks() -> None:
    c = Canvas()
    c.hline(X_ROW, Y_COL - 1, 930)
    c.vline(Y_COL, 100, X_ROW + 1)
    columns = [160, 280, 400, 520, 640, 760, 880]
    for col, label in zip(columns, ["0", "1", "1", "2", "2", "3", "3"]):
        c.tick_x(X_ROW, col)
        c.text(label, col, X_ROW + 45, w=24)
    panels = run(c)
    x_axis = panels[0].axis("x")
    assert x_axis.calibration is not None
    assert any(f.code == "tick_labels_rounded" for f in x_axis.flags)
    # True scale: 3 units over 720 px; the kept ticks are 0, 2, 4, 6.
    assert float(x_axis.calibration.px_to_value(880.0)) == pytest.approx(3.0, abs=0.05)
    assert float(x_axis.calibration.px_to_value(520.0)) == pytest.approx(1.5, abs=0.05)
    used = [t for t in x_axis.ticks if t.used_in_fit]
    assert sorted(round(t.value) for t in used) == [0, 1, 2, 3]


def test_lost_decimal_points_are_recovered_from_mixed_labels() -> None:
    c = Canvas()
    c.hline(X_ROW, Y_COL - 1, 930)
    c.vline(Y_COL, 100, X_ROW + 1)
    columns = [200, 300, 400, 500, 600, 700, 800]
    texts = ["2.5", "30", "3.5", "40", "45", "50", "5.5"]  # OCR dropped most decimal points
    for col, label in zip(columns, texts):
        c.tick_x(X_ROW, col)
        c.text(label, col, X_ROW + 45, w=60)
    panels = run(c)
    x_axis = panels[0].axis("x")
    assert x_axis.calibration is not None
    assert float(x_axis.calibration.px_to_value(800.0)) == pytest.approx(5.5, abs=0.05)
    assert any(f.code == "tick_label_decimal_inferred" for f in x_axis.flags)
    # The printed reading of a label stays as read; the value is the consensus reading.
    tick = min(x_axis.ticks, key=lambda t: abs(t.pos - 300))
    assert tick.label == "30"
    assert tick.value == pytest.approx(3.0)


def test_labels_without_ticks_use_label_centres_and_are_flagged() -> None:
    c = Canvas()
    c.hline(X_ROW, Y_COL - 1, 930)
    c.vline(Y_COL, 100, X_ROW + 1)
    for col, label in zip([300, 450, 600, 750], ["2", "4", "6", "8"]):
        c.text(label, col, X_ROW + 45, w=24)
    panels = run(c)
    x_axis = panels[0].axis("x")
    assert x_axis.calibration is not None
    assert all(t.position_source == "label_center" for t in x_axis.ticks)
    assert any(f.code == "label_center_calibration" for f in x_axis.flags)
    assert float(x_axis.calibration.px_to_value(750.0)) == pytest.approx(8.0, abs=0.15)


def test_tilted_axis_keeps_tick_positions_accurate() -> None:
    c = Canvas()
    tilt = np.tan(np.deg2rad(0.6))
    columns = np.arange(150, 931)
    rows = np.rint(X_ROW + (columns - 150) * tilt).astype(int)
    for col, row in zip(columns, rows):
        c.rgb[row - 1 : row + 2, col] = 0
    c.vline(Y_COL, 100, X_ROW + 1)
    for col, label in zip(X_TICKS, X_VALUES):
        row = X_ROW + (col - 150) * tilt
        c.tick_x(int(round(row)), col)
        c.text(label, col, row + 45)
    panels = run(c)
    x_axis = panels[0].axis("x")
    for col, label in zip(X_TICKS, X_VALUES):
        tick = min(x_axis.ticks, key=lambda t: abs(t.pos - col))
        assert abs(tick.pos - col) <= 1.0
        assert tick.value == pytest.approx(float(label))
    assert any(f.code == "axis_out_of_true" for f in x_axis.flags)


# --- Targeted OCR ------------------------------------------------------------------------------


class FakeOcr:
    """Stands in for OcrEngine; returns a fixed reading for each number crop read."""

    available = True

    def __init__(self, readings: dict[int, str]) -> None:
        self.readings = readings  # keyed by the column of the crop centre, rounded to tens
        self.calls = 0

    def _text_for(self, image: np.ndarray) -> str:
        self.calls += 1
        return self.current

    def read_line(self, image, whitelist=None, psm=7, scale=None, rotate=0):
        return "", 0.0

    def targeted_number(self, image, rotate=0):
        self.calls += 1
        return self.readings.get(self.calls, ""), 90.0


def test_missing_labels_are_read_by_targeted_ocr() -> None:
    c = l_plot()
    # Remove the word-OCR tokens of two x labels; draw ink where they sit so slots hold text.
    c.tokens = [t for t in c.tokens if t.text not in ("10", "15")]
    c.ink_blob(450, X_ROW + 45, 30, 22)
    c.ink_blob(600, X_ROW + 45, 30, 22)
    ocr = FakeOcr({1: "10", 2: "15"})
    panels = run(c, ocr=ocr)
    x_axis = panels[0].axis("x")
    values = sorted(round(t.value) for t in x_axis.ticks if t.value is not None)
    assert values == [0, 5, 10, 15, 20, 25]
    rescued = min(x_axis.ticks, key=lambda t: abs(t.pos - 450))
    assert rescued.label_source == "ocr_targeted"
    assert float(x_axis.calibration.px_to_value(900.0)) == pytest.approx(25.0, abs=0.05)
    assert ocr.calls >= 2


# --- General properties ------------------------------------------------------------------------


def test_detection_is_deterministic() -> None:
    c = l_plot()
    first, second = run(c), run(c)
    assert len(first) == len(second)
    for a, b in zip(first, second):
        assert a.plot_rect == b.plot_rect
        for axis_a, axis_b in zip(a.axes, b.axes):
            assert [t.pos for t in axis_a.ticks] == [t.pos for t in axis_b.ticks]
            assert [t.value for t in axis_a.ticks] == [t.value for t in axis_b.ticks]


def test_coloured_and_light_axes_are_found() -> None:
    c = l_plot()
    # Recolour the axes to a blue spine and a light grey line; darkness stays well below black.
    mask_v = (c.rgb.min(axis=2) == 0)
    rgb = c.rgb.copy()
    rgb[..., 0][mask_v] = 40
    rgb[..., 1][mask_v] = 70
    rgb[..., 2][mask_v] = 255
    c.rgb = rgb
    panels = run(c)
    assert len(panels) == 1
    assert panels[0].axis("x").calibration is not None
    assert panels[0].axis("y").calibration is not None


def test_config_thresholds_control_acceptance_of_an_x_only_panel() -> None:
    c = Canvas()
    c.hline(X_ROW, 150, 930)
    for col, label in zip(X_TICKS, X_VALUES):
        c.tick_x(X_ROW, col)
        c.text(label, col, X_ROW + 45)
    assert len(run(c)) == 1
    strict = replace(AxisConfig(), x_only_min_labels=7, x_only_label_center_min_labels=7, supported_min_regular_labels=7)
    assert run(c, cfg=strict) == []


def test_non_numeric_text_in_the_label_strip_is_flagged_unreadable() -> None:
    c = l_plot(y_labels=False)
    c.text("1x5a", Y_COL - 70, 340, w=70)  # digits present but not a number
    panels = run(c)
    y_axis = panels[0].axis("y")
    assert y_axis is not None and y_axis.calibration is None
    assert any(f.code == "tick_labels_unreadable" for f in y_axis.flags)


# --- Lost decimal separators ---------------------------------------------------------------------


def _draw_number(canvas: "Canvas", text: str, cx: float, cy: float, size: int = 34) -> None:
    """Print a real number at a known position and add a whole-figure OCR token for it."""
    from matplotlib import font_manager
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size)
    box = font.getbbox(text)
    width, height = box[2] - box[0], box[3] - box[1]
    x0, y0 = int(cx - width / 2), int(cy - height / 2)
    image = Image.fromarray(canvas.rgb)
    ImageDraw.Draw(image).text((x0 - box[0], y0 - box[1]), text, font=font, fill=(0, 0, 0))
    canvas.rgb = np.asarray(image).copy()


def _ink_x_labels(texts, read_as, columns=(200, 300, 400, 500, 600, 700)) -> Canvas:
    """An x axis whose labels are printed as ``texts`` but read by OCR as ``read_as``."""
    c = Canvas()
    c.hline(X_ROW, Y_COL - 1, 930)
    c.vline(Y_COL, 100, X_ROW + 1)
    for col, text, read in zip(columns, texts, read_as):
        c.tick_x(X_ROW, col)
        _draw_number(c, text, col, X_ROW + 45)
        c.text(read, col, X_ROW + 45, w=70, h=38)
    return c


def test_lost_decimal_points_are_recovered_from_the_ink() -> None:
    printed = ["2,6", "2,8", "3,0", "3,2", "3,4", "3,6"]
    read = ["26", "28", "30", "32", "34", "36"]
    panels = run(_ink_x_labels(printed, read))
    x_axis = panels[0].axis("x")
    assert x_axis.calibration is not None
    assert sorted(t.value for t in x_axis.ticks if t.value is not None) == pytest.approx([2.6, 2.8, 3.0, 3.2, 3.4, 3.6])
    assert float(x_axis.calibration.px_to_value(700.0)) == pytest.approx(3.6, abs=0.01)
    assert any(f.code == "tick_label_decimal_inferred" for f in x_axis.flags)
    assert min(x_axis.ticks, key=lambda t: abs(t.pos - 400)).label == "30"  # the label stays as read


def test_integer_labels_stay_integers_when_the_ink_shows_no_separator() -> None:
    labels = ["20", "22", "24", "26", "28", "30"]
    panels = run(_ink_x_labels(labels, labels))
    x_axis = panels[0].axis("x")
    assert [t.value for t in x_axis.ticks if t.value is not None] == [20.0, 22.0, 24.0, 26.0, 28.0, 30.0]
    assert not any(f.code in ("tick_label_decimal_inferred", "tick_label_power_of_ten_suspected") for f in x_axis.flags)


def _stacked_pair(lower_labels, upper_labels) -> Canvas:
    """Two panels with one title, top row read with decimals, bottom row bare integers, no label ink."""
    c = Canvas(height=1100, width=1000)
    for bottom, top, labels in ((500, 120, upper_labels), (1000, 620, lower_labels)):
        c.hline(bottom, Y_COL - 1, 900)
        c.vline(Y_COL, top, bottom + 1)
        for k, row in enumerate(range(bottom, top - 1, -100)):
            c.tick_y(Y_COL, row)
            c.text(str(k), Y_COL - 60, row, w=24)
        for col, label in zip(range(200, 900, 100), labels):
            c.tick_x(bottom, col)
            c.text(label, col, bottom + 45, w=60)
        for word, cx in (("Elution", 480), ("volume", 590), ("(mL)", 680)):
            c.text(word, cx, bottom + 95, w=100)
    return c


def test_sibling_axis_with_decimals_shows_lost_points_when_the_ink_is_unreadable() -> None:
    lower = ["26", "28", "30", "32", "34", "36"]
    upper = ["2.6", "2.8", "3.0", "3.2", "3.4", "3.6"]
    panels = run(_stacked_pair(lower, upper))
    bottom = max(panels, key=lambda p: p.plot_rect[1])
    x_axis = bottom.axis("x")
    assert [t.value for t in x_axis.ticks if t.value is not None] == pytest.approx([2.6, 2.8, 3.0, 3.2, 3.4, 3.6])
    assert x_axis.calibration.px_to_value(700.0) == pytest.approx(3.6, abs=0.02)
    assert any(f.code == "tick_label_decimal_inferred" for f in x_axis.flags)


def test_sibling_axis_only_flags_when_the_ink_shows_no_separator() -> None:
    lower = ["26", "28", "30", "32", "34", "36"]
    upper = ["2.6", "2.8", "3.0", "3.2", "3.4", "3.6"]
    c = _stacked_pair(lower, upper)
    for col, text in zip(range(200, 900, 100), lower):  # the lower labels really are printed as integers
        _draw_number(c, text, col, 1000 + 45)
    panels = run(c)
    x_axis = max(panels, key=lambda p: p.plot_rect[1]).axis("x")
    assert [t.value for t in x_axis.ticks if t.value is not None] == [26.0, 28.0, 30.0, 32.0, 34.0, 36.0]
    assert any(f.code == "tick_label_power_of_ten_suspected" for f in x_axis.flags)


# --- Text-layer defects, borrowed calibrations and shared titles -------------------------------------


def test_doubled_text_layer_yields_to_ocr_of_the_same_ink() -> None:
    from chromfig.axes import _dedupe_tokens
    from chromfig.models import TextToken

    tokens = [
        TextToken("880000", (0.0, 0.0, 60.0, 30.0), 100.0, "pdf_text"),
        TextToken("800", (2.0, 2.0, 58.0, 28.0), 96.0, "ocr"),
        TextToken("1100", (100.0, 0.0, 160.0, 30.0), 100.0, "pdf_text"),  # no OCR reading of this box says otherwise
    ]
    kept = {t.text: t.source for t in _dedupe_tokens(tokens)}
    assert kept == {"800": "ocr", "1100": "pdf_text"}


def test_insets_do_not_borrow_a_calibration() -> None:
    from chromfig.axes import _Context, _share_calibrations
    from chromfig.models import AxisCalibration, Axis, Panel

    donor = Axis(orientation="x", side="bottom", line_start=100.0, line_end=500.0, calibration=AxisCalibration("linear", 2.0, 0.0, "tick_labels"))
    label_free = Axis(orientation="x", side="bottom", line_start=100.0, line_end=500.0)
    parent, other_inset, inset = Panel("p", plot_rect=(0.0, 0.0, 900.0, 900.0)), Panel("a", axes=[donor], inset_of="p"), Panel("b", axes=[label_free], inset_of="p")
    ctx = _Context(raster=None, dark=None, mask=None, soft_mask=None, text_h=20.0, tokens=[], ocr=None, cfg=AxisConfig(), ocr_budget=0)
    _share_calibrations([parent, other_inset, inset], ctx)
    assert label_free.calibration is None


def test_shared_axis_flag_reports_the_evidence() -> None:
    panels = run(_shared_x_figure())
    upper = min(panels, key=lambda p: p.plot_rect[1])
    flag = next(f for f in upper.axis("x").flags if f.code == "shared_axis_calibration")
    assert flag.details["source_panel"] == max(panels, key=lambda p: p.plot_rect[1]).panel_id
    assert flag.details["tick_support"] is not None


def _shared_x_figure() -> Canvas:
    c = Canvas(height=1100, width=1000)
    for bottom, top in ((500, 120), (1000, 620)):
        c.hline(bottom, Y_COL - 1, 900)
        c.vline(Y_COL, top, bottom + 1)
        for k, row in enumerate(range(bottom, top - 1, -100)):
            c.tick_y(Y_COL, row)
            c.text(str(k), Y_COL - 60, row, w=24)
        for col in range(150, 901, 150):
            c.tick_x(bottom, col)
    for col, label in zip(range(150, 901, 150), X_VALUES):
        c.text(label, col, 1000 + 45)
    return c


def _share_between_two_panels(donor_flags, method="tick_labels", scale="linear", n_ticks=6, receiver_flags=()):
    """A calibrated x axis in panel 'b' and an aligned label-free x axis in panel 'a'; returns (receiver, donor)."""
    from chromfig.axes import _Context, _share_calibrations
    from chromfig.models import AxisCalibration, Axis, Panel

    cal = AxisCalibration(scale, 0.004 if scale == "log10" else 0.05, 2.0 if scale == "log10" else -7.5, method, n_ticks_used=n_ticks)
    donor = Axis(orientation="x", side="bottom", line_pos=1000.0, line_start=150.0, line_end=900.0, calibration=cal, flags=list(donor_flags))
    receiver = Axis(orientation="x", side="bottom", line_pos=500.0, line_start=150.0, line_end=900.0, flags=list(receiver_flags))
    panels = [Panel("a", plot_rect=(150.0, 120.0, 900.0, 500.0), axes=[receiver]), Panel("b", plot_rect=(150.0, 620.0, 900.0, 1000.0), axes=[donor])]
    ctx = _Context(raster=None, dark=None, mask=None, soft_mask=None, text_h=20.0, tokens=[], ocr=None, cfg=AxisConfig(), ocr_budget=0)
    _share_calibrations(panels, ctx)
    assert receiver.calibration is not None and receiver.calibration.method == "shared:b"
    return receiver, donor


def _x_review(axis):
    from chromfig.figures import StageConfig
    from chromfig.models import Panel
    from chromfig.pipeline import _review_reasons

    return _review_reasons(Panel("p", axes=[axis]), StageConfig())


def test_copied_calibration_carries_the_single_label_lattice_doubt() -> None:
    from chromfig.flags import make_flag

    receiver, donor = _share_between_two_panels(
        [make_flag("log_calibration_single_label", scope="axis")], method="log_lattice_single_label", scale="log10", n_ticks=1
    )
    carried = [f for f in receiver.flags if f.code == "log_calibration_single_label"]
    assert len(carried) == 1
    assert carried[0].severity == "warning"
    assert carried[0].details["source_panel"] == "b" and carried[0].details["carried_from_source"] is True
    assert "panel b" in carried[0].message
    # The copy is sent to review for the same reason as its source.
    assert "x axis: log_calibration_single_label" in _x_review(receiver)
    assert "x axis: log_calibration_single_label" in _x_review(donor)


def test_copied_calibration_carries_label_doubts_with_their_details() -> None:
    from chromfig.flags import make_flag

    donor_flags = [
        make_flag("tick_label_power_of_ten_suspected", "Labels may be ten times too large.", scope="axis", factor=10.0),
        make_flag("calibration_few_ticks", scope="axis"),
        make_flag("tick_label_low_confidence", scope="axis"),
    ]
    receiver, donor = _share_between_two_panels(donor_flags, n_ticks=2)
    by_code = {f.code: f for f in receiver.flags}
    assert by_code["tick_label_power_of_ten_suspected"].details["factor"] == 10.0
    assert by_code["tick_label_power_of_ten_suspected"].details["source_panel"] == "b"
    assert "ten times too large" in by_code["tick_label_power_of_ten_suspected"].message
    assert "calibration_few_ticks" in by_code
    # The receiving axis is judged as its source: same codes count against both.
    donor_codes = {r for r in _x_review(donor)}
    assert donor_codes <= set(_x_review(receiver))


def test_tick_label_note_counts_on_the_copy_only_when_it_counts_on_the_source() -> None:
    from chromfig.figures import StageConfig
    from chromfig.flags import make_flag

    receiver, donor = _share_between_two_panels([make_flag("tick_label_low_confidence", scope="axis")], n_ticks=StageConfig().trusted_fit_min_ticks)
    assert any(f.code == "tick_label_low_confidence" for f in receiver.flags)  # recorded on the copy
    assert "x axis: tick_label_low_confidence" not in _x_review(donor)  # a well corroborated fit hides it
    assert "x axis: tick_label_low_confidence" not in _x_review(receiver)  # and so on the copy


def test_source_title_and_line_flags_are_not_carried() -> None:
    from chromfig.flags import make_flag

    donor_flags = [
        make_flag("axis_title_unreadable", scope="axis"),
        make_flag("axis_unit_missing", scope="axis"),
        make_flag("axis_out_of_true", scope="axis"),
        make_flag("broken_axis", scope="axis"),
    ]
    receiver, _ = _share_between_two_panels(donor_flags)
    codes = {f.code for f in receiver.flags}
    assert codes.isdisjoint({"axis_title_unreadable", "axis_unit_missing", "axis_out_of_true", "broken_axis"})
    assert "shared_axis_calibration" in codes
    assert not any(r.endswith(("axis_title_unreadable", "broken_axis")) for r in _x_review(receiver))


def test_inherited_title_multiplier_is_not_said_twice() -> None:
    from chromfig.flags import make_flag

    donor_flags = [make_flag("axis_multiplier_not_applied", scope="axis", multiplier="x10^3")]
    already = [make_flag("axis_multiplier_not_applied", "The inherited title of panel b has a scale multiplier.", scope="axis", inherited_from="b")]
    receiver, _ = _share_between_two_panels(donor_flags, receiver_flags=already)
    assert sum(f.code == "axis_multiplier_not_applied" for f in receiver.flags) == 1
    # Without the inherited title the factor printed for the source's labels still reaches the copy.
    receiver2, _ = _share_between_two_panels(donor_flags)
    carried = [f for f in receiver2.flags if f.code == "axis_multiplier_not_applied"]
    assert len(carried) == 1 and carried[0].details["multiplier"] == "x10^3" and carried[0].details["source_panel"] == "b"


def test_drawn_shared_axis_carries_the_few_ticks_doubt_of_its_source() -> None:
    c = Canvas(height=1100, width=1000)
    for bottom, top in ((500, 120), (1000, 620)):
        c.hline(bottom, Y_COL - 1, 900)
        c.vline(Y_COL, top, bottom + 1)
        for k, row in enumerate(range(bottom, top - 1, -100)):
            c.tick_y(Y_COL, row)
            c.text(str(k), Y_COL - 60, row, w=24)
        for col in range(150, 901, 150):
            c.tick_x(bottom, col)
    for col, label in ((300, "5"), (750, "20")):  # only two labelled ticks under the lower panel
        c.text(label, col, 1000 + 45)
    panels = run(c)
    upper, lower = sorted(panels, key=lambda p: p.plot_rect[1])
    assert any(f.code == "calibration_few_ticks" for f in lower.axis("x").flags)
    assert upper.axis("x").calibration.method == f"shared:{lower.panel_id}"
    carried = [f for f in upper.axis("x").flags if f.code == "calibration_few_ticks"]
    assert len(carried) == 1 and carried[0].details["source_panel"] == lower.panel_id
    assert float(upper.axis("x").calibration.px_to_value(900.0)) == pytest.approx(25.0, abs=0.2)


# --- Titles --------------------------------------------------------------------------------------


def _two_stacked_frames(with_title_line: bool, annotation: str = "Unfractionated") -> Canvas:
    """Two framed panels; an annotation sits inside the lower frame; only the upper x axis has labels."""
    c = Canvas(height=1100, width=1000)
    for bottom, top in ((480, 120), (1040, 640)):
        c.hline(bottom, Y_COL - 1, 900)
        c.vline(Y_COL, top, bottom + 1)
        c.vline(900, top, bottom + 1)
        c.hline(top, Y_COL - 1, 900)
        for k, row in enumerate(range(bottom, top, -100)):
            c.tick_y(Y_COL, row)
            c.text(str(k), Y_COL - 60, row, w=24)
    for col, label in zip(range(200, 900, 100), ("2", "4", "6", "8", "10", "12", "14")):
        c.tick_x(480, col)
        c.text(label, col, 525, w=40)
    if with_title_line:
        for word, cx in (("t", 500), ("/", 530), ("min", 580)):
            c.text(word, cx, 565, w=30)
    c.text(annotation, 520, 660, w=180)  # just inside the lower panel's frame
    return c


def test_title_is_never_read_from_inside_another_panels_frame() -> None:
    panels = run(_two_stacked_frames(with_title_line=False))
    upper = min(panels, key=lambda p: p.plot_rect[1])
    assert upper.axis("x").title_raw is None
    assert any(f.code == "axis_title_unreadable" for f in upper.axis("x").flags)


def test_first_text_line_beyond_the_labels_is_the_title() -> None:
    panels = run(_two_stacked_frames(with_title_line=True))
    upper = min(panels, key=lambda p: p.plot_rect[1])
    assert upper.axis("x").title_raw == "t / min"


def test_text_just_above_the_next_panel_belongs_to_that_panel() -> None:
    c = Canvas(height=1100, width=1000)
    for bottom, top, labels in ((430, 120, True), (1040, 700, False)):
        c.hline(bottom, Y_COL - 1, 900)
        c.vline(Y_COL, top, bottom + 1)
        c.vline(900, top, bottom + 1)
        c.hline(top, Y_COL - 1, 900)
        for k, row in enumerate(range(bottom, top, -100)):
            c.tick_y(Y_COL, row)
            c.text(str(k), Y_COL - 60, row, w=24)
        if labels:
            for col, label in zip(range(200, 900, 100), ("2", "4", "6", "8", "10", "12", "14")):
                c.tick_x(bottom, col)
                c.text(label, col, bottom + 45, w=40)
    # A panel caption printed right above the lower frame, far from the upper labels.
    c.text("MALDI-TOF", 430, 672, w=160)
    c.text("spectrum", 580, 672, w=130)
    upper = min(run(c), key=lambda p: p.plot_rect[1])
    assert upper.axis("x").title_raw is None


def test_stacked_panels_inherit_the_common_x_title_and_say_so() -> None:
    c = _shared_x_figure()
    for word, cx in (("Retention", 430), ("time", 560), ("(min)", 650)):
        c.text(word, cx, 1000 + 95, w=120)
    panels = run(c)
    upper, lower = sorted(panels, key=lambda p: p.plot_rect[1])
    assert lower.axis("x").title_raw == "Retention time (min)"
    assert upper.axis("x").title_raw == "Retention time (min)"
    assert upper.axis("x").title_source == "inherited"
    assert any(f.code == "axis_title_inherited" for f in upper.axis("x").flags)
    assert not any(f.code == "axis_title_unreadable" for f in upper.axis("x").flags)


def test_lone_centred_axis_symbol_is_a_title_but_a_panel_letter_is_not() -> None:
    c = l_plot(y_labels=True)
    c.tokens = [t for t in c.tokens if t.text not in ("Elution", "volume", "(mL)")]
    c.text("M", 540, X_ROW + 95, w=30)
    assert run(c)[0].axis("x").title_raw == "M"
    c = l_plot(y_labels=True)
    c.tokens = [t for t in c.tokens if t.text not in ("Elution", "volume", "(mL)")]
    c.text("(b)", 540, X_ROW + 95, w=40)
    assert run(c)[0].axis("x").title_raw is None


class StripOcr(FakeOcr):
    """OCR stand-in that answers the title strip with words, by page mode and rotation."""

    def __init__(self, words_by_call: dict[tuple[int, int], list]) -> None:
        super().__init__({})
        self.words_by_call = words_by_call
        self.word_calls: list[tuple[int, int]] = []

    def words(self, image, psm=11, scale=None, whitelist=None, rotate=0, min_conf=0):
        self.word_calls.append((psm, rotate))
        return [TextToken(t, b, conf, "ocr", rotate) for t, b, conf in self.words_by_call.get((psm, rotate), [])]

    def title_words(self, image, psm=7, scale=None, rotate=0, min_conf=0):  # the TextReader role used for title strips
        return self.words(image, psm=psm, scale=scale, rotate=rotate, min_conf=min_conf)


def test_missing_y_title_is_read_from_the_rotated_strip() -> None:
    c = l_plot()
    c.tokens = [t for t in c.tokens if t.text not in ("RI", "signal")]
    c.ink_blob(50, 450, 30, 200)  # the rotated title is there, but word OCR did not read it
    ocr = StripOcr({(7, 90): [("Molar", (4.0, 40.0, 30.0, 90.0), 88.0), ("mass", (4.0, 100.0, 30.0, 150.0), 90.0)]})
    y_axis = run(c, ocr=ocr)[0].axis("y")
    assert y_axis.title_raw == "mass Molar"[::1] or y_axis.title_raw == "Molar mass"
    assert ocr.word_calls  # the strip was read


def test_strip_reading_chooses_axis_words_over_annotation_noise() -> None:
    c = l_plot()
    c.tokens = [t for t in c.tokens if t.text not in ("RI", "signal")]
    c.ink_blob(50, 450, 30, 200)
    ocr = StripOcr({
        (7, 90): [("LCCC-I", (4.0, 40.0, 30.0, 90.0), 80.0)],
        (6, 90): [("Detector", (4.0, 60.0, 30.0, 130.0), 86.0), ("response", (4.0, 140.0, 30.0, 220.0), 88.0)],
    })
    y_axis = run(c, ocr=ocr)[0].axis("y")
    assert "Detector" in (y_axis.title_raw or "") and "response" in (y_axis.title_raw or "")


def test_strip_reading_never_replaces_a_title_with_fewer_words() -> None:
    from chromfig.axes import AxisConfig as Config, _better_title

    current = ("t / min", 71.0, "ocr")
    assert _better_title(current, ("min", 96.0, "ocr_targeted"), Config()) == current
    assert _better_title(("Signal", 90.0, "ocr"), ("Signal Intensity", 80.0, "ocr_targeted"), Config())[0] == "Signal Intensity"


# --- Robust measures of the figure --------------------------------------------------------------------


def test_text_height_ignores_low_confidence_clutter_tokens() -> None:
    from chromfig.axes import _estimate_text_height

    raster = FigureRaster(rgb=np.full((400, 400, 3), 255, dtype=np.uint8), dpi=300.0, origin_pt=(0.0, 0.0))
    tokens = [TextToken("Retention", (0, 0, 100, 44), 96.0, "ocr"), TextToken("volume", (0, 50, 80, 94), 95.0, "ocr"), TextToken("(mL)", (0, 100, 60, 144), 94.0, "ocr")]
    clutter = [TextToken(s, (0, 200 + 20 * i, 20, 218 + 20 * i), 40.0, "ocr") for i, s in enumerate(("mn", "7]", "AY", "LL", "wi", "ii", "Oi", "il"))]
    assert _estimate_text_height(tokens + clutter, raster, AxisConfig()) == pytest.approx(44.0)


def test_wide_major_ticks_survive_beside_thin_minor_ticks() -> None:
    from chromfig.axes import _Stroke, _Context, _filter_regular_strokes

    ctx = _Context(raster=None, dark=None, mask=None, soft_mask=None, text_h=27.0, tokens=[], ocr=None, cfg=AxisConfig(), ocr_budget=0)
    minor = [_Stroke(138.0 + 141.0 * i, 5.0, 2.0, -1) for i in range(6)]
    major = [_Stroke(206.0 + 144.0 * i, 11.0, 6.0, -1) for i in range(5)]
    kept = _filter_regular_strokes(sorted(minor + major, key=lambda s: s.pos), ctx)
    assert len(kept) == 11


def test_label_on_the_tick_lattice_gets_a_tick_when_the_baseline_hides_its_stroke() -> None:
    c = Canvas()
    c.hline(X_ROW, Y_COL - 1, 930)
    c.vline(Y_COL, 100, X_ROW + 1)
    rows = [620, 500, 380, 260, 140]  # the tick stroke of one label is drawn over by the data baseline
    for k, (row, label) in enumerate(zip(rows, ("0", "50", "100", "150", "200"))):
        if k != 1:
            c.tick_y(Y_COL, row, side="right")
        c.text(label, Y_COL - 70, row)
    for col, label in zip(X_TICKS, X_VALUES):
        c.tick_x(X_ROW, col)
        c.text(label, col, X_ROW + 45)
    y_axis = run(c)[0].axis("y")
    tick = min(y_axis.ticks, key=lambda t: abs(t.pos - 500))
    assert tick.value == 50.0 and tick.position_source == "lattice" and tick.used_in_fit
    assert float(y_axis.calibration.px_to_value(500.0)) == pytest.approx(50.0, abs=0.5)


def test_label_slot_ignores_ink_of_a_neighbouring_label() -> None:
    from chromfig.axes import _AxisDraft, _Context, _darkness, _ink_mask, _Segment, _slot_crop
    from chromfig.models import Axis, Tick

    c = Canvas()
    c.hline(X_ROW, 150, 930)
    c.ink_blob(400, X_ROW + 45, 40, 24)  # the printed label of the tick at column 400
    c.ink_blob(355, X_ROW + 45, 30, 24)  # a neighbour reaching into the slot of the tick at column 300 from one side
    ticks = [Tick(pos=float(col), length_px=14.0, side="out") for col in (200, 300, 400, 500)]
    axis = Axis(orientation="x", side="bottom", ticks=ticks)
    seg = _Segment("h", 0.0, float(X_ROW), 150.0, 930.0, 3.0, 1.0)
    dark = _darkness(c.rgb)
    cfg = AxisConfig()
    ctx = _Context(raster=c.raster(), dark=dark, mask=_ink_mask(dark, cfg), soft_mask=_ink_mask(dark, cfg), text_h=24.0, tokens=[], ocr=None, cfg=cfg, ocr_budget=10)
    draft = _AxisDraft(axis=axis, seg=seg, outer=1)
    assert _slot_crop(draft, ticks[2], 20.0, 70.0, ctx) is not None
    assert _slot_crop(draft, ticks[1], 20.0, 70.0, ctx) is None


# --- Axis evidence: tick labels versus annotation numbers (axes repair, round 2) ----------------


def _percent_plot(height_top: int = 100) -> Canvas:
    """A spectrum-like plot: x axis with labels, y axis 0-100 with ticks and end labels only."""
    c = Canvas()
    c.hline(X_ROW, Y_COL - 1, 930)
    c.vline(Y_COL, height_top, X_ROW + 1)
    for col, label in zip(X_TICKS[1:], ["1000", "1500", "2000", "2500", "3000"]):
        c.tick_x(X_ROW, col)
        c.text(label, col, X_ROW + 45, w=60)
    for k, row in enumerate(range(X_ROW, height_top - 1, -54)):
        c.tick_y(Y_COL, row, length=8)
    c.tick_y(Y_COL, height_top, length=8)
    c.text("100", Y_COL - 50, height_top, w=50)
    c.text("0", Y_COL - 40, X_ROW, w=20)
    return c


def test_peak_stick_with_annotation_numbers_does_not_split_the_x_axis() -> None:
    """Numbers printed beside a tall peak stick (not at tick marks) do not make the stick a y axis."""
    c = _percent_plot()
    stick = 380
    c.vline(stick, 130, X_ROW, thickness=3)
    # Peak annotations: one beside the stick near its top, one lower down, with leader strokes.
    c.text("748", stick - 40, 260, w=50)
    c.text("9", stick - 25, 430, w=16)
    for row in (250, 262, 420):
        c.tick_y(stick, row, length=7)
    panels = run(c)
    main = [p for p in panels if p.inset_of is None]
    assert len(main) == 1
    y_axis = main[0].axis("y")
    assert y_axis.line_pos == pytest.approx(Y_COL, abs=2.0)
    assert main[0].plot_rect[2] > 900


def test_two_labels_off_the_ticks_are_not_reported_as_a_calibration() -> None:
    """Two numbers between the tick marks of a y line cannot calibrate it: no calibration, flagged."""
    c = Canvas()
    c.hline(X_ROW, Y_COL - 1, 930)
    c.vline(Y_COL, 100, X_ROW + 1)
    for col, label in zip(X_TICKS, X_VALUES):
        c.tick_x(X_ROW, col)
        c.text(label, col, X_ROW + 45)
    for row in (640, 520, 400, 280, 160):
        c.tick_y(Y_COL, row)
    c.text("9", Y_COL - 40, 460, w=20)
    c.text("748", Y_COL - 50, 220, w=50)
    panels = run(c)
    y_axis = panels[0].axis("y")
    assert y_axis.calibration is None
    codes = {f.code for f in y_axis.flags}
    assert "calibration_labels_off_ticks" in codes
    assert "printed_scale_unrecovered" in codes


def test_axis_beside_parallel_sticks_bridged_by_a_noisy_baseline_is_found() -> None:
    """An axis line whose ink touches nearby peak sticks through a thick noisy baseline is still a line."""
    rng = np.random.default_rng(3)
    c = _percent_plot(height_top=60)
    for k, offset in enumerate((6, 18, 32, 45, 58, 72)):
        c.vline(Y_COL + offset, 520 - 70 * k, X_ROW, thickness=3)  # sticks growing taller away from the axis
    noise = rng.random((40, 780)) < 0.9
    band = c.rgb[X_ROW - 40 : X_ROW, Y_COL : Y_COL + 780]
    band[noise] = 0
    panels = run(c)
    y_axis = panels[0].axis("y")
    assert y_axis.line_pos == pytest.approx(Y_COL, abs=2.0)
    assert y_axis.calibration is not None
    assert float(y_axis.calibration.px_to_value(60.0)) == pytest.approx(100.0, abs=1.0)


def test_parallel_fits_of_one_thick_line_become_one_axis() -> None:
    """Two fitted lines whose ink bands overlap are one line: the one carrying the labels is kept."""
    from chromfig.axes import _Context, _drop_overlapping_twins, _Label, _Segment

    cfg = AxisConfig()
    ctx = _Context(raster=None, dark=None, mask=None, soft_mask=None, text_h=20.0, tokens=[], ocr=None, cfg=cfg, ocr_budget=0)
    upper = _Segment("h", 0.0, 898.0, 60.0, 1130.0, 9.0, 1.0)
    lower = _Segment("h", 0.0, 902.6, 55.0, 1134.0, 9.0, 1.0)
    apart = _Segment("h", 0.0, 940.0, 60.0, 1130.0, 3.0, 1.0)
    lower.labels[1] = [_Label(100.0 * k, 13.0, None) for k in range(1, 5)]
    kept = _drop_overlapping_twins([upper, lower, apart], ctx)
    assert lower in kept and apart in kept and upper not in kept


def test_bare_short_line_at_a_corner_is_not_the_frame() -> None:
    """A short unlabelled vertical line standing on the x axis is data; the plot keeps the full height."""
    c = Canvas()
    c.hline(X_ROW, 100, 800)
    right = 800
    c.vline(right, 100, X_ROW + 1)
    for k, row in enumerate(range(X_ROW, 99, -108)):
        c.tick_y(right, row, side="right")
        c.text(str(20 * k), right + 50, row, w=30)
    for col, label in zip((100, 275, 450, 625, 800), ("0", "10", "20", "30", "40")):
        c.tick_x(X_ROW, col)
        c.text(label, col, X_ROW + 45, w=30)
    c.vline(101, X_ROW - 110, X_ROW + 1)  # a fraction marker exactly at the left end
    panels = run(c)
    assert len(panels) == 1
    panel = panels[0]
    assert panel.plot_rect[1] < 120  # the plot reaches the top of the right axis
    # The right axis is the panel's only y scale, so it serves as the y axis of every series
    # (calibration-9: as a secondary axis with no primary, its calibration was thrown away).
    y_axis = panel.axis("y")
    assert y_axis is not None and y_axis.side == "right" and y_axis.calibration is not None
    assert float(y_axis.calibration.px_to_value(X_ROW)) == pytest.approx(0.0, abs=0.5)
    assert not [a for a in panel.axes if a.orientation == "y" and a.role == "secondary"]
    codes = {f.code for f in panel.flags}
    assert "secondary_y_promoted" in codes and "axis_y_missing" not in codes


def test_closed_frame_with_two_numbers_below_is_an_inset() -> None:
    """A framed box inside a plot with increasing numbers under its bottom line is an inset panel."""
    c = l_plot()
    left, right, top, bottom = 560, 880, 170, 430
    c.hline(bottom, left - 1, right + 1)
    c.hline(top, left - 1, right + 1)
    c.vline(left, top, bottom + 1)
    c.vline(right, top, bottom + 1)
    c.text("18", 720, bottom + 30, w=30)
    c.text("20", 870, bottom + 30, w=30)
    panels = run(c)
    insets = [p for p in panels if p.inset_of is not None]
    assert len(insets) == 1
    assert insets[0].plot_rect[0] == pytest.approx(left, abs=3.0)


def test_long_label_over_dense_minor_ticks_is_one_label() -> None:
    """A wide label such as 100000 over several minor ticks of a log axis is not two labels read together."""
    c = Canvas()
    c.hline(X_ROW, Y_COL - 1, 930)
    c.vline(Y_COL, 100, X_ROW + 1)
    decade = 360.0
    for d in range(2):
        for m in range(1, 10):
            col = 160 + decade * d + decade * np.log10(m)
            c.tick_x(X_ROW, int(round(col)), length=14 if m == 1 else 12)  # too alike to split major from minor
    c.tick_x(X_ROW, int(160 + 2 * decade), length=14)
    for d, text in enumerate(("1000", "10000", "100000")):
        c.text(text, 160 + decade * d, X_ROW + 45, w=24 * len(text))
    for row, label in zip(Y_TICKS, Y_VALUES):
        c.tick_y(Y_COL, row)
        c.text(label, Y_COL - 70, row)
    panels = run(c)
    x_axis = panels[0].axis("x")
    assert sorted(t.value for t in x_axis.ticks if t.value is not None) == [1000.0, 10000.0, 100000.0]
    assert x_axis.calibration is not None and x_axis.calibration.scale == "log10"
    assert float(x_axis.calibration.px_to_value(160 + 2 * decade)) == pytest.approx(100000.0, rel=0.02)


def test_sibling_digits_without_a_shared_title_only_warn() -> None:
    """Bare integers whose digits a decimal sibling prints with points are flagged, not changed, when titles differ or are missing."""
    lower = ["26", "28", "30", "32", "34", "36"]
    upper = ["2.6", "2.8", "3.0", "3.2", "3.4", "3.6"]
    c = _stacked_pair(lower, upper)
    c.tokens = [t for t in c.tokens if not (t.text in ("Elution", "volume", "(mL)") and t.bbox[1] > 1000)]
    panels = run(c)
    x_axis = max(panels, key=lambda p: p.plot_rect[1]).axis("x")
    values = [t.value for t in x_axis.ticks if t.value is not None]
    assert values == [26.0, 28.0, 30.0, 32.0, 34.0, 36.0]
    assert any(f.code == "tick_label_power_of_ten_suspected" for f in x_axis.flags)


def test_misreads_rejected_by_the_fit_do_not_hide_a_decimal_sibling() -> None:
    """Garbage reads the fit rejected are no evidence of the axis's number format; the sibling check still warns."""
    # The sibling covers another range, so only some digits are shared (as on stacked panels).
    lower = ["26", "28", "30", "32", "413", "158"]
    upper = ["2.0", "2.2", "2.4", "2.6", "2.8", "3.0"]
    c = _stacked_pair(lower, upper)
    c.tokens = [t for t in c.tokens if not (t.text in ("Elution", "volume", "(mL)") and t.bbox[1] > 1000)]
    panels = run(c)
    x_axis = max(panels, key=lambda p: p.plot_rect[1]).axis("x")
    used = [t.value for t in x_axis.ticks if t.used_in_fit]
    assert used == [26.0, 28.0, 30.0, 32.0]
    assert any(f.code == "tick_label_power_of_ten_suspected" for f in x_axis.flags)


def test_labels_of_the_next_panel_do_not_make_a_secondary_axis() -> None:
    """The y labels of a panel on the right sit beyond the right frame line of the left panel; they are not its axis."""
    c = Canvas(height=700, width=1800)
    for origin in (150, 960):
        c.hline(600, origin - 1, origin + 700)
        c.hline(100, origin - 1, origin + 700)
        c.vline(origin, 100, 601)
        c.vline(origin + 700, 100, 601)
        for k, col in enumerate(range(origin, origin + 701, 175)):
            c.tick_x(600, col)
            c.text(str(10 * k), col, 645)
        for k, row in enumerate(range(600, 99, -125)):
            c.tick_y(origin, row)
            c.text(str(k), origin - 40, row, w=24)  # right-aligned next to its own axis
    panels = run(c)
    assert len(panels) == 2
    left = min(panels, key=lambda p: p.plot_rect[0])
    assert not [a for a in left.axes if a.role == "secondary"]


def test_upright_words_past_the_end_of_a_y_line_are_not_its_title() -> None:
    """An x title printed beside the foot of a y line belongs to the x axis."""
    c = Canvas()
    c.hline(X_ROW, Y_COL - 1, 930)
    c.vline(Y_COL, 100, X_ROW + 1)
    for col, label in zip(X_TICKS, X_VALUES):
        c.tick_x(X_ROW, col)
        c.text(label, col, X_ROW + 45)
    for row, label in zip(Y_TICKS, Y_VALUES):
        c.tick_y(Y_COL, row)
        c.text(label, Y_COL - 70, row)
    c.text("ppm", Y_COL - 60, X_ROW + 50, w=60)
    panels = run(c)
    assert panels[0].axis("y").title_raw is None



# --- Repair round 5: multipliers, readings, provenance ----------------------------------------


def _overlay_with_right_log_axis(right_labels=("10^3", "10^4", "10^5", "10^6")) -> Canvas:
    """An SEC overlay: elution volume below, a log molar-mass axis on the right whose lowest label sits at the x-axis end."""
    c = l_plot()
    right = 930
    c.vline(right, 100, X_ROW + 1)
    for row, label in zip(Y_TICKS, right_labels):
        c.tick_y(right, row, side="right")
        c.text(label, right + 50, row, w=60)
    return c


def test_secondary_axis_label_at_the_x_axis_end_is_not_a_multiplier() -> None:
    """calibration-2 / values-9: the lowest label of the right-hand axis is that axis's label, not an x multiplier."""
    panels = run(_overlay_with_right_log_axis())
    panel = panels[0]
    x_axis = panel.axis("x")
    assert x_axis.multiplier is None and x_axis.multiplier_source is None
    assert not any(f.code == "axis_multiplier_not_applied" for f in x_axis.flags)
    secondary = panel.axis("y", "secondary")
    assert secondary is not None and secondary.calibration is not None
    assert secondary.calibration.scale == "log10"
    bottom = min(secondary.ticks, key=lambda t: abs(t.pos - X_ROW))
    assert bottom.value == pytest.approx(1e3) and bottom.used_in_fit  # the label stays with its axis


def test_bare_number_near_an_axis_end_is_not_a_multiplier() -> None:
    """An in-plot number or a top label near an axis end is no multiplier; only explicit forms count."""
    c = l_plot()
    c.text("105", 880, X_ROW - 60, w=50)  # an annotation inside the plot near the x end
    c.text("1000", Y_COL, 70, w=60)  # a number above the top of the y axis
    panel = run(c)[0]
    assert panel.axis("x").multiplier is None
    assert panel.axis("y").multiplier is None


@pytest.mark.parametrize(
    "printed, factor",
    [("×10^3", 1e3), ("×10³", 1e3), ("(×10⁴)", 1e4), ("x10⁻³", 1e-3), ("x1000", 1e3), ("×10^{-2}", 1e-2)],
)
def test_axis_end_multiplier_is_recorded_with_source_and_meaning(printed, factor) -> None:
    """calibration-7 and -4: superscript forms are read, and the axis says where the factor came from and what it means."""
    c = l_plot()
    c.text(printed, Y_COL + 10, 70, w=70)  # just above the top of the y axis
    y_axis = run(c)[0].axis("y")
    assert y_axis.multiplier == printed
    assert y_axis.multiplier_source == "axis_end"
    assert y_axis.multiplier_factor == pytest.approx(factor)
    assert y_axis.multiplier_value_factor == pytest.approx(factor)  # value = printed x factor
    assert "end of the axis" in y_axis.multiplier_meaning
    flag = next(f for f in y_axis.flags if f.code == "axis_multiplier_not_applied")
    assert flag.details["source"] == "axis_end"
    # Never applied: the calibration still gives the printed tick values.
    assert float(y_axis.calibration.px_to_value(190.0)) == pytest.approx(1.5, abs=0.01)


def _x_title(c: Canvas, words) -> None:
    c.tokens = [t for t in c.tokens if t.text not in ("Elution", "volume", "(mL)")]
    cx = 300
    for word in words:
        width = 18 * len(word) + 10
        c.text(word, cx + width / 2, X_ROW + 95, w=width)
        cx += width + 14


def test_title_multiplier_after_the_quantity_without_times_sign() -> None:
    """calibration-3: "Mw 10^-3 (g/mol)" is read as a product; repair round 6 (lead's decision): its direction is not decided."""
    c = l_plot()
    _x_title(c, ["Mw", "10^-3", "(g/mol)"])
    x_axis = run(c)[0].axis("x")
    assert (x_axis.quantity, x_axis.unit, x_axis.multiplier) == ("Mw", "g/mol", "10^-3")
    assert x_axis.multiplier_source == "title"
    assert x_axis.multiplier_factor == pytest.approx(1e-3)
    assert x_axis.multiplier_value_factor is None  # Mw = printed x 10^3 or printed x 10^-3: the reader decides
    assert "printed value x 1000" in x_axis.multiplier_meaning and "printed value x 0.001" in x_axis.multiplier_meaning
    assert any(f.code == "axis_multiplier_not_applied" for f in x_axis.flags)
    assert float(x_axis.calibration.px_to_value(900.0)) == pytest.approx(25.0, abs=0.05)


def test_power_of_ten_left_in_a_title_is_flagged_as_a_suspected_multiplier() -> None:
    c = l_plot()
    _x_title(c, ["Mw10^-3", "(g/mol)"])
    x_axis = run(c)[0].axis("x")
    assert x_axis.multiplier is None
    assert any(f.code == "axis_multiplier_suspected" for f in x_axis.flags)


def _comma_x_axis(y_values) -> Canvas:
    """x labels such as 2,500 that read as 2.5 or 2500; the y labels carry the figure's other numbers."""
    c = Canvas()
    c.hline(X_ROW, Y_COL - 1, 930)
    c.vline(Y_COL, 100, X_ROW + 1)
    for col, label in zip(X_TICKS, ["0", "2,500", "5,000", "7,500", "10,000", "12,500"]):
        c.tick_x(X_ROW, col)
        c.text(label, col, X_ROW + 45, w=80)
    for row, label in zip(Y_TICKS, y_values):
        c.tick_y(Y_COL, row)
        c.text(label, Y_COL - 70, row)
    return c


@pytest.mark.parametrize(
    "y_values, expected_end, mark",
    [(["0,0", "0,5", "1,0", "1,5"], 12.5, ","), (["0.0", "0.5", "1.0", "1.5"], 12500.0, ".")],
)
def test_decimal_mark_of_the_figure_settles_three_digit_groups(y_values, expected_end, mark) -> None:
    """calibration-1: "2,500" is 2.5 in a figure that prints 0,5 and 2500 in one that prints 0.5."""
    x_axis = run(_comma_x_axis(y_values))[0].axis("x")
    assert float(x_axis.calibration.px_to_value(900.0)) == pytest.approx(expected_end, rel=1e-3)
    flag = next(f for f in x_axis.flags if f.code == "tick_label_reading_chosen")
    assert flag.details["decimal_mark"] == mark
    assert not any(f.code == "tick_label_reading_ambiguous" for f in x_axis.flags)


def test_three_digit_groups_without_evidence_are_flagged_with_both_readings() -> None:
    """calibration-1: with no number in the figure that shows the decimal mark, one reading is kept and the doubt is flagged."""
    x_axis = run(_comma_x_axis(["0", "5", "10", "15"]))[0].axis("x")
    flag = next(f for f in x_axis.flags if f.code == "tick_label_reading_ambiguous")
    assert {max(flag.details["chosen_values"]), max(flag.details["other_values"])} == {12500.0, 12.5}
    assert flag.severity == "warning"


def test_spaced_dash_on_every_right_axis_label_is_read_as_a_tick_mark() -> None:
    """calibration-1 (c): '- 5' on every label of a y axis; only the unsigned reading grows upward."""
    c = Canvas()
    c.hline(X_ROW, Y_COL - 1, 930)
    c.vline(930, 100, X_ROW + 1)
    for col, label in zip(X_TICKS, X_VALUES):
        c.tick_x(X_ROW, col)
        c.text(label, col, X_ROW + 45)
    for row, label in zip(Y_TICKS, ["- 5", "- 10", "- 15", "- 20"]):
        c.tick_y(930, row, side="right")
        c.text(label, 930 + 55, row, w=60)
    panel = run(c)[0]
    y_axis = panel.axis("y")
    assert y_axis.side == "right" and y_axis.calibration is not None
    assert float(y_axis.calibration.px_to_value(190.0)) == pytest.approx(20.0, abs=0.05)
    assert any(f.code == "tick_label_reading_chosen" and f.details.get("evidence") == "axis direction" for f in y_axis.flags)


def test_labelled_range_and_shared_calibration_notes() -> None:
    """calibration-6 and -8: the labelled range is recorded, and a shared calibration says it was copied."""
    c = Canvas(height=1100, width=1000)
    for bottom, top in ((500, 120), (1000, 620)):
        c.hline(bottom, Y_COL - 1, 900)
        c.vline(Y_COL, top, bottom + 1)
        for k, row in enumerate(range(bottom, top - 1, -100)):
            c.tick_y(Y_COL, row)
            c.text(str(k), Y_COL - 60, row, w=24)
        for col in range(150, 901, 150):
            c.tick_x(bottom, col)
    for col, label in zip(range(150, 901, 150), X_VALUES):
        c.text(label, col, 1000 + 45)
    upper, lower = sorted(run(c), key=lambda p: p.plot_rect[1])
    assert lower.axis("x").labelled_range == pytest.approx((0.0, 25.0))
    assert lower.axis("y").labelled_range == pytest.approx((0.0, 3.0))
    shared = upper.axis("x")
    assert shared.calibration.method.startswith("shared:")
    assert "copied from the x axis of panel" in shared.calibration.notes and "not fitted" in shared.calibration.notes
    assert shared.labelled_range == pytest.approx((0.0, 25.0))


def test_decimal_shift_from_a_sibling_is_recorded_in_method_and_notes() -> None:
    """calibration-8: an axis rescaled after the fit says so in its method and notes."""
    lower = ["26", "28", "30", "32", "34", "36"]
    upper = ["2.6", "2.8", "3.0", "3.2", "3.4", "3.6"]
    panels = run(_stacked_pair(lower, upper))
    x_axis = max(panels, key=lambda p: p.plot_rect[1]).axis("x")
    assert x_axis.calibration.method == "tick_labels+decimal_shift:1"
    assert "divided by 10^1" in x_axis.calibration.notes
    assert x_axis.labelled_range == pytest.approx((2.6, 3.6))


def test_titled_left_line_keeps_the_right_axis_secondary() -> None:
    """calibration-9 guard: a left line with a title of its own (an overlay's detector trace) is not replaced by the right axis."""
    c = _overlay_with_right_log_axis()
    c.tokens = [t for t in c.tokens if t.text not in Y_VALUES]  # the left axis prints no numbers, but keeps its title
    panel = run(c)[0]
    assert panel.axis("y").side == "left"
    assert panel.axis("y", "secondary") is not None
    assert not any(f.code == "secondary_y_promoted" for f in panel.flags)


def test_untitled_bare_left_line_gives_way_to_the_numbered_right_axis() -> None:
    """calibration-9: a left frame line with ticks but no numbers and no title; the right axis is the panel's y scale."""
    c = _overlay_with_right_log_axis()
    c.tokens = [t for t in c.tokens if t.text not in (*Y_VALUES, "RI", "signal")]
    panel = run(c)[0]
    y_axis = panel.axis("y")
    assert y_axis.side == "right" and y_axis.calibration is not None and y_axis.calibration.scale == "log10"
    assert panel.axis("y", "secondary") is None
    assert any(f.code == "secondary_y_promoted" and f.severity == "warning" for f in panel.flags)


# --- Repair round 5: title strips under readers that find text in any direction -----------------


class AnyDirectionStripOcr(StripOcr):
    """A reader like RapidOCR: it ignores page modes and finds upright words in a turned pass."""

    name = "rapid"

    def __init__(self, upright_words) -> None:
        super().__init__({})
        self.upright_words = upright_words

    def words(self, image, psm=11, scale=None, whitelist=None, rotate=0, min_conf=0):
        self.word_calls.append((psm, rotate))
        return [TextToken(t, b, conf, "ocr", rotate) for t, b, conf in self.upright_words]


def test_two_line_upright_y_title_read_in_a_turned_pass_keeps_top_to_bottom_order() -> None:
    """[28] Fig.3 under RapidOCR: printed 'Signal' over 'Intensity' became 'Intensit Signal'."""
    c = l_plot()
    c.tokens = [t for t in c.tokens if t.text not in ("RI", "signal")]
    c.ink_blob(50, 300, 80, 70)  # an upright two-line title beside the y axis
    ocr = AnyDirectionStripOcr([("Signal", (6.0, 2.0, 70.0, 30.0), 99.0), ("Intensity", (2.0, 36.0, 90.0, 66.0), 99.0)])

    y_axis = run(c, ocr=ocr)[0].axis("y")

    assert y_axis.title_raw == "Signal Intensity"
    assert any(rotate == 0 for _, rotate in ocr.word_calls)  # read once more the way it is printed


def test_title_strip_is_read_once_per_scale_when_the_reader_ignores_page_modes() -> None:
    c = l_plot()
    c.tokens = [t for t in c.tokens if t.text not in ("RI", "signal")]
    c.ink_blob(50, 450, 30, 200)
    rapid = AnyDirectionStripOcr([("x", (4.0, 40.0, 30.0, 90.0), 20.0)])  # nothing usable: every read is spent
    run(c, ocr=rapid)
    tess = StripOcr({})
    run(c, ocr=tess)

    assert {psm for psm, _ in rapid.word_calls} == {AxisConfig().title_ocr_psms[0]}
    assert {psm for psm, _ in tess.word_calls} == set(AxisConfig().title_ocr_psms)


def test_sideways_words_are_not_taken_for_upright_ones() -> None:
    from chromfig.axes import _words_are_upright

    sideways = [TextToken("Molar", (4.0, 40.0, 30.0, 90.0), 88.0, "ocr", 90), TextToken("mass", (4.0, 100.0, 30.0, 150.0), 90.0, "ocr", 90)]
    upright = [TextToken("Signal", (36.0, 10.0, 102.0, 54.0), 99.0, "ocr", 90)]
    short = [TextToken("Mw", (0.0, 0.0, 40.0, 20.0), 99.0, "ocr", 90)]  # too short to judge
    assert not _words_are_upright(sideways)
    assert _words_are_upright(upright)
    assert not _words_are_upright(short)
    assert not _words_are_upright(sideways + upright)


class PartReadingStripOcr(StripOcr):
    """Reads only the lowest block of ink in a turned title strip as the title; any other crop as ``rest``."""

    def __init__(self, title: str, rest: str) -> None:
        super().__init__({})
        self.title, self.rest = title, rest

    def title_words(self, image, psm=7, scale=None, rotate=0, min_conf=0):
        dark = np.asarray(image).min(axis=2) < 128
        cols = np.nonzero(dark.any(axis=0))[0]
        rows = np.nonzero(dark.any(axis=1))[0]
        runs = np.split(rows, np.nonzero(np.diff(rows) > 1)[0] + 1)
        self.word_calls.append((psm, rotate))
        if rows[-1] - rows[0] > 60:  # the whole strip (the title block is 80 px long): only the lowest block is read
            run_rows = runs[-1]
            return [TextToken(self.title, (float(cols[0]), float(run_rows[0]), float(cols[-1] + 1), float(run_rows[-1] + 1)), 95.0, "ocr", rotate)]
        return [TextToken(self.rest, (float(cols[0]), float(rows[0]), float(cols[-1] + 1), float(rows[-1] + 1)), 90.0, "ocr", rotate)]


def _y_title_in_two_blocks(c: Canvas) -> None:
    c.tokens = [t for t in c.tokens if t.text not in ("RI", "signal")]
    c.ink_blob(50, 450, 26, 80)  # the part of the title the reader returns ("MW")
    c.ink_blob(50, 392, 26, 26)  # more of the title on the same line, one word space above it


@pytest.mark.parametrize(
    "rest, title, unread",
    [
        ("(x10^3)", "MW (x10^3)", False),  # a y title reads bottom to top, so ink above the words follows them
        ("(x10°)", "MW", True),  # the exponent was misread: no multiplier is invented, the doubt is flagged
        ("(x10)", "MW", True),  # "x10" may have lost its exponent: not added
    ],
)
def test_ink_continuing_a_strip_title_is_read_or_flagged(rest, title, unread) -> None:
    """[318] graphical abstract: printed 'MW (×10³)', the strip reading returned only 'MW' and the multiplier was lost silently."""
    c = l_plot()
    _y_title_in_two_blocks(c)
    ocr = PartReadingStripOcr("MW", rest)

    y_axis = run(c, ocr=ocr)[0].axis("y")

    flag = next((f for f in y_axis.flags if f.code == "axis_title_partly_unread"), None)
    if unread:
        assert y_axis.title_raw == "MW" and y_axis.multiplier is None
        assert flag is not None and flag.severity == "warning" and flag.details["read"] == [rest]
    else:
        assert y_axis.title_raw == title
        assert y_axis.multiplier == "x10^3" and flag is None


def test_title_without_leftover_ink_is_not_flagged() -> None:
    c = l_plot()
    c.tokens = [t for t in c.tokens if t.text not in ("RI", "signal")]
    c.ink_blob(50, 450, 26, 80)
    ocr = PartReadingStripOcr("Intensity", "never read")

    y_axis = run(c, ocr=ocr)[0].axis("y")

    assert y_axis.title_raw == "Intensity"
    assert not any(f.code == "axis_title_partly_unread" for f in y_axis.flags)


def test_fragments_read_twice_from_the_same_ink_keep_the_most_confident() -> None:
    """[306] Fig.4 under RapidOCR: 'M_p' came back as overlapping 'p', '4µ', 'M' and the title read 'M 4µ p (g/mol)'."""
    from chromfig.axes import _drop_overlapping_reads

    # Boxes as returned for a y title (reading bottom to top along the rows).
    words = [
        TextToken("(g/mol)", (32.0, 184.0, 116.0, 430.0), 63.0, "ocr", 90),
        TextToken("p", (71.0, 496.0, 140.0, 574.0), 99.0, "ocr", 90),
        TextToken("4µ", (34.0, 527.0, 140.0, 584.0), 79.0, "ocr", 90),
        TextToken("M", (34.0, 552.0, 96.0, 626.0), 99.0, "ocr", 90),
    ]
    kept = [w.text for w in _drop_overlapping_reads(words, along_x=False)]
    assert kept == ["(g/mol)", "p", "M"]  # the subscript p beside M shares less than half its length: both stay


def test_words_that_touch_are_both_kept() -> None:
    from chromfig.axes import _drop_overlapping_reads

    words = [TextToken("Elution", (0.0, 0.0, 70.0, 20.0), 90.0, "ocr"), TextToken("volume", (68.0, 0.0, 130.0, 20.0), 60.0, "ocr")]
    assert [w.text for w in _drop_overlapping_reads(words, along_x=True)] == ["Elution", "volume"]


# --- Repair round 6: axis-end multipliers and decimal-mark evidence ---------------------------


def test_tick_label_of_a_neighbouring_panel_is_never_an_axis_end_multiplier_or_a_suspected_one() -> None:
    """Item 3: two panels side by side; the right panel's y labels are printed in e-notation ('1e3'), and its lowest
    label sits at the end of the left panel's x axis. The left panel is read first, before that label is claimed by
    its own axis, so only the exclusion of words collected as tick labels keeps it from being taken for an offset."""
    c = Canvas(width=1400)
    c.hline(X_ROW, Y_COL - 1, 600)
    c.vline(Y_COL, 100, X_ROW + 1)
    for col, label in zip((150, 300, 450, 600), ("0", "5", "10", "15")):
        c.tick_x(X_ROW, col)
        c.text(label, col, X_ROW + 45)
    for row, label in zip(Y_TICKS, ("0", "1", "2", "3")):
        c.tick_y(Y_COL, row)
        c.text(label, Y_COL - 70, row)
    c.hline(X_ROW, 749, 1300)
    c.vline(750, 100, X_ROW + 1)
    for col, label in zip((750, 950, 1150), ("0", "5", "10")):
        c.tick_x(X_ROW, col)
        c.text(label, col, X_ROW + 45)
    for row, label in zip(Y_TICKS, ("1e3", "1e4", "1e5", "1e6")):
        c.tick_y(750, row)
        c.text(label, 690, row, w=60)
    left, right = sorted(run(c), key=lambda p: p.plot_rect[0])
    x_axis = left.axis("x")
    assert x_axis.multiplier is None
    assert not any(f.code in ("axis_multiplier_not_applied", "axis_multiplier_suspected") for f in x_axis.flags)
    assert right.axis("y").calibration is not None and right.axis("y").calibration.scale == "log10"


@pytest.mark.parametrize("printed", ["×10^{-2", "+1e3", "1e3"])
def test_unreadable_factor_at_an_axis_end_raises_doubt(printed) -> None:
    """Item 4: a word at the axis end that looks like a factor but cannot be read is flagged, never silently dropped."""
    c = l_plot()
    c.text(printed, Y_COL + 10, 70, w=70)  # just above the top of the y axis
    y_axis = run(c)[0].axis("y")
    assert y_axis.multiplier is None and y_axis.multiplier_value_factor is None
    flag = next(f for f in y_axis.flags if f.code == "axis_multiplier_suspected")
    assert flag.severity == "warning"
    assert flag.details["source"] == "axis_end" and flag.details["printed"] == printed
    assert float(y_axis.calibration.px_to_value(190.0)) == pytest.approx(1.5, abs=0.01)  # nothing applied


def test_legend_numbers_are_no_evidence_of_the_decimal_mark() -> None:
    """Item 5: '1,2' and '25,30' in a legend do not decide that '2,500' means 2.5; the reading stays ambiguous."""
    c = _comma_x_axis(["0", "5", "10", "15"])
    c.text("1,2", 700, 160, w=40)  # legend entries inside the plot, far from every axis line
    c.text("25,30", 700, 200, w=60)
    x_axis = run(c)[0].axis("x")
    assert not any(f.code == "tick_label_reading_chosen" and f.details.get("evidence") == "decimal mark" for f in x_axis.flags)
    flag = next(f for f in x_axis.flags if f.code == "tick_label_reading_ambiguous")
    assert flag.severity == "warning"
    assert {max(flag.details["chosen_values"]), max(flag.details["other_values"])} == {12500.0, 12.5}


# ----------------------------------------------------------------------------
# Repair round 7: a power of ten inside the unit bracket; a count in a unit
# ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "words, multiplier, form, value_factor",
    [
        (["M", "(10^3", "g/mol)"], "10^3", "unit", 1e3),  # the prefixed unit: read literally, by assumption
        (["M", "(x10^3", "g/mol)"], "x10^3", "bracket", None),  # a times sign: undecided
        (["Mn", "(×10⁻⁴", "g/mol)"], "×10⁻⁴", "bracket", None),
        (["Mn", "(g/mol", "×10^-3)"], "×10^-3", "bracket", None),  # after the unit: undecided
        (["M", "(10^-3", "g/mol)"], "10^-3", "bracket", None),  # a negative exponent: undecided
    ],
)
def test_power_in_the_unit_bracket_reaches_the_axis_with_its_direction_or_none(words, multiplier, form, value_factor) -> None:
    """Round 7 (lead's decision): only '(10^n unit)' with n > 0 gives the axis a value factor; nothing is applied."""
    c = l_plot()
    _x_title(c, words)
    x_axis = run(c)[0].axis("x")
    assert x_axis.multiplier == multiplier and x_axis.unit == "g/mol"
    assert x_axis.multiplier_value_factor == (None if value_factor is None else pytest.approx(value_factor))
    flag = next(f for f in x_axis.flags if f.code == "axis_multiplier_not_applied")  # sent to review in every case
    assert flag.details["form"] == form
    assert flag.details["value_factor"] == x_axis.multiplier_value_factor
    if value_factor is None:
        assert "magnitude" in x_axis.multiplier_meaning
    # Never applied: the calibration still gives the printed tick values.
    assert float(x_axis.calibration.px_to_value(900.0)) == pytest.approx(25.0, abs=0.05)


def test_power_counted_in_a_unit_raises_no_suspected_multiplier_on_the_axis() -> None:
    """Round 7 item 2: 'c (mg/10^3 L)' keeps the count in the unit without a false axis_multiplier_suspected."""
    c = l_plot()
    _x_title(c, ["c", "(mg/10^3", "L)"])
    x_axis = run(c)[0].axis("x")
    assert (x_axis.quantity, x_axis.unit, x_axis.multiplier) == ("c", "mg/10^3 L", None)
    assert not any(f.code == "axis_multiplier_suspected" for f in x_axis.flags)
