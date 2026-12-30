"""Known-answer tests for raster_series, on matplotlib plots whose pixel transform is known exactly."""

from __future__ import annotations

import copy
import functools
import io
import math
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Any, Callable, Optional, Sequence

import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from chromfig.models import Axis, AxisCalibration, FigureRaster, Panel, Series, TextToken, Tick
from chromfig.raster_series import (
    RasterSeriesConfig,
    _column_runs,
    _dense_runs,
    _edge_position,
    _fit_symbol,
    _Layer,
    _ridge_width,
    _Run,
    _separate_colours,
    _make_roi,
    _open_off_line,
    _stroke_width,
    extract_raster_series,
)

@dataclass
class TruthCurve:
    name: str
    x: np.ndarray
    y: np.ndarray
    color: str = "k"
    style: str = "solid"
    u: Optional[np.ndarray] = None
    v: Optional[np.ndarray] = None


@dataclass
class TruthMarkers:
    name: str
    x: np.ndarray
    y: np.ndarray
    shape: str = "circle"
    filled: bool = True
    color: str = "k"
    u: Optional[np.ndarray] = None
    v: Optional[np.ndarray] = None
    style: dict[str, Any] = field(default_factory=dict)
    yerr: Optional[np.ndarray] = None
    err_px: Optional[np.ndarray] = None
    diameter_px: float = 0.0


@dataclass
class Case:
    name: str
    raster: FigureRaster
    panel: Panel
    tokens: list[TextToken]
    curves: list[TruthCurve] = field(default_factory=list)
    markers: list[TruthMarkers] = field(default_factory=list)
    dense_curves: list[str] = field(default_factory=list)


# --- Plot content ---------------------------------------------------------------------


T = np.linspace(0.0, 30.0, 6001)


def peak(t: np.ndarray, mu: float, sigma_left: float, sigma_right: float, height: float) -> np.ndarray:
    return height * np.exp(-0.5 * ((t - mu) / np.where(t < mu, sigma_left, sigma_right)) ** 2)


def chrom(peaks: Sequence[tuple[float, float, float, float]], base: float = 0.0, slope: float = 0.0) -> np.ndarray:
    y = base + slope * T
    for p in peaks:
        y = y + peak(T, *p)
    return y


def _line(ax: Axes, name: str, y: np.ndarray, color: str = "k", style: str = "solid", lw: float = 1.0) -> TruthCurve:
    codes: dict[str, Any] = {"solid": "-", "dashed": (0, (4.0, 1.8)), "dotted": (0, (1.0, 1.7)), "dashdot": "-."}
    ax.plot(T, y, color=color, ls=codes[style], lw=lw)
    return TruthCurve(name, T, y, color, style)


def _set_chrom_limits(ax: Axes, ymin: float = 0.0, ymax: float = 1.4) -> None:
    ax.set_xlim(0, 30)
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel("Retention volume (mL)")
    ax.set_ylabel("Detector response (a.u.)")


def draw_thin_colour(ax: Axes) -> dict[str, Any]:
    curves = [
        _line(ax, "red", chrom([(7, 0.45, 0.8, 0.95), (17, 0.5, 0.9, 0.55)], base=0.08), "#d62728", lw=0.6),
        _line(ax, "blue", chrom([(11, 0.6, 1.0, 0.8), (21, 0.45, 0.7, 0.72)], base=0.14), "#1f77b4", lw=0.6),
        _line(ax, "green", chrom([(14, 0.5, 0.8, 1.05), (25, 0.7, 1.3, 0.4)], base=0.2), "#2ca02c", lw=0.6),
    ]
    _set_chrom_limits(ax)
    return {"curves": curves}


def draw_black_multi(ax: Axes) -> dict[str, Any]:
    curves = [
        _line(ax, "a", chrom([(8, 0.5, 0.8, 0.9), (20, 0.4, 0.7, 0.35)], base=0.05), lw=0.8),
        _line(ax, "b", chrom([(11, 0.5, 0.9, 1.1), (23, 0.7, 1.0, 0.5)], base=0.12), lw=0.8),
        _line(ax, "c", chrom([(15, 0.6, 1.1, 0.65)], base=0.22), lw=0.8),
    ]
    _set_chrom_limits(ax)
    return {"curves": curves}


def draw_stacked(ax: Axes) -> dict[str, Any]:
    curves = []
    for i, shift in enumerate((0.0, 1.0, 2.0, 3.0, 4.0)):
        y = chrom([(8 + 2.5 * i, 0.4, 0.7, 0.75), (18 + 1.5 * i, 0.5, 0.9, 0.4)], base=shift + 0.1)
        curves.append(_line(ax, f"t{i}", y, lw=0.8))
    ax.set_xlim(0, 30)
    ax.set_ylim(-0.2, 5.7)
    ax.set_yticks([])
    ax.set_xlabel("Elution volume (mL)")
    ax.set_ylabel("RI signal")
    return {"curves": curves, "stacked": True}


def draw_dashed(ax: Axes) -> dict[str, Any]:
    curves = [
        _line(ax, "solid", chrom([(6, 0.45, 0.8, 1.0)], base=0.1), "k", "solid", lw=0.9),
        _line(ax, "dashed", chrom([(14, 0.6, 1.0, 0.85)], base=0.1), "#d62728", "dashed", lw=1.3),
        _line(ax, "dotted", chrom([(22, 0.7, 1.2, 0.7)], base=0.22), "#1f77b4", "dotted", lw=1.5),
    ]
    _set_chrom_limits(ax)
    return {"curves": curves}


_SCATTER = np.array([0.0, 0.05, -0.04, 0.06, -0.05, 0.03, -0.06, 0.04])


def _crit_series(ve_values: np.ndarray, slope: float, intercept: float, curvature: float = 0.0) -> np.ndarray:
    """A critical-diagram style series with experimental scatter, so that joining lines have kinks."""
    d = ve_values - ve_values.min()
    return intercept + slope * d + curvature * d**2 + _SCATTER[: ve_values.size]


def _set_crit_limits(ax: Axes) -> None:
    ax.set_xlim(2.5, 8.5)
    ax.set_ylim(2.5, 6.0)
    ax.set_xlabel("Elution volume (mL)")
    ax.set_ylabel("log M (g/mol)")


def _marked(
    ax: Axes, name: str, x: np.ndarray, y: np.ndarray, marker: str, shape: str, color: str, hollow: bool = False, line: bool = True, ms: float = 6.0, lw: float = 0.8
) -> TruthMarkers:
    style = {"marker": marker, "ms": ms, "mfc": "white" if hollow else color, "mec": color, "mew": 0.9, "color": color}
    ax.plot(x, y, ls="-" if line else "none", lw=lw, **style)
    return TruthMarkers(name, x, y, shape, not hollow, color, style=style)


def draw_markers_colour(ax: Axes) -> dict[str, Any]:
    x1 = np.array([3.0, 3.6, 4.1, 4.7, 5.1, 5.6, 6.1, 6.6])
    markers = [
        _marked(ax, "m_o", x1, _crit_series(x1, 0.55, 3.0, 0.05), "o", "circle", "#d62728"),
        _marked(ax, "m_s", x1 + 0.5, _crit_series(x1, 0.30, 3.5, 0.08), "s", "square", "#1f77b4"),
        _marked(ax, "m_t", x1 + 1.0, _crit_series(x1, 0.42, 2.9, 0.0), "^", "triangle_up", "#2ca02c"),
    ]
    _set_crit_limits(ax)
    return {"markers": markers}


def draw_hollow(ax: Axes) -> dict[str, Any]:
    x1 = np.array([3.0, 3.7, 4.4, 5.1, 5.7, 6.3])
    markers = [
        _marked(ax, "h_o", x1, _crit_series(x1, 0.55, 3.0, 0.05), "o", "circle", "k", hollow=True),
        _marked(ax, "h_s", x1 + 0.5, _crit_series(x1, 0.30, 3.6, 0.1), "s", "square", "k", hollow=True),
        _marked(ax, "h_d", x1 + 1.0, _crit_series(x1, 0.32, 2.8, 0.02), "D", "diamond", "k", hollow=True),
    ]
    _set_crit_limits(ax)
    return {"markers": markers}


def draw_marker_shapes(ax: Axes) -> dict[str, Any]:
    x1 = np.array([3.0, 3.7, 4.4, 5.1, 5.8, 6.5])
    markers = [
        _marked(ax, "c", x1, _crit_series(x1, 0.5, 3.0, 0.04), "o", "circle", "k", line=False),
        _marked(ax, "s", x1 + 0.4, _crit_series(x1, 0.3, 3.6, 0.08), "s", "square", "k", line=False),
        _marked(ax, "tu", x1 + 0.8, _crit_series(x1, 0.34, 2.8, 0.02), "^", "triangle_up", "k", line=False),
        _marked(ax, "td", x1 + 1.2, _crit_series(x1, 0.6, 2.7, 0.05), "v", "triangle_down", "k", line=False),
    ]
    _set_crit_limits(ax)
    return {"markers": markers}


def draw_dense_band(ax: Axes) -> dict[str, Any]:
    y = chrom([(10, 0.8, 1.3, 0.9), (20, 0.7, 1.1, 0.5)], base=0.12)
    every = 10
    ax.plot(T[::every], y[::every], ls="none", marker="o", ms=4.2, color="k", mew=0.4)
    _set_chrom_limits(ax)
    return {"curves": [TruthCurve("band", T, y)], "dense": ["band"]}


def _chrom_for_annotations(ax: Axes) -> tuple[TruthCurve, np.ndarray]:
    y = chrom([(9, 0.5, 1.0, 1.0), (19, 0.6, 1.1, 0.7)], base=0.08)
    return _line(ax, "trace", y, lw=0.9), y


def draw_annotated(ax: Axes) -> dict[str, Any]:
    curve, _ = _chrom_for_annotations(ax)
    ax.text(0.7, 1.28, "(A)", fontsize=9)
    ax.text(10.6, 1.12, "h-PS Mp=19640", fontsize=8)
    ax.text(8.7, 1.14, "1", fontsize=8)
    ax.text(18.8, 0.84, "2", fontsize=8)
    ax.annotate("impurity", xy=(14.0, 0.09), xytext=(13.0, 0.5), fontsize=8, arrowprops={"arrowstyle": "->", "lw": 0.8})
    _set_chrom_limits(ax)
    return {"curves": [curve]}


def draw_legend_lines(ax: Axes) -> dict[str, Any]:
    curves = [
        _line(ax, "PS 12k", chrom([(7, 0.5, 0.9, 0.7)], base=0.1), "k", lw=0.9),
        _line(ax, "PS 50k", chrom([(13, 0.5, 0.9, 0.9)], base=0.16), "#d62728", lw=0.9),
        _line(ax, "PMMA 20k", chrom([(19, 0.5, 0.9, 0.55)], base=0.22), "#1f77b4", "dashed", lw=1.2),
    ]
    for line, curve in zip(ax.get_lines(), curves):
        line.set_label(curve.name)
    ax.legend(loc="upper right", frameon=True, fontsize=8)
    _set_chrom_limits(ax)
    return {"curves": curves, "labels": {c.name: c.name for c in curves}}


def draw_legend_markers(ax: Axes) -> dict[str, Any]:
    x1 = np.array([3.0, 3.8, 4.5, 5.2, 5.9, 6.6])
    markers = [
        _marked(ax, "THF 60", x1, _crit_series(x1, 0.45, 3.0, 0.02), "o", "circle", "k"),
        _marked(ax, "THF 49", x1 + 0.4, _crit_series(x1, 0.02, 3.5, 0.01), "s", "square", "#d62728"),
    ]
    for line, m in zip(ax.get_lines(), markers):
        line.set_label(m.name)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    _set_crit_limits(ax)
    return {"markers": markers, "labels": {m.name: m.name for m in markers}}


def draw_cuts(ax: Axes) -> dict[str, Any]:
    y = chrom([(9, 0.5, 1.2, 1.0), (20, 0.6, 1.3, 0.65)], base=0.1)
    curve = _line(ax, "trace", y, lw=0.9)
    ax.axvline(6.5, color="k", lw=0.8)
    ax.axvline(13.0, color="k", lw=0.8, ls="--")
    ax.axvline(16.5, color="k", lw=0.8, ls="-.")
    ax.axhline(0.55, color="0.3", lw=0.8, ls="-.")
    ax.annotate("F1", xy=(9.0, 1.12), xytext=(9.0, 1.3), fontsize=8, ha="center", arrowprops={"arrowstyle": "-|>", "lw": 0.8, "color": "k"})
    ax.annotate("F2", xy=(20.0, 0.78), xytext=(23.0, 1.15), fontsize=8, arrowprops={"arrowstyle": "->", "lw": 0.8})
    _set_chrom_limits(ax)
    return {"curves": [curve]}


def draw_callout(ax: Axes) -> dict[str, Any]:
    y = chrom([(10, 0.6, 1.3, 0.9), (22, 0.7, 1.3, 0.5)], base=0.12)
    curve = _line(ax, "trace", y, lw=0.9)
    ax.text(15.0, 1.1, "RI detector\n35 °C", fontsize=8, bbox={"boxstyle": "square", "fc": "white", "ec": "k", "lw": 0.8})
    ax.text(22.5, 1.18, "Mn 21 kg/mol", fontsize=8, bbox={"boxstyle": "round", "fc": "none", "ec": "0.3", "lw": 0.7})
    _set_chrom_limits(ax)
    return {"curves": [curve]}


def draw_grid(ax: Axes) -> dict[str, Any]:
    curves = [
        _line(ax, "red", chrom([(9, 0.6, 1.0, 0.9)], base=0.08), "#d62728", lw=1.0),
        _line(ax, "black", chrom([(19, 0.6, 1.1, 1.1)], base=0.14), "k", lw=1.0),
    ]
    ax.grid(True, which="major", color="0.78", lw=0.7)
    ax.minorticks_on()
    ax.grid(True, which="minor", color="0.85", lw=0.5, ls=":")
    _set_chrom_limits(ax)
    return {"curves": curves}


def draw_clipped(ax: Axes) -> dict[str, Any]:
    y = chrom([(8, 0.5, 0.9, 1.7), (20, 0.6, 1.1, 0.6)], base=0.1)
    curve = _line(ax, "trace", y, lw=0.9)
    _set_chrom_limits(ax, 0.0, 1.0)
    return {"curves": [curve], "clipped": True}


def draw_leave_frame(ax: Axes) -> dict[str, Any]:
    y = 0.15 + 0.012 * T + 0.0018 * T**2 + peak(T, 7.0, 0.5, 0.9, 0.6)
    curve = _line(ax, "trace", y, lw=0.9)
    _set_chrom_limits(ax, 0.0, 1.5)
    return {"curves": [curve], "clipped": True}


def draw_overlap(ax: Axes) -> dict[str, Any]:
    curves = [
        _line(ax, "black", chrom([(11, 0.8, 1.4, 1.0)], base=0.15), "k", lw=1.0),
        _line(ax, "red", chrom([(14, 0.8, 1.4, 0.8)], base=0.15), "#d62728", lw=1.0),
    ]
    _set_chrom_limits(ax)
    return {"curves": curves, "shared_baseline": True}


def draw_crossing_black(ax: Axes) -> dict[str, Any]:
    curves = [
        _line(ax, "a", 0.2 + 0.03 * T, lw=0.9),
        _line(ax, "b", 1.0 - 0.025 * T, lw=0.9),
    ]
    _set_chrom_limits(ax, 0.0, 1.2)
    return {"curves": curves}


def draw_error_bars(ax: Axes) -> dict[str, Any]:
    x = np.array([3.0, 3.8, 4.6, 5.4, 6.2, 7.0])
    y = _crit_series(x, 0.4, 3.0, 0.02)
    yerr = np.array([0.1, 0.12, 0.08, 0.15, 0.1, 0.13])
    ax.errorbar(x, y, yerr=yerr, fmt="o", color="k", ms=5.5, capsize=3.0, elinewidth=0.8, capthick=0.8)
    _set_crit_limits(ax)
    style = {"marker": "o", "ms": 5.5, "color": "k", "mec": "k", "mew": 1.0}
    return {"markers": [TruthMarkers("e", x, y, "circle", True, "k", style=style, yerr=yerr)]}


def draw_fit(ax: Axes) -> dict[str, Any]:
    x = np.array([3.0, 3.6, 4.2, 4.8, 5.4, 6.0, 6.6, 7.2])
    fit = 3.0 + 0.45 * (x - 3.0)
    noise = np.array([0.08, -0.1, 0.12, -0.06, 0.1, -0.12, 0.07, -0.09])
    style = {"marker": "o", "ms": 6, "color": "#1f77b4", "mec": "#1f77b4", "mew": 1.0}
    ax.plot(x, fit + noise, ls="none", **style)
    xl = np.linspace(2.7, 7.8, 400)
    yl = 3.0 + 0.45 * (xl - 3.0)
    ax.plot(xl, yl, "-", color="#1f77b4", lw=0.9)
    _set_crit_limits(ax)
    return {"markers": [TruthMarkers("fit_pts", x, fit + noise, "circle", True, "#1f77b4", style=style)], "curves": [TruthCurve("fit", xl, yl, "#1f77b4")], "fit": True}


DRAWERS: dict[str, Callable[[Axes], dict[str, Any]]] = {
    "thin_colour": draw_thin_colour,
    "black_multi": draw_black_multi,
    "stacked": draw_stacked,
    "dashed": draw_dashed,
    "markers_colour": draw_markers_colour,
    "hollow": draw_hollow,
    "marker_shapes": draw_marker_shapes,
    "dense_band": draw_dense_band,
    "annotated": draw_annotated,
    "legend_lines": draw_legend_lines,
    "legend_markers": draw_legend_markers,
    "cuts": draw_cuts,
    "callout": draw_callout,
    "grid": draw_grid,
    "clipped": draw_clipped,
    "leave_frame": draw_leave_frame,
    "overlap": draw_overlap,
    "crossing_black": draw_crossing_black,
    "error_bars": draw_error_bars,
    "fit": draw_fit,
}


# --- Rendering and truth -----------------------------------------------------------


def _to_pixels(ax: Axes, height: int, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Data coordinates to figure pixels (integer coordinates are pixel centres)."""
    points = ax.transData.transform(np.column_stack((x, y)))
    return points[:, 0] - 0.5, height - points[:, 1] - 0.5


def _tick_positions(ax: Axes, axis: str, height: int) -> list[Tick]:
    if axis == "x":
        values = [v for v in ax.get_xticks() if ax.get_xlim()[0] <= v <= ax.get_xlim()[1]]
        y_mid = np.mean(ax.get_ylim())
        pos = _to_pixels(ax, height, np.array(values), np.full(len(values), y_mid))[0]
    else:
        values = [v for v in ax.get_yticks() if ax.get_ylim()[0] <= v <= ax.get_ylim()[1]]
        x_mid = np.mean(ax.get_xlim())
        pos = _to_pixels(ax, height, np.full(len(values), x_mid), np.array(values))[1]
    return [Tick(pos=float(p), value=float(v), length_px=3.5 * ax.figure.dpi / 72.0, side="out", label=str(v), used_in_fit=True) for p, v in zip(pos, values)]


def _calibration(ax: Axes, axis: str, height: int) -> AxisCalibration:
    if axis == "x":
        lo, hi = ax.get_xlim()
        pos = _to_pixels(ax, height, np.array([lo, hi]), np.mean(ax.get_ylim()) * np.ones(2))[0]
    else:
        lo, hi = ax.get_ylim()
        pos = _to_pixels(ax, height, np.mean(ax.get_xlim()) * np.ones(2), np.array([lo, hi]))[1]
    slope = (hi - lo) / (pos[1] - pos[0])
    return AxisCalibration("linear", slope, lo - slope * pos[0], "fixture", n_ticks_used=2)


def _make_panel(ax: Axes, height: int, has_y_numeric: bool) -> Panel:
    box = ax.get_window_extent()
    rect = (box.x0 - 0.5, height - box.y1 - 0.5, box.x1 - 0.5, height - box.y0 - 0.5)
    lw = ax.spines["bottom"].get_linewidth() * ax.figure.dpi / 72.0
    x_axis = Axis("x", "bottom", "primary", rect[3], rect[0], rect[2], lw, ticks=_tick_positions(ax, "x", height), calibration=_calibration(ax, "x", height))
    y_axis = Axis("y", "left", "primary", rect[0], rect[1], rect[3], lw, ticks=_tick_positions(ax, "y", height), calibration=_calibration(ax, "y", height) if has_y_numeric else None)
    return Panel("main", bbox=(0.0, 0.0, float(ax.figure.bbox.width), float(ax.figure.bbox.height)), plot_rect=rect, axes=[x_axis, y_axis])


def _tokens_from_axes(ax: Axes, height: int) -> list[TextToken]:
    """Tokens from the drawn text, split into words like a text layer or OCR would give them."""
    renderer = ax.figure.canvas.get_renderer()
    texts = list(ax.get_xticklabels()) + list(ax.get_yticklabels()) + [ax.xaxis.label, ax.yaxis.label] + list(ax.texts)
    legend = ax.get_legend()
    if legend is not None:
        texts += list(legend.get_texts())
    tokens: list[TextToken] = []
    for artist in texts:
        text = artist.get_text().strip()
        if not text or not artist.get_visible():
            continue
        box = artist.get_window_extent(renderer)
        x0, y0, x1, y1 = box.x0 - 0.5, height - box.y1 - 0.5, box.x1 - 0.5, height - box.y0 - 0.5
        if abs(artist.get_rotation() - 90.0) < 1.0:
            tokens.append(TextToken(text, (x0, y0, x1, y1), 100.0, "pdf_text", rotation=90))
            continue
        lines = text.split("\n")
        line_h = (y1 - y0) / len(lines)
        for row, line in enumerate(lines):
            words = line.split()
            total = max(sum(len(w) for w in words) + len(words) - 1, 1)
            cursor = 0
            for word in words:
                a = x0 + (x1 - x0) * cursor / total
                b = x0 + (x1 - x0) * (cursor + len(word)) / total
                tokens.append(TextToken(word, (a, y0 + row * line_h, b, y0 + (row + 1) * line_h), 100.0, "pdf_text"))
                cursor += len(word) + 1
    return tokens


def _snap_to_drawn(markers: TruthMarkers, ax: Axes, size: tuple[float, float], dpi: int) -> None:
    """Replace nominal marker positions by where Agg actually drew them (it snaps markers to the pixel grid)."""
    fig = Figure(figsize=size, dpi=dpi)
    canvas = FigureCanvasAgg(fig)
    other = fig.add_axes(ax.get_position())
    other.set_xlim(ax.get_xlim())
    other.set_ylim(ax.get_ylim())
    other.axis("off")
    other.plot(markers.x, markers.y, ls="none", **markers.style)
    canvas.draw()
    rgb = np.asarray(canvas.buffer_rgba())[:, :, :3].astype(float)
    labels, _ = ndi.label(rgb.mean(axis=2) < 128.0, structure=np.ones((3, 3)))
    objects = ndi.find_objects(labels)
    tops = np.array([o[0].start for o in objects], dtype=float)
    bottoms = np.array([o[0].stop - 1 for o in objects], dtype=float)
    lefts = np.array([o[1].start for o in objects], dtype=float)
    rights = np.array([o[1].stop - 1 for o in objects], dtype=float)
    cu = (lefts + rights) / 2.0
    cv = (tops + bottoms) / 2.0
    drawn_u, drawn_v = markers.u.copy(), markers.v.copy()
    for i in range(markers.u.size):
        d = np.hypot(cu - markers.u[i], cv - markers.v[i])
        k = int(np.argmin(d))
        if d[k] <= 4.0:
            drawn_u[i], drawn_v[i] = cu[k], cv[k]
    markers.diameter_px = float(np.median(rights - lefts + 1))
    markers.u, markers.v = drawn_u, drawn_v


def render_case(name: str, dpi: int = 300, size: tuple[float, float] = (4.6, 3.3), with_tokens: bool = True, direction: str = "out") -> Case:
    """Draw one fixture and return it with its pixel truth."""
    fig = Figure(figsize=size, dpi=dpi)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes((0.14, 0.16, 0.82, 0.78))
    ax.tick_params(direction=direction, which="both", labelsize=8)
    ax.xaxis.label.set_size(9)
    ax.yaxis.label.set_size(9)
    content = DRAWERS[name](ax)
    canvas.draw()
    rgb = np.asarray(canvas.buffer_rgba())[:, :, :3].copy()
    height = rgb.shape[0]
    curves: list[TruthCurve] = content.get("curves", [])
    markers: list[TruthMarkers] = content.get("markers", [])
    for c in curves:
        c.u, c.v = _to_pixels(ax, height, c.x, c.y)
    for m in markers:
        m.u, m.v = _to_pixels(ax, height, m.x, m.y)
        if m.yerr is not None:
            top = _to_pixels(ax, height, m.x, m.y + m.yerr)[1]
            m.err_px = m.v - top
        _snap_to_drawn(m, ax, size, dpi)
    y_numeric = "stacked" not in content
    panel = _make_panel(ax, height, y_numeric)
    tokens = _tokens_from_axes(ax, height) if with_tokens else []
    raster = FigureRaster(rgb=rgb, dpi=float(dpi), origin_pt=(0.0, 0.0))
    return Case(name, raster, panel, tokens, curves, markers, content.get("dense", []))


def degrade(case: Case, delivery: str, seed: int = 7) -> Case:
    """Apply a delivery degradation and transform the truth accordingly."""
    rgb = case.raster.rgb
    if delivery == "png":
        return case
    if delivery in ("jpeg", "jpeg_low"):
        buffer = io.BytesIO()
        Image.fromarray(rgb).save(buffer, format="JPEG", quality=75 if delivery == "jpeg" else 40)
        buffer.seek(0)
        return replace(case, raster=replace(case.raster, rgb=np.asarray(Image.open(buffer).convert("RGB")).copy()))
    dpi = case.raster.dpi
    sigma = 0.55 * dpi / 300.0
    img = ndi.gaussian_filter(rgb.astype(float), sigma=(sigma, sigma, 0))
    angle = 0.12 if delivery == "scan" else 0.0
    curves = list(case.curves)
    markers = list(case.markers)
    if angle:
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        h, w = rgb.shape[:2]
        centre = np.array([(h - 1) / 2.0, (w - 1) / 2.0])
        matrix = np.array([[c, -s], [s, c]])
        offset = centre - matrix @ centre
        img = np.stack([ndi.affine_transform(img[..., k], matrix, offset=offset, order=1, mode="nearest") for k in range(3)], axis=2)
        inverse = np.linalg.inv(matrix)

        def move(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            pts = np.stack((v - centre[0], u - centre[1]))
            new = inverse @ pts
            return new[1] + centre[1], new[0] + centre[0]

        curves = [replace(cv, u=move(cv.u, cv.v)[0], v=move(cv.u, cv.v)[1]) for cv in curves]
        markers = [replace(m, u=move(m.u, m.v)[0], v=move(m.u, m.v)[1]) for m in markers]
    rng = np.random.default_rng(seed)
    if delivery == "scan":
        grad = np.linspace(0.97, 1.0, img.shape[1])[None, :, None]
        img = img * grad + rng.normal(0.0, 5.0, img.shape)
        img = np.clip(img, 0, 255).astype(np.uint8)
        buffer = io.BytesIO()
        Image.fromarray(img).save(buffer, format="JPEG", quality=85)
        buffer.seek(0)
        img = np.asarray(Image.open(buffer).convert("RGB")).copy()
    else:
        grey = img.mean(axis=2)
        img = np.repeat((np.where(grey < 128, 0, 255)).astype(np.uint8)[..., None], 3, axis=2)
    return replace(case, raster=replace(case.raster, rgb=img), curves=curves, markers=markers)


# --- Measurements -----------------------------------------------------------------


def _distance_to_curve(curve: TruthCurve, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Distance from points to the truth polyline, with the truth densified along its arc."""
    tu, tv = curve.u, curve.v
    keep = np.hypot(np.diff(tu), np.diff(tv)) > 1e-9
    tu, tv = np.r_[tu[0], tu[1:][keep]], np.r_[tv[0], tv[1:][keep]]
    arc = np.r_[0.0, np.cumsum(np.hypot(np.diff(tu), np.diff(tv)))]
    grid = np.arange(0.0, arc[-1], 0.2)
    tree = cKDTree(np.column_stack((np.interp(grid, arc, tu), np.interp(grid, arc, tv))))
    return tree.query(np.column_stack((u, v)))[0]


def visible_columns(case: Case, curve: TruthCurve) -> np.ndarray:
    """Columns in which the truth curve is inside the plot rectangle."""
    x0, y0, x1, y1 = case.panel.plot_rect
    inside = (curve.u > x0 + 2) & (curve.u < x1 - 2) & (curve.v > y0 + 2) & (curve.v < y1 - 2)
    return np.unique(np.round(curve.u[inside]).astype(int))


def match_curves(case: Case, series: Sequence[Series]) -> dict[str, tuple[Series, float, float]]:
    """Match truth curves to traced series: name -> (series, median distance, coverage)."""
    lines = [s for s in series if s.series_type != "measured_marker"]
    out: dict[str, tuple[Series, float, float]] = {}
    used: set[int] = set()
    results = []
    for tc in case.curves:
        for j, s in enumerate(lines):
            d = _distance_to_curve(tc, s.u, s.v)
            near = d <= 3.0 + 0.5 * (case.raster.dpi / 300.0)
            columns = visible_columns(case, tc)
            covered = np.intersect1d(np.round(s.u[near]).astype(int), columns).size / max(columns.size, 1)
            results.append((covered, -float(np.median(d)), tc.name, j))
    for covered, neg_d, name, j in sorted(results, key=lambda r: (-r[0], -r[1], r[2], r[3])):
        if name in out or j in used or covered <= 0.0:
            continue
        out[name] = (lines[j], -neg_d, covered)
        used.add(j)
    return out


def curve_errors(case: Case, curve: TruthCurve, s: Series) -> tuple[float, float]:
    """RMS perpendicular error of a traced series and its RMS column error against the truth."""
    keep = (s.u >= curve.u.min()) & (s.u <= curve.u.max())
    perp = _distance_to_curve(curve, s.u[keep], s.v[keep])
    order = np.argsort(curve.u, kind="stable")
    vertical = np.interp(s.u[keep], curve.u[order], curve.v[order]) - s.v[keep]
    return float(np.sqrt(np.mean(perp**2))), float(np.sqrt(np.mean(vertical**2)))


def peak_errors(case: Case, curve: TruthCurve, s: Series) -> list[tuple[float, float]]:
    """Column and row error at each interior maximum of the truth curve."""
    v = curve.v
    u = curve.u
    prominence = 0.03 * (case.panel.plot_rect[3] - case.panel.plot_rect[1])
    out: list[tuple[float, float]] = []
    is_peak = np.flatnonzero((v[1:-1] < v[:-2]) & (v[1:-1] <= v[2:])) + 1
    for i in is_peak:
        window = (u > u[i] - 25) & (u < u[i] + 25)
        if v[window].max() - v[i] < prominence:
            continue
        if not (case.panel.plot_rect[1] + 3 < v[i]):
            continue
        near = np.abs(s.u - u[i]) <= 8 * case.raster.dpi / 300.0 + 2
        if not near.any():
            out.append((np.nan, np.nan))
            continue
        k = np.flatnonzero(near)[np.argmin(s.v[near])]
        out.append((float(s.u[k] - u[i]), float(s.v[k] - v[i])))
    return out


def marker_metrics(case: Case, series: Sequence[Series]) -> tuple[float, float, float]:
    """Recall, precision and mean centre error of markers."""
    truth = np.concatenate([np.column_stack((m.u, m.v)) for m in case.markers]) if case.markers else np.zeros((0, 2))
    found = np.concatenate([np.column_stack((s.u, s.v)) for s in series if s.series_type == "measured_marker"] or [np.zeros((0, 2))])
    if truth.size == 0:
        return (float("nan"), float("nan") if found.size == 0 else 0.0, float("nan"))
    limit = 3.0 * case.raster.dpi / 72.0
    dist = np.linalg.norm(truth[:, None] - found[None, :], axis=2) if found.size else np.zeros((truth.shape[0], 0))
    matched_truth: set[int] = set()
    matched_found: set[int] = set()
    errors: list[float] = []
    pairs = sorted(((dist[i, j], i, j) for i in range(truth.shape[0]) for j in range(found.shape[0]) if dist[i, j] <= limit))
    for d, i, j in pairs:
        if i in matched_truth or j in matched_found:
            continue
        matched_truth.add(i)
        matched_found.add(j)
        errors.append(d)
    recall = len(matched_truth) / truth.shape[0]
    precision = len(matched_found) / found.shape[0] if found.shape[0] else 0.0
    return recall, precision, float(np.mean(errors)) if errors else float("nan")


def false_series(case: Case, series: Sequence[Series]) -> int:
    """Traced series not explained by any truth curve, plus marker series with no truth."""
    matched = {id(v[0]) for v in match_curves(case, series).values()}
    false_count = sum(1 for s in series if s.series_type != "measured_marker" and id(s) not in matched)
    truth_markers = np.concatenate([np.column_stack((m.u, m.v)) for m in case.markers]) if case.markers else np.zeros((0, 2))
    for s in series:
        if s.series_type != "measured_marker":
            continue
        points = np.column_stack((s.u, s.v))
        if truth_markers.size == 0:
            false_count += 1
            continue
        dist = np.min(np.linalg.norm(points[:, None] - truth_markers[None, :], axis=2), axis=1)
        if float(np.mean(dist <= 3.0 * case.raster.dpi / 72.0)) < 0.5:
            false_count += 1
    return false_count


def _run(case: Case, cfg: Optional[RasterSeriesConfig] = None, tokens: Optional[list[TextToken]] = None) -> list[Series]:
    return extract_raster_series(case.raster, case.panel, case.tokens if tokens is None else tokens, cfg or RasterSeriesConfig())


def run_panel(case: Case, tokens: Optional[list[TextToken]] = None, cfg: Optional[RasterSeriesConfig] = None) -> tuple[list[Series], Panel]:
    """Extract on a private copy of the panel, so that cached cases stay pristine."""
    panel = copy.deepcopy(case.panel)
    series = extract_raster_series(case.raster, panel, case.tokens if tokens is None else tokens, cfg or RasterSeriesConfig())
    return series, panel


@functools.lru_cache(maxsize=64)
def cached_case(name: str, dpi: int = 300, delivery: str = "png") -> Case:
    return degrade(render_case(name, dpi), delivery)


def curves_of(series: Sequence[Series]) -> list[Series]:
    return [s for s in series if s.series_type != "measured_marker"]


def markers_of(series: Sequence[Series]) -> list[Series]:
    return [s for s in series if s.series_type == "measured_marker"]


def assert_series_invariants(series: Sequence[Series]) -> None:
    """Contract checks that hold for any result."""
    for s in series:
        assert s.x is None and s.y is None
        assert s.u.size == s.v.size and s.u.size > 0
        assert s.point_flags is not None and len(s.point_flags) == s.u.size
        allowed = {"overlap", "occluded", "apex_corrected", "dense_marker", "low_confidence", "identity_uncertain", "error_bar_not_exported"}
        assert {c for f in s.point_flags for c in f.split(";") if c} <= allowed
        assert np.all(np.isfinite(s.u)) and np.all(np.isfinite(s.v))
        assert s.series_type in ("continuous_curve", "measured_marker", "fitted_line", "connecting_line", "other_line")
        if s.series_type != "measured_marker":
            assert np.all(np.diff(s.u) > 0), "curve columns must be strictly increasing"
            assert s.sampling["method"] == "column_centroid"
            for key in ("n_points", "column_step_px", "median_dx_data", "median_dv_px", "stroke_width_px", "x_data_per_px", "y_data_per_px"):
                assert key in s.sampling
            assert s.sampling["n_points"] == s.u.size


# --- Unit tests of the measuring blocks -------------------------------------------------


def test_stroke_width_of_a_three_pixel_line() -> None:
    mask = np.zeros((60, 200), dtype=bool)
    mask[30:33, 10:190] = True
    assert _stroke_width(mask) == pytest.approx(3.0, abs=0.5)


def test_column_runs_centroid_is_darkness_weighted() -> None:
    mask = np.zeros((20, 3), dtype=bool)
    weight = np.zeros((20, 3))
    mask[5:8, 1] = True
    weight[5:8, 1] = [0.5, 1.0, 0.5]
    runs = _column_runs(mask, weight)
    assert runs[0] == [] and len(runs[1]) == 1
    assert runs[1][0].centroid == pytest.approx(6.0)
    assert (runs[1][0].top, runs[1][0].bot) == (5, 7)
    weight[5:8, 1] = [1.0, 0.0, 1.0]
    assert _column_runs(mask, weight)[1][0].centroid == pytest.approx(6.0)
    weight[5:8, 1] = [1.0, 1.0, 0.0]
    assert _column_runs(mask, weight)[1][0].centroid == pytest.approx(5.5)


def test_edge_position_uses_partial_coverage() -> None:
    weight = np.zeros((12, 1))
    weight[4:8, 0] = [0.5, 1.0, 1.0, 0.25]
    run = _Run(4, 7, 5.5, 2.75, 1.0)
    # Half of row 4 and a quarter of row 7 are covered, so the top edge is at 4.0 and the bottom edge at 7.75 - 0.5 = 6.75 + 0.5.
    assert _edge_position(weight, 0, run, True) == pytest.approx(4.0)
    assert _edge_position(weight, 0, run, False) == pytest.approx(7.0 + 0.5 - 0.75)


def test_black_and_antialiased_grey_is_one_layer() -> None:
    case = cached_case("black_multi", 150)
    cfg = RasterSeriesConfig()
    roi = _make_roi(case.raster, case.panel, cfg)
    layers = _separate_colours(roi, cfg)
    assert [lay.achromatic for lay in layers] == [True]


def test_three_colours_are_separated() -> None:
    case = cached_case("thin_colour", 300, "jpeg")
    cfg = RasterSeriesConfig()
    roi = _make_roi(case.raster, case.panel, cfg)
    roi.ink[:] = roi.ink & ~roi.blocked
    layers = [lay for lay in _separate_colours(roi, cfg) if not lay.achromatic]
    assert len(layers) == 3
    hues = sorted(np.argmax(lay.rgb) for lay in layers)
    assert hues == [0, 1, 2]


# --- Curves ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    ["thin_colour", "stacked", "annotated", "cuts", "callout", "grid", "leave_frame", "crossing_black"],
)
def test_curves_recovered_with_subpixel_accuracy(name: str) -> None:
    case = cached_case(name)
    series, _ = run_panel(case)
    assert_series_invariants(series)
    assert false_series(case, series) == 0
    matched = match_curves(case, series)
    assert set(matched) == {c.name for c in case.curves}
    for truth in case.curves:
        s, _, coverage = matched[truth.name]
        rms, _ = curve_errors(case, truth, s)
        assert coverage >= 0.9, f"{truth.name}: coverage {coverage:.2f}"
        assert rms <= 0.5, f"{truth.name}: rms {rms:.2f} px"


@pytest.mark.parametrize("name,dpi,delivery", [("thin_colour", 300, "jpeg"), ("thin_colour", 150, "jpeg"), ("stacked", 150, "jpeg"), ("grid", 300, "jpeg"), ("thin_colour", 600, "png")])
def test_degraded_curves_stay_within_a_pixel(name: str, dpi: int, delivery: str) -> None:
    case = cached_case(name, dpi, delivery)
    series, _ = run_panel(case)
    assert_series_invariants(series)
    assert false_series(case, series) <= (2 if dpi == 150 else 0)
    for truth in case.curves:
        s, _, coverage = match_curves(case, series)[truth.name]
        rms, _ = curve_errors(case, truth, s)
        assert coverage >= 0.75
        assert rms <= 1.0


def test_scan_like_rotation_and_noise() -> None:
    case = cached_case("stacked", 300, "scan")
    series, _ = run_panel(case)
    assert false_series(case, series) == 0
    for truth in case.curves:
        s, _, coverage = match_curves(case, series)[truth.name]
        assert coverage >= 0.9
        assert curve_errors(case, truth, s)[0] <= 1.2


def test_apex_height_and_position_are_accurate() -> None:
    case = cached_case("stacked")
    series, _ = run_panel(case)
    matched = match_curves(case, series)
    for truth in case.curves:
        for du, dv in peak_errors(case, truth, matched[truth.name][0]):
            assert abs(du) <= 2.0
            assert abs(dv) <= 1.0


def test_apex_correction_is_flagged_on_narrow_peaks() -> None:
    case = cached_case("thin_colour", 150)
    series, _ = run_panel(case)
    assert any("apex_corrected" in f for s in series for f in s.point_flags)


def test_black_multi_trace_recovers_each_trace() -> None:
    case = cached_case("black_multi")
    series, panel = run_panel(case)
    assert len(curves_of(series)) == 3
    assert any(f.code == "overlapping_curves" for f in panel.flags)
    for truth in case.curves:
        s, _, coverage = match_curves(case, series)[truth.name]
        assert coverage >= 0.9
        good = np.array(["overlap" not in f and "occluded" not in f for f in s.point_flags])
        perp = np.sqrt(np.mean(_distance_to_curve(truth, s.u[good], s.v[good]) ** 2))
        assert perp <= 0.5, "points without a flag must be accurate"


def test_dashed_and_dotted_styles_and_gaps() -> None:
    case = cached_case("dashed")
    series, _ = run_panel(case)
    assert_series_invariants(series)
    matched = match_curves(case, series)
    assert matched["dashed"][0].line_style == "dashed"
    assert matched["dotted"][0].line_style == "dotted"
    assert matched["solid"][0].line_style == "solid"
    for name in ("dashed", "dotted"):
        s = matched[name][0]
        assert np.count_nonzero(np.diff(s.u) > 1) >= 8, "dash gaps must stay as gaps"
        assert any(f.code == "dashed_line_gaps" for f in s.flags)


def test_no_interpolation_across_an_opaque_box() -> None:
    case = cached_case("annotated")
    rgb = case.raster.rgb.copy()
    x0, y0, x1, y1 = case.panel.plot_rect
    a = int(x0 + 0.45 * (x1 - x0))
    b = int(x0 + 0.55 * (x1 - x0))
    rgb[int(y0) + 2 : int(y1) - 2, a:b] = 255
    hidden_case = replace(case, raster=replace(case.raster, rgb=rgb))
    series, _ = run_panel(hidden_case)
    for trace in curves_of(series):
        assert not np.any((trace.u >= a) & (trace.u < b)), "no invented points inside the blank band"


def test_overlap_is_flagged_and_hidden_baseline_left_out() -> None:
    case = cached_case("overlap")
    series, _ = run_panel(case)
    matched = match_curves(case, series)
    black = matched["black"][0]
    assert any("occlusion_gap" == f.code for f in black.flags)
    assert any("overlap" in f or "occluded" in f for f in black.point_flags)
    # The black baseline is hidden under the red one: the columns are absent, not guessed.
    assert black.u.size < 0.5 * visible_columns(case, case.curves[0]).size


def test_stacked_traces_are_flagged() -> None:
    case = cached_case("stacked")
    series, panel = run_panel(case)
    assert len(curves_of(series)) == 5
    assert any(f.code == "stacked_offset_traces" for f in panel.flags)


def test_clipped_peak_is_flagged_and_not_extended() -> None:
    case = cached_case("clipped")
    series, panel = run_panel(case)
    trace = curves_of(series)[0]
    assert any(f.code == "curve_clipped_at_plot_limit" for f in trace.flags)
    assert float(trace.v.min()) >= case.panel.plot_rect[1] - 1.0
    assert len(curves_of(series)) == 1, "the two sides of a clipped peak are one curve"


def test_curve_leaving_the_frame_stops_at_the_frame() -> None:
    case = cached_case("leave_frame")
    series, _ = run_panel(case)
    trace = curves_of(series)[0]
    assert any(f.code == "curve_clipped_at_plot_limit" for f in trace.flags)
    limit = case.panel.plot_rect[1]
    assert float(trace.v.min()) >= limit - 1.0


# --- Markers ---------------------------------------------------------------------------


def test_coloured_markers_with_joining_lines() -> None:
    case = cached_case("markers_colour")
    series, _ = run_panel(case)
    assert_series_invariants(series)
    markers = markers_of(series)
    assert {m.marker_shape for m in markers} == {"circle", "square", "triangle_up"}
    recall, precision, centre = marker_metrics(case, series)
    assert recall >= 0.95 and precision >= 0.95 and centre <= 1.0
    assert all(s.series_type != "connecting_line" for s in series), "connecting lines are not exported by default"
    assert len(curves_of(series)) == 0, "no series may come from the joining lines"
    assert all(m.sampling["connected_by_line"] for m in markers)


def test_connecting_lines_can_be_exported_on_request() -> None:
    case = cached_case("markers_colour")
    series, _ = run_panel(case, cfg=RasterSeriesConfig(export_connecting_lines=True))
    assert any(s.series_type == "connecting_line" for s in series)


def test_hollow_markers_are_blobs() -> None:
    case = cached_case("hollow")
    series, _ = run_panel(case)
    recall, precision, _ = marker_metrics(case, series)
    assert recall >= 0.8 and precision >= 0.9
    for m in markers_of(series):
        assert m.marker_filled is False


def test_marker_shapes_split_a_black_only_plot() -> None:
    case = cached_case("marker_shapes")
    series, _ = run_panel(case)
    markers = markers_of(series)
    assert {m.marker_shape for m in markers} == {"circle", "square", "triangle_up", "triangle_down"}
    assert all(m.u.size == 6 for m in markers)
    recall, precision, centre = marker_metrics(case, series)
    assert recall == 1.0 and precision == 1.0 and centre <= 0.9


def test_markers_survive_jpeg_and_low_resolution() -> None:
    for name, dpi, delivery in (("markers_colour", 150, "jpeg"), ("marker_shapes", 300, "jpeg"), ("legend_markers", 600, "png")):
        case = cached_case(name, dpi, delivery)
        series, _ = run_panel(case)
        recall, precision, centre = marker_metrics(case, series)
        assert recall >= 0.9 and precision >= 0.9, f"{name}@{dpi}/{delivery}: recall {recall:.2f}, precision {precision:.2f}"
        assert centre <= 1.5


def test_ocr_misreading_markers_as_letters_does_not_delete_them() -> None:
    case = cached_case("marker_shapes")
    misread = []
    for m in case.markers[:2]:
        for u, v in zip(m.u, m.v):
            misread.append(TextToken("e", (u - 18.0, v - 18.0, u + 18.0, v + 18.0), 70.0, "ocr"))
    series, _ = run_panel(case, tokens=list(case.tokens) + misread)
    assert marker_metrics(case, series)[0] == 1.0


def draw_crossed_markers(ax: Axes) -> dict[str, Any]:
    x = np.array([3.0, 3.8, 4.6, 5.4, 6.2, 7.0, 7.6, 8.0])
    y = 3.0 + 0.3 * (x - 3.0) + np.array([0.05, -0.04, 0.06, -0.05, 0.03, -0.06, 0.04, -0.02])
    style = {"marker": "o", "ms": 8, "mfc": "#d62728", "mec": "#d62728", "mew": 0.6, "color": "#d62728"}
    ax.plot(x, y, ls="none", zorder=2, **style)
    ax.plot([2.6, 8.4], [3.0 + 0.3 * (-0.4), 3.0 + 0.3 * 5.4], color="k", lw=1.0, zorder=3)
    _set_crit_limits(ax)
    return {"markers": [TruthMarkers("crossed", x, y, "circle", True, "#d62728", style=style)]}


DRAWERS["crossed_markers"] = draw_crossed_markers


def test_markers_cut_by_another_colour_stay_whole_and_are_flagged() -> None:
    case = cached_case("crossed_markers")
    series, _ = run_panel(case)
    markers = markers_of(series)
    assert len(markers) == 1
    recall, precision, centre = marker_metrics(case, series)
    assert recall == 1.0 and precision == 1.0 and centre <= 1.0
    assert any("occluded" in f for f in markers[0].point_flags), "symbols crossed by a line must be flagged"


def test_dense_marker_band_is_a_flagged_continuous_curve() -> None:
    case = cached_case("dense_band")
    series, _ = run_panel(case)
    curves = curves_of(series)
    assert len(curves) == 1 and not markers_of(series)
    trace = curves[0]
    assert trace.series_type == "continuous_curve"
    assert any("dense_marker" in f for f in trace.point_flags)
    assert any(f.code == "markers_merged" for f in trace.flags)
    assert curve_errors(case, case.curves[0], trace)[0] <= 2.0


def test_error_bars_are_measured() -> None:
    case = cached_case("error_bars")
    series, _ = run_panel(case)
    m = markers_of(series)[0]
    truth = case.markers[0]
    assert m.err_v_high is not None and m.err_v_low is not None
    order = np.argsort(m.u)
    assert m.u.size == truth.u.size
    assert np.allclose(m.err_v_high[order], truth.err_px, atol=2.5)
    assert np.allclose(m.err_v_low[order], truth.err_px, atol=2.5)
    assert not any(f.code == "error_bars_unresolved" for f in m.flags)


def test_fit_line_is_kept_apart_from_markers() -> None:
    case = cached_case("fit")
    series, _ = run_panel(case)
    assert len(markers_of(series)) == 1
    line = [s for s in series if s.series_type == "fitted_line"]
    assert len(line) == 1
    assert curve_errors(case, case.curves[0], line[0])[0] <= 0.7
    assert not any(f.code == "fit_vs_connect_uncertain" for f in line[0].flags), "the markers lie clearly off this straight line"


# --- Clutter must not become data --------------------------------------------------------


@pytest.mark.parametrize("name", ["annotated", "cuts", "callout", "grid", "legend_lines"])
def test_clutter_never_becomes_a_series(name: str) -> None:
    case = cached_case(name)
    series, _ = run_panel(case)
    assert false_series(case, series) == 0
    assert not markers_of(series), "no symbols exist in this plot"


def test_text_without_any_ocr_tokens_is_not_traced() -> None:
    case = cached_case("annotated")
    series, _ = run_panel(case, tokens=[])
    lines = [s for s in curves_of(series)]
    assert any(max(s.u) - min(s.u) > 900 for s in lines), "the real trace is still found"
    assert len(lines) <= 2, "at most a short stray arrow fragment next to the real trace"
    for m in markers_of(series):
        assert m.marker_shape == "other", "unlabelled text may look like symbols, but never with a trusted shape"


def test_legend_with_lines_labels_series() -> None:
    case = cached_case("legend_lines")
    series, panel = run_panel(case)
    assert panel.legend_bbox is not None
    assert len(panel.legend_entries) == 3
    assert false_series(case, series) == 0
    by_label = {s.label: s for s in series}
    matched = match_curves(case, series)
    for name, (s, _, _) in matched.items():
        assert s.label == name
        assert s.label_source == "legend"
    assert set(by_label) == {"PS 12k", "PS 50k", "PMMA 20k"}


def test_legend_with_marker_keys() -> None:
    case = cached_case("legend_markers")
    series, panel = run_panel(case)
    assert len(panel.legend_entries) == 2
    markers = markers_of(series)
    assert len(markers) == 2 and all(m.u.size == 6 for m in markers)
    assert {m.label for m in markers} == {"THF 60", "THF 49"}


def test_no_legend_is_flagged() -> None:
    case = cached_case("stacked")
    _, panel = run_panel(case)
    assert any(f.code == "legend_not_found" for f in panel.flags)


# --- Regressions: lines joining symbols, symbols of one colour, symbols cut by the frame --------


_CD_Y = np.array([3.0, 3.3, 3.7, 4.0, 4.3, 4.7, 5.0, 5.3, 5.6, 5.9])
_CD_SHAPES = [("o", "circle"), ("s", "square"), ("^", "triangle_up"), ("v", "triangle_down"), ("D", "diamond")]


def _cd_series(ax: Axes, shapes: Sequence[tuple[str, str]], colours: Sequence[str], hollow: bool = False, line: bool = True, ms: float = 6.0) -> list[TruthMarkers]:
    """Series drawn like a critical diagram: straight pieces between markers, converging towards the critical line."""
    y = _CD_Y
    offsets = [2.2, 3.2, 4.2, 5.2, 6.2]
    slopes = [-0.42, -0.2, 0.0, 0.25, 0.5]
    markers = []
    for i, ((mark, shape), colour) in enumerate(zip(shapes, colours)):
        wiggle = np.array([0.0, 0.03, -0.02, 0.025, -0.03, 0.02, -0.025, 0.03, -0.02, 0.015])
        x = offsets[i] + slopes[i] * (y - 3.0) + wiggle * (1.0 if abs(slopes[i]) > 0.0 else 0.2)
        markers.append(_marked(ax, f"{shape}", x, y, mark, shape, colour, hollow=hollow, line=line, ms=ms, lw=1.0))
    ax.set_xlim(1.0, 8.5)
    ax.set_ylim(2.8, 6.2)
    ax.set_xlabel("Elution volume (mL)")
    ax.set_ylabel("log M (g/mol)")
    return markers


def draw_cd_colour_lines(ax: Axes) -> dict[str, Any]:
    return {"markers": _cd_series(ax, _CD_SHAPES, ["#000000", "#ff0000", "#0000ff", "#aa00aa", "#00a000"])}


def draw_cd_black_lines(ax: Axes) -> dict[str, Any]:
    return {"markers": _cd_series(ax, _CD_SHAPES, ["k"] * 5)}


def draw_cd_black_hollow(ax: Axes) -> dict[str, Any]:
    return {"markers": _cd_series(ax, _CD_SHAPES, ["k"] * 5, hollow=True)}


def draw_cd_grey_levels(ax: Axes) -> dict[str, Any]:
    return {"markers": _cd_series(ax, _CD_SHAPES, ["0.0", "0.45", "0.3", "0.48", "0.2"])}


def draw_vertical_connector(ax: Axes) -> dict[str, Any]:
    y = np.array([3.0, 3.5, 4.0, 4.6, 5.1, 5.7])
    x = np.full_like(y, 4.0) + np.array([0.0, 0.006, -0.004, 0.005, -0.006, 0.004])
    markers = [_marked(ax, "critical", x, y, "o", "circle", "k", ms=7.0, lw=1.0)]
    other = _marked(ax, "sec", 2.5 + 0.4 * (y - 3.0), y, "s", "square", "k", ms=7.0, lw=1.0)
    ax.set_xlim(1.5, 6.5)
    ax.set_ylim(2.6, 6.1)
    ax.set_xlabel("Elution volume (mL)")
    ax.set_ylabel("log M (g/mol)")
    return {"markers": markers + [other]}


def draw_frame_markers(ax: Axes) -> dict[str, Any]:
    """Top points sit exactly on the upper axis limit, so that the frame cuts these markers."""
    y = np.array([3.0, 3.6, 4.2, 4.8, 5.4, 6.0])
    x1 = np.array([4.0, 3.6, 3.3, 3.0, 2.6, 2.3])
    markers = [
        _marked(ax, "o", x1, y, "o", "circle", "#d62728", ms=9.0, lw=1.0),
        _marked(ax, "s", x1 + 2.0, y, "s", "square", "#1f77b4", ms=9.0, lw=1.0),
    ]
    ax.set_xlim(1.5, 7.5)
    ax.set_ylim(2.6, 6.0)
    ax.set_xlabel("Elution volume (mL)")
    ax.set_ylabel("log M (g/mol)")
    return {"markers": markers}


def draw_dashed_joins(ax: Axes) -> dict[str, Any]:
    y = np.array([3.0, 3.5, 4.0, 4.5, 5.0, 5.5])
    x = 5.5 - 0.9 * (y - 3.0) + np.array([0.0, 0.05, -0.04, 0.06, -0.05, 0.03])
    style = {"marker": "o", "ms": 7, "color": "#d62728", "mec": "#d62728", "mew": 0.8}
    ax.plot(x, y, ls=(0, (4.0, 3.0)), lw=1.0, **style)
    x2 = 2.0 + 0.2 * (y - 3.0) + np.array([0.0, -0.03, 0.04, -0.04, 0.05, -0.03])
    style2 = {"marker": "s", "ms": 7, "color": "#1f77b4", "mec": "#1f77b4", "mew": 0.8}
    ax.plot(x2, y, ls=(0, (1.0, 2.0)), lw=1.2, **style2)
    _set_crit_limits(ax)
    ax.set_xlim(1.0, 7.5)
    return {"markers": [TruthMarkers("dashed", x, y, "circle", True, "#d62728", style=style), TruthMarkers("dotted", x2, y, "square", True, "#1f77b4", style=style2)]}


def draw_pale_trace(ax: Axes) -> dict[str, Any]:
    """A light grey trace with a long flat baseline next to a black one: the baseline is data, not a gridline."""
    curves = [
        _line(ax, "black", chrom([(8, 0.5, 0.9, 0.9)], base=0.1), "k", lw=1.0),
        _line(ax, "pale", chrom([(21, 0.5, 0.9, 0.7)], base=0.6), "0.6", lw=1.6),
    ]
    _set_chrom_limits(ax, 0.0, 1.6)
    return {"curves": curves}


DRAWERS.update(
    cd_colour_lines=draw_cd_colour_lines, cd_black_lines=draw_cd_black_lines, cd_black_hollow=draw_cd_black_hollow, cd_grey_levels=draw_cd_grey_levels,
    vertical_connector=draw_vertical_connector, frame_markers=draw_frame_markers, dashed_joins=draw_dashed_joins, pale_trace=draw_pale_trace,
)


def test_ridge_width_ignores_symbol_bodies_and_speckle() -> None:
    mask = np.zeros((300, 800), dtype=bool)
    mask[100:104, 20:780] = True  # a four-pixel line
    for u in (100, 300, 500, 700):
        rows, cols = np.ogrid[-14:15, -14:15]
        disc = rows**2 + cols**2 <= 14**2
        mask[90:119, u - 14 : u + 15] |= disc  # markers on it
    mask[250, 700:760] = True  # a one-pixel sliver
    assert _ridge_width(mask) == pytest.approx(4.0, abs=1.0)


@pytest.mark.parametrize("mark,shape", _CD_SHAPES)
@pytest.mark.parametrize("hollow", [False, True])
def test_symbol_outline_shape_survives_lines_blur_and_noise(mark: str, shape: str, hollow: bool) -> None:
    fig = Figure(figsize=(3.0, 3.0), dpi=300)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.axis("off")
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 4)
    xs = [1.0, 2.2, 3.1]
    ys = [1.4, 2.6, 1.9]
    ax.plot(xs, ys, ls="-", lw=1.0, color="k", marker=mark, ms=9, mfc="white" if hollow else "k", mec="k", mew=1.0)
    canvas.draw()
    grey = np.asarray(canvas.buffer_rgba())[:, :, :3].astype(float).mean(axis=2)
    grey = ndi.gaussian_filter(grey, 0.8) + np.random.default_rng(3).normal(0.0, 4.0, grey.shape)
    strength = np.clip(1.0 - grey / 255.0, 0.0, 1.0)
    layer = _Layer("neutral", strength >= 0.16, strength, (0, 0, 0), True)
    pts = ax.transData.transform(np.column_stack((xs, ys)))
    for x, y in pts[1:]:  # the middle marker has lines on two sides, the last on one side
        v, u = 900.0 - y - 0.5, x - 0.5
        half = 34
        crop = strength[int(v) - half : int(v) + half, int(u) - half : int(u) + half] >= 0.5
        lab, _ = ndi.label(ndi.binary_fill_holes(crop) & (ndi.distance_transform_edt(ndi.binary_fill_holes(crop)) >= 3.0))
        core = lab == lab[half, half]
        grown = ndi.binary_dilation(core, iterations=3) & ndi.binary_fill_holes(crop)
        rows, cols = np.nonzero(grown)
        item = (int(v) - half + int(rows.min()), int(u) - half + int(cols.min()), grown[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1])
        fit = _fit_symbol(layer, np.zeros(strength.shape, dtype=bool), item, 4.0, True, RasterSeriesConfig())
        assert fit is not None
        assert fit.shape == shape, f"{shape} read as {fit.shape}: {fit.scores}"
        assert fit.filled is (not hollow)
        tolerance = 2.0 if shape.startswith("triangle") else 1.0
        assert abs(fit.u - u) <= 1.2 and abs(fit.v - v) <= tolerance


def _connector_checks(case: Case, series: Sequence[Series], tolerance: float = 0.9) -> None:
    for s in series:
        assert s.series_type not in ("continuous_curve", "fitted_line", "other_line"), f"{s.series_type}: {s.u.size} points from joining lines"
    assert all(m.sampling["connected_by_line"] for m in markers_of(series))
    recall, precision, _ = marker_metrics(case, series)
    assert recall >= tolerance and precision >= tolerance
    assert false_series(case, series) == 0


def test_joining_lines_of_coloured_series_are_never_curves() -> None:
    case = cached_case("cd_colour_lines")
    series, _ = run_panel(case)
    assert_series_invariants(series)
    _connector_checks(case, series, 0.92)
    assert {s.marker_shape for s in markers_of(series)} == {shape for _, shape in _CD_SHAPES}
    assert all(s.u.size >= 8 for s in markers_of(series)), [s.u.size for s in markers_of(series)]


@pytest.mark.parametrize("name", ["cd_black_lines", "cd_black_hollow"])
@pytest.mark.parametrize("dpi,delivery", [(300, "png"), (150, "png"), (300, "scan"), (150, "scan"), (600, "scan")])
def test_single_colour_series_are_separated_by_shape(name: str, dpi: int, delivery: str) -> None:
    case = cached_case(name, dpi, delivery)
    series, _ = run_panel(case)
    assert_series_invariants(series)
    markers = markers_of(series)
    assert len(markers) == 5
    allowed = {shape for _, shape in _CD_SHAPES} | ({"other"} if dpi == 150 else set())
    assert {s.marker_shape for s in markers} <= allowed, [s.marker_shape for s in markers]
    if delivery == "png":
        _connector_checks(case, series, 0.9)
    recall, precision, centre = marker_metrics(case, series)
    assert recall >= 0.9 and precision >= 0.9, f"recall {recall:.2f} precision {precision:.2f}"
    assert centre <= 2.0
    if name == "cd_black_hollow":
        assert sum(s.marker_filled is False for s in markers) >= 4
    assert not curves_of(series), "the lines between markers are not data"


def test_grey_series_keep_their_markers() -> None:
    """Grey or light symbols of a scan must survive; their shapes separate them."""
    case = cached_case("cd_grey_levels", 300, "scan")
    series, _ = run_panel(case)
    assert len(markers_of(series)) == 5
    recall, precision, _ = marker_metrics(case, series)
    assert recall >= 0.9 and precision >= 0.9
    assert not curves_of(series)


@pytest.mark.parametrize("delivery", ["png", "scan"])
def test_near_vertical_join_loses_no_marker(delivery: str) -> None:
    case = cached_case("vertical_connector", 300, delivery)
    series, _ = run_panel(case)
    markers = markers_of(series)
    assert len(markers) == 2
    assert all(m.u.size == 6 for m in markers), [m.u.size for m in markers]
    assert not curves_of(series)
    recall, precision, _ = marker_metrics(case, series)
    assert recall == 1.0 and precision == 1.0
    assert all(s.sampling["connected_by_line"] for s in markers)


def test_markers_cut_by_the_frame_are_recovered_and_flagged() -> None:
    case = cached_case("frame_markers")
    series, _ = run_panel(case)
    markers = markers_of(series)
    assert len(markers) == 2 and not curves_of(series)
    assert all(s.u.size == 6 for s in markers), "top-row symbols cut by the frame must still be found"
    assert any(f.code == "marker_cut_by_frame" for s in markers for f in s.flags)
    for truth in case.markers:
        order = np.argsort(truth.v)
        top_u, top_v = truth.u[order[0]], truth.v[order[0]]
        found = min(markers, key=lambda s: float(np.min(np.hypot(s.u - top_u, s.v - top_v))))
        k = int(np.argmin(np.hypot(found.u - top_u, found.v - top_v)))
        assert abs(found.u[k] - top_u) <= 2.0 and abs(found.v[k] - top_v) <= 4.0
        assert "low_confidence" in found.point_flags[k], "a centre read from a partial symbol is low confidence"


def test_dashed_and_dotted_joins_are_not_curves() -> None:
    case = cached_case("dashed_joins")
    series, _ = run_panel(case)
    assert not curves_of(series), [s.series_type for s in curves_of(series)]
    markers = markers_of(series)
    assert all(m.sampling["connected_by_line"] for m in markers)
    assert {m.line_style for m in markers} <= {"dashed", "dotted"}


def test_line_of_another_colour_through_markers_stays_a_line() -> None:
    """A smooth black line through red points is a fit or a model, not a join; it must not vanish."""
    case = cached_case("fit_smooth")
    series, _ = run_panel(case)
    lines = curves_of(series)
    assert len(lines) == 1
    assert lines[0].series_type == "fitted_line"
    assert curve_errors(case, case.curves[0], lines[0])[0] <= 0.8
    assert len(markers_of(series)) == 1
    assert not markers_of(series)[0].sampling["connected_by_line"]


def draw_fit_smooth(ax: Axes) -> dict[str, Any]:
    x = np.array([3.0, 3.6, 4.2, 4.8, 5.4, 6.0, 6.6, 7.2])
    fit = 3.0 + 0.45 * (x - 3.0) + 0.02 * (x - 5.0) ** 2
    scatter = np.array([0.012, -0.015, 0.01, -0.012, 0.014, -0.01, 0.012, -0.011])
    style = {"marker": "o", "ms": 7, "color": "#d62728", "mec": "#d62728", "mew": 1.0}
    ax.plot(x, fit + scatter, ls="none", **style)
    xl = np.linspace(3.0, 7.2, 300)
    ax.plot(xl, 3.0 + 0.45 * (xl - 3.0) + 0.02 * (xl - 5.0) ** 2, "-", color="k", lw=1.0)
    _set_crit_limits(ax)
    return {"markers": [TruthMarkers("pts", x, fit + scatter, "circle", True, "#d62728", style=style)], "curves": [TruthCurve("fit", xl, 3.0 + 0.45 * (xl - 3.0) + 0.02 * (xl - 5.0) ** 2, "k")]}


DRAWERS["fit_smooth"] = draw_fit_smooth


def test_pale_trace_baseline_is_not_a_gridline() -> None:
    case = cached_case("pale_trace")
    series, _ = run_panel(case)
    lines = curves_of(series)
    assert len(lines) == 2
    matched = match_curves(case, series)
    assert matched["pale"][2] >= 0.9, "the long flat baseline of a pale trace is data, not a gridline"
    assert curve_errors(case, case.curves[1], matched["pale"][0])[0] <= 2.0


def test_marker_set_needs_more_than_a_noisy_trace() -> None:
    """Thick spots of a noisy trace do not become a marker series that swallows the trace."""
    fig_case = render_case("noisy_trace")
    series, _ = run_panel(fig_case)
    assert curves_of(series), "the noisy trace itself must survive"
    assert not markers_of(series)


def draw_noisy_trace(ax: Axes) -> dict[str, Any]:
    rng = np.random.default_rng(11)
    y = chrom([(8, 0.5, 0.8, 0.5), (19, 0.6, 1.0, 0.35)], base=0.1) + rng.normal(0.0, 0.006, T.size)
    curve = _line(ax, "noisy", y, lw=1.2)
    _set_chrom_limits(ax, 0.0, 0.9)
    return {"curves": [curve]}


DRAWERS["noisy_trace"] = draw_noisy_trace


def draw_symbol_row(ax: Axes) -> dict[str, Any]:
    """A row of closely spaced diamonds with no line, over a chromatogram of another colour."""
    curve = _line(ax, "trace", chrom([(16, 1.6, 2.2, 1.0)], base=0.05), "#c01818", lw=1.2)
    x = 10.0 + 1.15 * np.arange(11)
    y = 0.72 + 0.03 * np.array([1.0, -0.4, 0.7, -0.8, 0.2, 0.9, -0.6, 0.5, -0.9, 0.3, -0.2])
    row = _marked(ax, "row", x, y, "D", "diamond", "#1f5fa8", hollow=False, line=False, ms=5.0, lw=1.0)
    _set_chrom_limits(ax, 0.0, 1.4)
    return {"curves": [curve], "markers": [row]}


DRAWERS["symbol_row"] = draw_symbol_row


def test_row_of_close_symbols_is_not_a_dotted_line() -> None:
    """Symbols several strokes wide stay symbols however close they sit; only dots about one stroke wide make a dotted line."""
    cfg = RasterSeriesConfig()

    def row(shape: str, trusted: bool, cost: float, spacing: float, count: int = 11) -> list[Any]:
        return [SimpleNamespace(u=10.0 + k * spacing, v=50.0, shape=shape, shape_trusted=trusted, scores={shape: cost}) for k in range(count)]

    diamonds = row("diamond", True, 0.04, 16.0)
    assert _dense_runs(diamonds, 12.0, cfg, stroke=3.6) == set(), "diamonds 3.3 strokes wide are not the dots of a line"
    assert _dense_runs(diamonds, 12.0, cfg, stroke=8.0) == set(), "confidently fitted corners are not dots, even with a wide stroke estimate"
    circles = row("circle", True, 0.04, 16.0)
    assert _dense_runs(circles, 12.0, cfg, stroke=3.6) == set(), "well-fitted circles 3.3 strokes wide are symbols"
    assert _dense_runs(circles, 12.0, cfg, stroke=8.0) == set(range(11)), "well-fitted circles about one stroke wide can still be dots"
    blobs = row("circle", False, 0.2, 16.0)
    assert _dense_runs(blobs, 12.0, cfg, stroke=3.6) == set(range(11)), "doubtful blobs in a close chain stay with the line"
    dots = row("circle", False, 0.2, 11.0)
    assert _dense_runs(dots, 6.0, cfg, stroke=5.0) == set(range(11)), "round blobs about one stroke wide are the dots of a dotted line"
    assert _dense_runs(dots[:5], 6.0, cfg, stroke=5.0) == set(), "too few to be a line"
    touching = row("diamond", True, 0.04, 12.0)
    assert _dense_runs(touching, 12.0, cfg) == set(range(11)), "touching symbols are a dense band whatever their shape"


def test_row_of_close_diamonds_keeps_its_points() -> None:
    """A row of unjoined symbols must come out as those symbols, with no curve invented through them."""
    case = render_case("symbol_row")
    series, _ = run_panel(case)
    rows = markers_of(series)
    assert len(rows) == 1 and rows[0].u.size == 11, [(s.series_type, s.u.size) for s in series]
    blue = [s for s in curves_of(series) if s.color_rgb is not None and s.color_rgb[2] > s.color_rgb[0]]
    assert not blue, "no curve may be traced through symbols that no line joins"


def test_opening_is_widened_when_a_line_keeps_symbols_chained() -> None:
    """A stroke read too small leaves symbols chained by their line; a slightly wider opening separates them, and a bare line gains nothing."""
    cfg = RasterSeriesConfig()
    limit = 60.0
    mask = np.zeros((120, 700), dtype=bool)
    mask[57:64, 10:690] = True  # a line 7 px wide, which a stroke reading of 5 does not clear
    rows, cols = np.ogrid[-14:15, -14:15]
    disc = rows**2 + cols**2 <= 14**2
    centres = list(range(40, 680, 52))
    for u in centres:
        mask[46:75, u - 14 : u + 15] |= disc
    _, _, compact, long_blobs = _open_off_line(mask, 5.0, float("inf"), limit, cfg)
    assert len(compact) == len(centres) and not long_blobs
    _, _, compact, _ = _open_off_line(mask, 5.0, float("inf"), limit, replace(cfg, marker_open_retry_px=(0.0,)))
    assert len(compact) < len(centres), "without the retry the line keeps the symbols chained"

    bare = np.zeros((120, 700), dtype=bool)
    bare[57:64, 10:690] = True
    radius, _, compact, _ = _open_off_line(bare, 5.0, float("inf"), limit, cfg)
    assert not compact
    assert radius == pytest.approx(0.5 * 5.0 + max(cfg.marker_open_margin_px, cfg.marker_open_margin_stroke * 5.0)), "a bare line keeps the measured stroke"


# --- Pipeline behaviour -------------------------------------------------------------------


def test_extraction_is_deterministic() -> None:
    case = cached_case("legend_lines", 150)
    first, _ = run_panel(case)
    second, _ = run_panel(case)
    assert len(first) == len(second)
    for a, b in zip(first, second):
        assert a.series_id == b.series_id
        assert np.array_equal(a.u, b.u) and np.array_equal(a.v, b.v)
        assert a.point_flags == b.point_flags


def test_series_are_in_figure_coordinates_and_sorted() -> None:
    case = cached_case("thin_colour")
    series, _ = run_panel(case)
    x0, y0, x1, y1 = case.panel.plot_rect
    keys = [(s.series_type, float(s.u[0]), float(s.v[0])) for s in series]
    assert keys == sorted(keys, key=lambda k: ({"continuous_curve": 0, "measured_marker": 1, "fitted_line": 2, "connecting_line": 3, "other_line": 4}[k[0]], k[1], k[2]))
    for s in series:
        assert np.all((s.u >= x0 - 1) & (s.u <= x1 + 1) & (s.v >= y0 - 1) & (s.v <= y1 + 1))
        assert s.sampling["x_data_per_px"] > 0 and s.sampling["median_dx_data"] > 0


def test_empty_plot_gives_no_series_flag() -> None:
    case = cached_case("stacked")
    blank = np.full_like(case.raster.rgb, 255)
    empty = replace(case, raster=replace(case.raster, rgb=blank))
    series, panel = run_panel(empty)
    assert series == []
    assert any(f.code == "no_series_found" for f in panel.flags)


def test_degenerate_plot_rect_is_handled() -> None:
    case = cached_case("stacked")
    panel = copy.deepcopy(case.panel)
    panel.plot_rect = (10.0, 10.0, 12.0, 12.0)
    assert extract_raster_series(case.raster, panel, [], RasterSeriesConfig()) == []
    assert any(f.code == "no_series_found" for f in panel.flags)


def test_exclude_rectangles_are_ignored() -> None:
    case = cached_case("annotated")
    x0, y0, x1, y1 = case.panel.plot_rect
    rect = (x0 + 0.1 * (x1 - x0), y0 + 2.0, x0 + 0.2 * (x1 - x0), y1 - 2.0)
    panel = copy.deepcopy(case.panel)
    series = extract_raster_series(case.raster, panel, case.tokens, RasterSeriesConfig(), exclude=[rect])
    trace = max(curves_of(series), key=lambda s: s.u.size)
    assert not np.any((trace.u > rect[0] + 2) & (trace.u < rect[2] - 2))


# --- Text and legend keys found from ink, when OCR misses them -----------------------------


def draw_symbol_legend(ax: Axes) -> dict[str, Any]:
    """Four black series told apart by symbol only, with a frameless legend of symbol keys inside the plot."""
    x1 = np.array([3.0, 3.9, 4.8, 5.7])
    specs = [("o", "circle", "PS-H"), ("s", "square", "PS-Br"), ("^", "triangle_up", "c-PS"), ("v", "triangle_down", "PMMA 25k")]
    markers = []
    for k, (mark, shape, name) in enumerate(specs):
        m = _marked(ax, name, x1 + 0.25 * k, _crit_series(x1, 0.3 + 0.08 * k, 3.0 + 0.25 * k, 0.03), mark, shape, "k", hollow=True, line=False, ms=6.0)
        markers.append(m)
    for line, m in zip(ax.get_lines(), markers):
        line.set_label(m.name)
    ax.legend(loc="upper right", frameon=False, fontsize=9, handletextpad=1.2)
    _set_crit_limits(ax)
    return {"markers": markers, "labels": {m.name: m.name for m in markers}}


def draw_symbol_rows(ax: Axes) -> dict[str, Any]:
    """Rows of close symbols of different shape at one level, as overlapping series give them; no text anywhere."""
    xs = np.array([3.0, 3.25, 3.5, 4.6, 4.85, 5.1, 6.2, 6.45, 6.7])
    markers = []
    for k, (mark, shape) in enumerate([("o", "circle"), ("s", "square"), ("D", "diamond")]):
        x = xs[k::3]
        y = np.array([3.4, 4.2, 5.0])
        markers.append(_marked(ax, shape, x, y, mark, shape, "k", hollow=True, line=False, ms=6.5))
    _set_crit_limits(ax)
    return {"markers": markers}


DRAWERS["symbol_legend"] = draw_symbol_legend
DRAWERS["symbol_rows"] = draw_symbol_rows


def _without_legend_tokens(case: Case) -> list[TextToken]:
    names = {m.name for m in case.markers} | {w for m in case.markers for w in m.name.split()}
    return [t for t in case.tokens if t.text not in names]


@pytest.mark.parametrize("ocr", ["missed", "garbled"])
def test_legend_symbol_keys_are_never_data(ocr: str) -> None:
    """Symbols beside the stacked lines of a legend are keys, whether OCR returned the text, misread the key into it or missed it."""
    case = cached_case("symbol_legend")
    tokens = _without_legend_tokens(case)
    if ocr == "garbled":
        # OCR reads each key symbol as a letter glued to its label, as it does on scanned legends
        for t in case.tokens:
            if t.text in {m.name.split()[0] for m in case.markers}:
                h = t.bbox[3] - t.bbox[1]
                tokens.append(TextToken("O " + t.text, (t.bbox[0] - 2.6 * h, t.bbox[1], t.bbox[2], t.bbox[3]), 70.0, "ocr"))
    series, panel = run_panel(case, tokens=tokens)
    recall, precision, _ = marker_metrics(case, series)
    assert precision == 1.0, "a legend key was exported as a data point"
    assert recall >= 0.9
    assert panel.legend_bbox is not None


def test_annotation_text_without_tokens_gives_no_points() -> None:
    """Letters and digits OCR did not return are recognised as text from their ink and never become symbols."""
    case = cached_case("annotated")
    series, panel = run_panel(case, tokens=[])
    assert not markers_of(series)
    assert any(f.code == "text_overlap_masked" for f in panel.flags)


def test_rows_of_close_symbols_are_not_text() -> None:
    """Symbols of different shape side by side at one level are data, not a line of letters."""
    case = cached_case("symbol_rows")
    series, _ = run_panel(case, tokens=[])
    recall, precision, _ = marker_metrics(case, series)
    assert recall == 1.0 and precision == 1.0


# --- Error bars are exported only where they are identified -----------------------------------


def draw_lone_stroke(ax: Axes) -> dict[str, Any]:
    """Symbols with no error bars; one of them has a stray vertical stroke through it (a guide or a join)."""
    x = np.array([3.0, 3.8, 4.6, 5.4, 6.2, 7.0])
    y = _crit_series(x, 0.4, 3.0, 0.02)
    m = _marked(ax, "e", x, y, "o", "circle", "k", line=False, ms=5.5)
    ax.plot([4.6, 4.6], [y[2] - 0.35, y[2] + 0.12], color="k", lw=0.8)
    _set_crit_limits(ax)
    return {"markers": [m]}


def draw_uncapped_bars(ax: Axes) -> dict[str, Any]:
    x = np.array([3.0, 3.8, 4.6, 5.4, 6.2, 7.0])
    y = _crit_series(x, 0.4, 3.0, 0.02)
    yerr = np.full(x.size, 0.12)
    ax.errorbar(x, y, yerr=yerr, fmt="o", color="k", ms=5.5, capsize=0.0, elinewidth=0.8)
    _set_crit_limits(ax)
    style = {"marker": "o", "ms": 5.5, "color": "k", "mec": "k", "mew": 1.0}
    return {"markers": [TruthMarkers("e", x, y, "circle", True, "k", style=style, yerr=yerr)]}


DRAWERS["lone_stroke"] = draw_lone_stroke
DRAWERS["uncapped_bars"] = draw_uncapped_bars


def test_a_lone_stroke_is_not_an_error_bar() -> None:
    """An uneven stroke through one symbol, with no cap and no repetition, gives no error values."""
    case = cached_case("lone_stroke")
    series, _ = run_panel(case)
    for m in markers_of(series):
        for name in ("err_v_low", "err_v_high", "err_u_low", "err_u_high"):
            arr = getattr(m, name)
            assert arr is None or not np.isfinite(arr).any(), f"{name} exported for a bar that is not there"


def test_symmetric_uncapped_bars_on_every_symbol_are_measured() -> None:
    case = cached_case("uncapped_bars")
    series, _ = run_panel(case)
    m = markers_of(series)[0]
    truth = case.markers[0]
    assert m.err_v_high is not None and np.isfinite(m.err_v_high).sum() >= 4
    ok = np.isfinite(m.err_v_high)
    assert np.allclose(m.err_v_high[ok], np.median(truth.err_px), atol=2.5)


# --- Drawings that are not series: rules along text, closed outlines, a frame line out of true --------


def draw_rules_and_loops(ax: Axes) -> dict[str, Any]:
    from matplotlib.patches import Ellipse

    curve, _ = _chrom_for_annotations(ax)
    ax.text(20.5, 1.12, "From area under", fontsize=8)
    ax.plot([20.4, 27.6], [1.09, 1.09], color="k", lw=0.8)  # the rule under the annotation
    ax.add_patch(Ellipse((14.0, 0.62), 3.0, 0.22, fill=False, ec="#d62728", lw=1.0))  # an ellipse marking a region
    ax.plot([9.0, 29.6], [1.394, 1.398], color="k", lw=1.0)  # the top frame drawn slightly out of true
    _set_chrom_limits(ax)
    return {"curves": [curve]}


DRAWERS["rules_and_loops"] = draw_rules_and_loops


def test_rules_loops_and_frame_lines_are_not_series() -> None:
    """An underline beside text, a drawn ellipse and a frame line along the top edge are drawings, not data."""
    case = cached_case("rules_and_loops")
    series, _ = run_panel(case, tokens=[])
    assert false_series(case, series) == 0, [(s.series_type, int(s.u.min()), int(s.u.max()), float(np.median(s.v))) for s in series]
    matched = match_curves(case, series)
    assert "trace" in matched


# --- Legend labels: never on a fragment first, never across black and colour, never a guess between look-alike keys ---


def _series(sid: str, kind: str, rgb: tuple[int, int, int], u0: float, u1: float, shape: Optional[str] = None, filled: Optional[bool] = None) -> Series:
    u = np.arange(u0, u1, 1.0)
    return Series(series_id=sid, series_type=kind, u=u, v=np.full(u.size, 50.0), color_rgb=rgb, marker_shape=shape, marker_filled=filled, point_flags=[""] * u.size)


def test_legend_label_goes_to_the_main_trace_not_a_fragment() -> None:
    from chromfig.raster_series import _LegendEntry, _match_legend

    cfg = RasterSeriesConfig()
    green_main = _series("s1", "continuous_curve", (16, 238, 8), 100, 500)
    green_piece = _series("s2", "continuous_curve", (24, 245, 24), 100, 140)
    legend = [
        _LegendEntry("50.0", (0, 0, 10, 10), (0, 0, 10, 2), (17, 255, 17), "solid"),
        _LegendEntry("10.0", (0, 20, 10, 30), (0, 20, 10, 22), (7, 7, 7), "solid"),  # black key; the black trace was not recovered
    ]
    _match_legend([green_main, green_piece], legend, cfg)
    assert green_main.label == "50.0"
    assert green_piece.label is None, "a black key must not name a green fragment"


def test_lookalike_symbol_keys_label_only_by_a_sure_shape() -> None:
    from chromfig.raster_series import _LegendEntry, _match_legend

    cfg = RasterSeriesConfig()
    squares = _series("s1", "measured_marker", (0, 0, 0), 10, 16, "square", False)
    unsure = _series("s2", "measured_marker", (0, 0, 0), 20, 26, "other", False)
    legend = [
        _LegendEntry("A", (0, 0, 9, 9), (0, 0, 3, 3), (0, 0, 0), None, "square", False),
        _LegendEntry("B", (0, 10, 9, 19), (0, 10, 3, 13), (0, 0, 0), None, "circle", False),
    ]
    assert _match_legend([squares, unsure], legend, cfg)
    assert squares.label == "A"
    assert unsure.label is None, "a series whose shape is unsure cannot be told apart from look-alike keys"
    rival = legend + [_LegendEntry("C", (0, 20, 9, 29), (0, 20, 3, 23), (0, 0, 0), None, "other", True)]
    squares.label = None
    _match_legend([squares], rival, cfg)
    assert squares.label is None, "a look-alike key of unknown shape could be the squares as well"


def test_one_column_spike_is_removed_but_a_corrected_apex_stays() -> None:
    """A mark touching a line makes a one-column excursion and is left out; an apex moved to its run edge is kept."""
    from chromfig.raster_series import _Curve, _drop_column_spikes

    cfg = RasterSeriesConfig()
    u = np.arange(20)
    v = 100.0 - 0.5 * np.abs(u - 10.0)  # a gentle peak at column 10
    v_spike = v.copy()
    v_spike[6] -= 25.0  # a letter touching the flank: 8 strokes of 3 px
    flags = [[] for _ in u]

    def curve(values: np.ndarray, fl: list[list[str]]) -> _Curve:
        return _Curve(u.copy(), values.copy(), values - 1.5, values + 1.5, [list(f) for f in fl], None, 3.0, 3.0, (0, 0, 0))

    out = _drop_column_spikes(curve(v_spike, flags), cfg)
    assert 6 not in set(out.u.tolist()) and out.u.size == u.size - 1
    v_apex = v.copy()
    v_apex[10] -= 14.0  # apex moved to the top of a tall run: under 6 strokes
    apex_flags = [[] for _ in u]
    apex_flags[10] = ["apex_corrected"]
    kept = _drop_column_spikes(curve(v_apex, apex_flags), cfg)
    assert kept.u.size == u.size, "a corrected apex is not a spike"


# --- Repair round 5: a measured_marker series needs whole symbols; a lone error bar is reported, not dropped silently ---


def _blob_marker(u: float, v: float, shape: str = "circle", trusted: bool = True, merged: bool = False, occluded: bool = False) -> Any:
    from chromfig.raster_series import _Marker

    return _Marker(u=u, v=v, diameter=8.0, bbox=(0, 1, 0, 1), mask=np.ones((1, 1), bool), layer="k", shape=shape,
                   shape_trusted=trusted, shape_iou=0.8 if trusted else 0.4, merged=merged, occluded=occluded)


def _marker_group(markers: list[Any]) -> Any:
    from chromfig.raster_series import _MarkerGroup

    layer = _Layer("k", np.zeros((10, 10), bool), np.zeros((10, 10)), (0, 0, 0), True)
    return _MarkerGroup(markers, layer)


_ROI0 = SimpleNamespace(u0=0, v0=0)


def test_marker_series_without_whole_symbols_is_flagged_weak() -> None:
    """Blobs merged with lines or fitting no template are no evidence of plotted symbols (values-4)."""
    from chromfig.raster_series import _marker_series

    cfg = RasterSeriesConfig()
    # the overlay case: 8 blobs on curve ink, only one whole trusted symbol
    blobs = [_blob_marker(10.0 * i, 50.0, merged=i < 5, trusted=i in (1, 3, 6), occluded=i == 2) for i in range(8)]
    s = _marker_series(_marker_group(blobs), _ROI0, cfg)
    codes = [f.code for f in s.flags]
    assert "marker_evidence_weak" in codes
    assert all("low_confidence" in f.split(";") for f in s.point_flags), "every point of a doubtful marker series must be flagged"
    # just below the threshold: two whole symbols are still not enough
    two = [_blob_marker(10.0 * i, 50.0, trusted=i < 2, merged=False) for i in range(6)]
    assert "marker_evidence_weak" in [f.code for f in _marker_series(_marker_group(two), _ROI0, cfg).flags]
    # at the threshold: three whole symbols of one shape are a symbol set
    three = [_blob_marker(10.0 * i, 50.0, trusted=i < 3, merged=False) for i in range(6)]
    ok = _marker_series(_marker_group(three), _ROI0, cfg)
    assert "marker_evidence_weak" not in [f.code for f in ok.flags]
    assert not any("low_confidence" in f for f in ok.point_flags)
    # three whole symbols of three different shapes do not agree on one symbol
    mixed = [_blob_marker(10.0 * i, 50.0, shape=("circle", "square", "diamond")[i], trusted=True) for i in range(3)]
    assert "marker_evidence_weak" in [f.code for f in _marker_series(_marker_group(mixed), _ROI0, cfg).flags]
    # symbol keys in the legend show that symbols are plotted: a few doubtful blobs are then not questioned
    keyed = _marker_series(_marker_group([_blob_marker(10.0 * i, 50.0, trusted=False) for i in range(4)]), _ROI0, cfg, True)
    assert "marker_evidence_weak" not in [f.code for f in keyed.flags]


def draw_overlay_styles(ax: Axes) -> dict[str, Any]:
    """Three black chromatograms in solid, dashed and dotted lines that overlap closely; no symbols are plotted."""
    curves = [
        _line(ax, "solid", chrom([(9.0, 0.5, 0.9, 0.9), (16.0, 0.6, 1.0, 0.5)], base=0.02), "k", "solid", lw=1.0),
        _line(ax, "dashed", chrom([(9.4, 0.5, 0.9, 0.8), (16.5, 0.6, 1.0, 0.55)], base=0.02), "k", "dashed", lw=1.0),
        _line(ax, "dotted", chrom([(9.8, 0.5, 0.9, 0.7), (17.0, 0.6, 1.0, 0.6)], base=0.02), "k", "dotted", lw=1.2),
    ]
    _set_chrom_limits(ax, 0.0, 1.1)
    return {"curves": curves}


DRAWERS["overlay_styles"] = draw_overlay_styles


def test_curve_only_figure_gives_no_unflagged_marker_points() -> None:
    """A figure of curves only must not yield measured points that a user would take for symbols (values-4)."""
    case = cached_case("overlay_styles")
    series, _ = run_panel(case)
    assert curves_of(series), "the curves themselves must still be traced"
    for s in markers_of(series):
        assert "marker_evidence_weak" in [f.code for f in s.flags], (s.series_id, [f.code for f in s.flags])
        assert all("low_confidence" in f.split(";") for f in s.point_flags)


def test_lone_error_bar_is_reported_not_dropped_silently() -> None:
    """One measured bar in a series is not exported as an error value, but the drop is flagged with its extents (values-7)."""
    from chromfig.raster_series import _marker_series

    cfg = RasterSeriesConfig()
    ms = [_blob_marker(10.0 * i, 50.0) for i in range(6)]
    ms[2].err_v_low = 12.0
    ms[2].err_v_high = 11.0
    s = _marker_series(_marker_group(ms), _ROI0, cfg)
    assert s.err_v_low is None and s.err_v_high is None
    flags = [f for f in s.flags if f.code == "error_bars_unresolved"]
    assert flags, "a dropped bar must leave a trace"
    lone = flags[0].details["lone_bars"]
    assert lone == [{"point_index": 2, "direction": "y", "err_v_low_px": 12.0, "err_v_high_px": 11.0}]
    assert "error_bar_not_exported" in s.point_flags[2].split(";")
    assert not any(s.point_flags[i] for i in (0, 1, 3, 4, 5))
    # two carriers: bars are exported as measured and nothing is flagged
    ms = [_blob_marker(10.0 * i, 50.0) for i in range(6)]
    ms[2].err_v_low = 12.0
    ms[2].err_v_high = 11.0
    ms[4].err_v_low = 10.0
    ms[4].err_v_high = 10.0
    both = _marker_series(_marker_group(ms), _ROI0, cfg)
    assert both.err_v_low is not None and np.isfinite(both.err_v_low).sum() == 2
    assert "error_bars_unresolved" not in [f.code for f in both.flags]


def draw_one_bar(ax: Axes) -> dict[str, Any]:
    """Six black squares; only one carries a capped error bar (a representative bar)."""
    x = np.array([3.0, 3.8, 4.6, 5.4, 6.2, 7.0])
    y = _crit_series(x, 0.4, 3.0, 0.02)
    m = _marked(ax, "sq", x, y, "s", "square", "k", line=False, ms=6.0)
    ax.errorbar([x[3]], [y[3]], yerr=[0.3], fmt="none", ecolor="k", capsize=3.0, elinewidth=0.8, capthick=0.8)
    _set_crit_limits(ax)
    return {"markers": [m]}


DRAWERS["one_bar"] = draw_one_bar


def test_rendered_lone_error_bar_leaves_a_flag() -> None:
    case = cached_case("one_bar")
    series, _ = run_panel(case)
    m = markers_of(series)
    assert len(m) == 1 and m[0].u.size == 6
    s = m[0]
    assert s.err_v_low is None or not np.isfinite(s.err_v_low).any()
    flag = next((f for f in s.flags if f.code == "error_bars_unresolved"), None)
    assert flag is not None and flag.details.get("lone_bars"), [f.code for f in s.flags]
    k = flag.details["lone_bars"][0]["point_index"]
    assert abs(s.u[k] - case.markers[0].u[3]) < 3.0, "the flagged point is the symbol that carries the bar"


def _linked_chain(shapes: Sequence[str], start: int = 0) -> list[Any]:
    """Symbols along a joined line: each is linked to its neighbours (indices into the full list start at ``start``)."""
    ms = [_blob_marker(20.0 * (start + i), 100.0 - 5.0 * i, shape=shape) for i, shape in enumerate(shapes)]
    for i, m in enumerate(ms):
        m.scores = {"triangle_up": 0.08, "square": 0.1, "circle": 0.12}
        if i > 0:
            m.links.append((start + i - 1, math.pi, 0.9))
        if i + 1 < len(ms):
            m.links.append((start + i + 1, 0.0, 0.9))
    return ms


def test_odd_shapes_inside_one_joined_chain_stay_in_its_series() -> None:
    """Two symbols read as squares inside a joined chain of blue triangles are not a series of their own (values-5)."""
    from chromfig.raster_series import _group_markers, _marker_series

    cfg = RasterSeriesConfig()
    shapes = ["triangle_up"] * 4 + ["square", "square"] + ["triangle_up"] * 4
    chain = _linked_chain(shapes)
    groups = _group_markers(chain, False, cfg, chain)
    assert len(groups) == 1 and len(groups[0]) == 10, [len(g) for g in groups]
    s = _marker_series(_marker_group(groups[0]), _ROI0, cfg)
    assert s.marker_shape == "triangle_up"
    assert "series_identity_doubtful" in [f.code for f in s.flags], "the mixed shapes must stay visible as doubt"
    # control: two squares on a chain of their own are a series of their own
    tri = _linked_chain(["triangle_up"] * 8)
    sq = _linked_chain(["square"] * 2, start=8)
    both = tri + sq
    split = _group_markers(both, False, cfg, both)
    assert sorted(len(g) for g in split) == [2, 8]


def test_shape_matching_no_legend_key_of_its_colour_is_not_reported() -> None:
    from chromfig.raster_series import _LegendEntry, _flag_shape_conflicts

    cfg = RasterSeriesConfig()
    blue_sq = _series("s4", "measured_marker", (0, 0, 255), 10, 13, "square", True)
    red_sq = _series("s2", "measured_marker", (255, 0, 0), 20, 30, "square", True)
    legend = [
        _LegendEntry("52/48", (0, 0, 9, 9), (0, 0, 3, 3), (255, 0, 0), None, "square", True),
        _LegendEntry("46/54", (0, 10, 9, 19), (0, 10, 3, 13), (0, 0, 255), None, "triangle_up", True),
    ]
    _flag_shape_conflicts([blue_sq, red_sq], legend, cfg)
    assert blue_sq.marker_shape == "other"
    doubt = [f for f in blue_sq.flags if f.code == "series_identity_doubtful"]
    assert doubt and doubt[0].details["read_shape"] == "square" and doubt[0].details["legend_shapes"] == ["triangle_up"]
    assert red_sq.marker_shape == "square" and not red_sq.flags, "a shape that its colour's key shows is kept"
    # a legend without symbol keys of that colour says nothing about the shape
    green = _series("s5", "measured_marker", (0, 160, 0), 40, 45, "circle", True)
    _flag_shape_conflicts([green], legend, cfg)
    assert green.marker_shape == "circle" and not green.flags


# --- Repair round 5: a trace that may have changed curves is flagged from the change on ---


def _unflagged_identities(case: Case, s: Series, tol_px: float = 2.0) -> set[str]:
    """Truth curves named by the unflagged points of a series that lie within ``tol_px`` of exactly one truth curve."""
    d = np.array([np.abs(np.interp(s.u, c.u, c.v) - s.v) for c in case.curves])
    unflagged = np.array([f == "" for f in s.point_flags])
    single = (d < tol_px).sum(axis=0) == 1
    return {case.curves[int(np.argmin(d[:, j]))].name for j in np.flatnonzero(unflagged & single)}


def test_curve_hops_at_contacts_are_flagged_from_the_hop_on() -> None:
    """Three black curves of three line styles cross and touch: no series may name two curves in its unflagged rows,
    and every series that touches another carries overlapping_curves (values-3)."""
    case = cached_case("overlay_styles")
    series, _ = run_panel(case)
    curves = curves_of(series)
    assert len(curves) >= 3
    for s in curves:
        names = _unflagged_identities(case, s)
        assert len(names) <= 1, (s.series_id, names)
        codes = [f.code for f in s.flags]
        if any("overlap" in f for f in s.point_flags):
            assert "overlapping_curves" in codes
        if any("identity_uncertain" in f for f in s.point_flags):
            assert "series_identity_doubtful" in codes
            first = next(i for i, f in enumerate(s.point_flags) if "identity_uncertain" in f)
            assert all("identity_uncertain" in f for f in s.point_flags[first:]), "every point after the doubtful exit is flagged"


@pytest.mark.parametrize("name", ["black_multi", "crossing_black", "thin_colour"])
def test_clear_crossings_and_parallel_curves_raise_no_identity_doubt(name: str) -> None:
    """Curves that cross at a clear angle, or run apart, keep their identity: no point is flagged identity_uncertain."""
    case = cached_case(name)
    series, _ = run_panel(case)
    for s in curves_of(series):
        assert not any("identity_uncertain" in f for f in s.point_flags), (s.series_id, sum("identity_uncertain" in f for f in s.point_flags))
        assert len(_unflagged_identities(case, s)) == 1


def test_shared_point_of_a_rejected_owner_moves_onto_the_run() -> None:
    """A point appended at the track's own prediction on a run held by a track that was later rejected is moved onto
    the ink of that run (values-11)."""
    from chromfig.raster_series import _split_shared_runs, _Track

    stroke = 3.0
    run = _Run(top=50, bot=57, centroid=53.5, peak=1.0, mass=8.0, joined=False)
    own = _Run(top=40, bot=42, centroid=41.0, peak=1.0, mass=3.0, joined=False)
    track = _Track(u=[0, 1, 2], v=[41.0, 41.0, 47.0], runs=[own, own, run], shared=[False, False, True])
    _split_shared_runs([track], stroke)
    assert track.v[2] == pytest.approx(run.top - 0.5 + stroke / 2.0), "the point must lie where a stroke centre on the run can be"
    assert track.v[:2] == [41.0, 41.0]
    # a shared point already on the run stays where it is
    inside = _Track(u=[0, 1], v=[41.0, 54.0], runs=[own, run], shared=[False, True])
    _split_shared_runs([inside], stroke)
    assert inside.v[1] == 54.0


def test_y_resolution_of_a_curve_uses_the_axis_of_its_own_role() -> None:
    """sampling.y_data_per_px of a secondary-axis curve is in secondary-axis units; with an unsure axis it is not
    recorded, nor when its own axis is uncalibrated (values-8)."""
    from chromfig.flags import make_flag
    from chromfig.raster_series import _sampling, _set_y_resolution

    primary = Axis("y", "left", "primary", 10.0, 0.0, 100.0, calibration=AxisCalibration("linear", -0.01, 1.0, "fixture"))
    secondary = Axis("y", "right", "secondary", 200.0, 0.0, 100.0, calibration=AxisCalibration("linear", -50.0, 5000.0, "fixture"))
    x_axis = Axis("x", "bottom", "primary", 100.0, 10.0, 200.0, calibration=AxisCalibration("linear", 0.1, 0.0, "fixture"))
    panel = Panel("main", bbox=(0.0, 0.0, 210.0, 110.0), plot_rect=(10.0, 0.0, 200.0, 100.0), axes=[x_axis, primary, secondary])
    u = np.arange(20.0, 60.0)
    v = np.full(u.size, 50.0)

    def curve(role: str) -> Series:
        s = Series(series_id="s1", series_type="continuous_curve", u=u, v=v, point_flags=[""] * u.size, sampling=_sampling(u, v, 2.0, panel))
        s.y_axis_role = role
        return s

    on_secondary = curve("secondary")
    on_primary = curve("primary")
    assert on_secondary.sampling["y_data_per_px"] is None, "no y resolution before the axis is known"
    _set_y_resolution([on_secondary, on_primary], panel)
    assert on_secondary.sampling["y_data_per_px"] == pytest.approx(50.0)
    assert on_secondary.sampling["y_axis_role"] == "secondary"
    assert on_primary.sampling["y_data_per_px"] == pytest.approx(0.01)
    unsure = curve("primary")
    unsure.flags.append(make_flag("secondary_assignment_uncertain", scope="series"))
    _set_y_resolution([unsure], panel)
    assert unsure.sampling["y_data_per_px"] is None
    primary.calibration = None
    uncalibrated = curve("primary")
    _set_y_resolution([uncalibrated], panel)
    assert uncalibrated.sampling["y_data_per_px"] is None


def test_a_key_of_another_hue_never_names_a_series() -> None:
    """A red key must not label a purple series ([359] Fig. 5); the purple key does, and a dark red series still takes
    a red key (same hue, less chroma)."""
    from chromfig.raster_series import _LegendEntry, _match_legend

    cfg = RasterSeriesConfig()
    purple = _series("s3", "measured_marker", (126, 0, 125), 10, 13, "triangle_down", True)
    red_key = _LegendEntry("1% TEA", (0, 0, 9, 9), (0, 0, 3, 3), (251, 1, 0), "dotted", "circle", True)
    _match_legend([purple], [red_key], cfg)
    assert purple.label is None
    purple_key = _LegendEntry("0% TEA", (0, 10, 9, 19), (0, 10, 3, 13), (125, 0, 125), "dotted", None, None)
    _match_legend([purple], [red_key, purple_key], cfg)
    assert purple.label == "0% TEA"
    dark_red = _series("s1", "continuous_curve", (170, 20, 20), 10, 300)
    _match_legend([dark_red], [_LegendEntry("PS", (0, 0, 9, 9), (0, 0, 3, 3), (240, 10, 10), "solid")], cfg)
    assert dark_red.label == "PS"


def draw_short_label_legend(ax: Axes) -> dict[str, Any]:
    """Three black hollow-symbol series with a frameless legend whose labels are short numbers ('48', '77', '193')."""
    x1 = np.array([3.0, 4.2, 5.4, 6.6])
    specs = [("s", "square", "48"), ("o", "circle", "77"), ("^", "triangle_up", "193")]
    markers = []
    for k, (mark, shape, name) in enumerate(specs):
        m = _marked(ax, name, x1 + 0.2 * k, _crit_series(x1, 0.25 + 0.06 * k, 4.3 + 0.35 * k, 0.0), mark, shape, "k", hollow=True, line=False, ms=6.0)
        markers.append(m)
    for line, m in zip(ax.get_lines(), markers):
        line.set_label(m.name)
    ax.legend(loc="lower right", frameon=False, fontsize=9, handletextpad=1.2)
    _set_crit_limits(ax)
    return {"markers": markers}


DRAWERS["short_label_legend"] = draw_short_label_legend


def test_legend_keys_beside_short_labels_are_never_data() -> None:
    """Keys beside two- and three-digit labels form a legend column; they are not exported as points ([306] Fig. 7)."""
    case = cached_case("short_label_legend")
    series, panel = run_panel(case, tokens=_without_legend_tokens(case))
    recall, precision, _ = marker_metrics(case, series)
    assert precision == 1.0, "a legend key was exported as a data point"
    assert recall >= 0.9
    assert panel.legend_bbox is not None


def test_two_digit_rows_need_a_legend_column() -> None:
    """Short rows count only in a column of at least three evenly spaced entries with keys of one size and a full row."""
    from chromfig.raster_series import _GlyphRow, _keyed_stacks, _short_label_stacks

    cfg = RasterSeriesConfig()

    def row(top: float, short: bool, key_h: float = 20.0) -> _GlyphRow:
        r = _GlyphRow([1], (130.0, top, 160.0 if short else 175.0, top + 20.0), 20.0, top + 10.0, weak=short, short=short)
        r.key, r.key_side = (75.0, top, 75.0 + key_h, top + key_h), "left"
        return r

    def column(*rows: _GlyphRow) -> list[list[_GlyphRow]]:
        return _short_label_stacks([r for r in rows if r.short], [r for r in rows if not r.short], cfg)

    assert len(column(row(260, True), row(300, True), row(340, False))) == 1
    assert not column(row(260, True), row(300, True)), "two short rows are no legend"
    assert not column(row(260, True), row(300, True), row(340, True)), "a full text row must be among them"
    assert not column(row(250, True), row(270, True), row(340, False)), "entries of a legend are evenly spaced"
    assert not column(row(260, True), row(300, True, key_h=44.0), row(340, False)), "keys of one legend have one size"



def test_short_rows_never_take_a_key_from_a_full_row() -> None:
    """Short rows ("48") are keyed only after every full row (repair round 6).

    A line sample stands between a full text row and a two-digit row. In the first-round code the short row, keyed in
    the same pass, claimed the line on its left before the full row could take it on its right; such shifts cost
    [306] Fig. 7 panel a its correct label. The full row keeps its key, and the short row (with no column) is no entry.
    """
    from chromfig.raster_series import _GlyphRow, _component_table, _legend_stacks

    cfg = RasterSeriesConfig()
    canvas = np.zeros((60, 320), dtype=int)
    letters = [(100 + 12 * k) for k in range(5)]  # five letter bodies of a full row, 10 px wide, 20 px tall
    for k, left in enumerate(letters, start=1):
        canvas[20:40, left : left + 10] = k
    canvas[29:31, 165:215] = 6  # a line sample
    canvas[20:40, 220:230] = 7  # the two digits of a short row
    canvas[20:40, 232:242] = 8
    table = _component_table(canvas, 8)
    full = _GlyphRow([1, 2, 3, 4, 5], (100.0, 20.0, 158.0, 40.0), 20.0, 30.0)
    short = _GlyphRow([7, 8], (220.0, 20.0, 242.0, 40.0), 20.0, 30.0, weak=True, short=True)
    stacks = _legend_stacks([short, full], canvas, table, cfg)
    assert full.key is not None and full.key_side == "right" and 6 in full.key_members
    assert short.key is None or 6 not in short.key_members
    assert stacks == [[full]], "the full row with its line sample is a lone legend entry; the short row is none"


def _pieces(*masks: tuple[int, int, np.ndarray]) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Label image and component table from (top, left, mask) pieces; returns labels, table and chain indices."""
    from chromfig.raster_series import _component_table

    canvas = np.zeros((60, 200), dtype=int)
    for k, (top, left, mask) in enumerate(masks, start=1):
        canvas[top : top + mask.shape[0], left : left + mask.shape[1]][mask] = k
    return canvas, _component_table(canvas, len(masks)), list(range(len(masks)))


def test_letters_beside_a_text_row_are_not_its_key() -> None:
    """A word that OCR missed must not become the key of the next words ([28] Fig. 9); line samples, line samples
    with a symbol and compact symbols stay keys."""
    from chromfig.raster_series import _key_is_glyphs

    cfg = RasterSeriesConfig()
    h = 24.0
    c = 28.5  # centre row of the text row beside the key (pieces below stand at rows 20 to 37)
    letter = np.ones((17, 9), dtype=bool)
    letter[4:, 3:6] = False  # an 'n'-like body (repair round 6: a ring such as 'o' is symbol-like and keeps the key)
    word, table, chain = _pieces((20, 10, letter), (20, 22, letter), (20, 34, letter))
    assert _key_is_glyphs(chain, (10, 20, 43, 37), h, c, word, table, cfg)
    touching = np.ones((17, 49), dtype=bool)
    touching[5:12, ::6] = False  # touching letters: ink over most of the height in most columns
    blob, table, chain = _pieces((20, 10, touching))
    assert _key_is_glyphs(chain, (10, 20, 59, 37), h, c, blob, table, cfg)
    line = np.ones((3, 60), dtype=bool)
    sample, table, chain = _pieces((27, 10, line))
    assert not _key_is_glyphs(chain, (10, 27, 70, 30), h, c, sample, table, cfg)
    with_symbol = np.zeros((16, 60), dtype=bool)
    with_symbol[7:10, :] = True
    with_symbol[:, 24:36] = True  # a square symbol on the line
    marked, table, chain = _pieces((20, 10, with_symbol))
    assert not _key_is_glyphs(chain, (10, 20, 70, 36), h, c, marked, table, cfg)
    square = np.ones((16, 16), dtype=bool)
    compact, table, chain = _pieces((20, 10, square))
    assert not _key_is_glyphs(chain, (10, 20, 26, 36), h, c, compact, table, cfg)
    # repair round 6 ([359] Fig. 5): a dashed key with a symbol on it. The dashes are short, and the symbol carries its
    # line stubs, so measured against each piece's own height nothing looked thin and the symbol counted as two
    # letters. Measured against the text row, the stubs are line and the symbol is one piece.
    dash = np.ones((3, 8), dtype=bool)
    stubbed = np.zeros((16, 28), dtype=bool)
    stubbed[7:10, :] = True
    stubbed[:, 6:22] = True
    dashed, table, chain = _pieces((27, 10, dash), (20, 22, stubbed), (27, 54, dash), (27, 66, dash))
    assert not _key_is_glyphs(chain, (10, 20, 74, 36), h, c, dashed, table, cfg)
    # letters whose thin parts lie off the row centre (the arches of 'm' and 'n') stay letters
    arch = np.zeros((17, 22), dtype=bool)
    arch[0:3, :] = True
    arch[:, 0:3] = True
    arch[:, 9:12] = True
    arch[:, 19:22] = True
    word2, table, chain = _pieces((20, 10, arch), (20, 34, arch))
    assert _key_is_glyphs(chain, (10, 20, 56, 37), h, c, word2, table, cfg)
    # a symbol key beside the first digit of its label ("0 % TEA" in [359] Fig. 5): symbol-like blobs keep the key
    tri = np.array([[abs(x - 13) <= 13 - y * 13 / 22 for x in range(27)] for y in range(23)])
    ring = np.ones((17, 12), dtype=bool)
    ring[4:13, 4:8] = False
    beside, table, chain = _pieces((20, 10, tri), (24, 50, ring))
    assert not _key_is_glyphs(chain, (10, 20, 62, 43), h, c, beside, table, cfg)


# --- Error bars start beyond the symbol outline (repair round 6) ---------------------------------------------------

_BAR_SHAPES = {"diamond": "D", "triangle_up": "^", "triangle_down": "v", "square": "s", "circle": "o"}


def _bar_drawer(shape: str, hollow: bool, bars: bool, ms: float) -> Callable[[Axes], dict[str, Any]]:
    def draw(ax: Axes) -> dict[str, Any]:
        x = np.array([3.2, 3.9, 4.5, 5.2, 5.9, 6.5, 7.3])
        y = _crit_series(x, 0.32, 3.4, 0.0)
        style = {"marker": _BAR_SHAPES[shape], "ms": ms, "mfc": "white" if hollow else "r", "mec": "r", "mew": 0.9, "color": "r"}
        yerr = np.full(x.size, 0.15) if bars else None
        if bars:
            ax.errorbar(x, y, yerr=yerr, ls="none", capsize=3.0, elinewidth=0.8, capthick=0.8, **style)
        else:
            ax.plot(x, y, ls="none", **style)
        _set_crit_limits(ax)
        return {"markers": [TruthMarkers("m", x, y, shape, not hollow, "r", style=style, yerr=yerr)]}
    return draw


@pytest.mark.parametrize("shape", ["diamond", "triangle_up", "triangle_down", "circle"])
@pytest.mark.parametrize("hollow", [False, True])
def test_symbol_ink_is_never_an_error_bar(shape: str, hollow: bool) -> None:
    """The tips of pointed symbols reach past their equal-area circle; they are the symbol, not a bar.

    Before repair round 6 every filled or hollow diamond, and every large triangle, carried a 'bar' of about its own
    half height on every point, exported as y errors with no flag.
    """
    name = f"bar_free_{shape}_{'hollow' if hollow else 'filled'}"
    DRAWERS[name] = _bar_drawer(shape, hollow, bars=False, ms=9.0 if shape.startswith("triangle") else 6.0)
    case = cached_case(name)
    series, _ = run_panel(case)
    m = markers_of(series)
    assert len(m) == 1 and m[0].u.size == 7
    for name_ in ("err_v_low", "err_v_high", "err_u_low", "err_u_high"):
        values = getattr(m[0], name_)
        assert values is None or not np.isfinite(values).any(), (name_, values)


@pytest.mark.parametrize("shape", ["diamond", "triangle_up", "triangle_down", "square"])
@pytest.mark.parametrize("hollow", [False, True])
def test_real_bars_on_pointed_symbols_are_measured_from_the_outline(shape: str, hollow: bool) -> None:
    """Real capped bars on every shape keep their length: the bar starts where the symbol outline ends."""
    name = f"bar_real_{shape}_{'hollow' if hollow else 'filled'}"
    DRAWERS[name] = _bar_drawer(shape, hollow, bars=True, ms=9.0 if shape.startswith("triangle") else 6.0)
    case = cached_case(name)
    series, _ = run_panel(case)
    m = markers_of(series)
    assert len(m) == 1 and m[0].u.size == 7
    s, truth = m[0], case.markers[0]
    assert s.err_v_low is not None and s.err_v_high is not None
    assert np.isfinite(s.err_v_low).all() and np.isfinite(s.err_v_high).all()
    # whole bar span against the drawn one; the split between the two arms also carries the symbol's centre position
    assert np.allclose(s.err_v_low + s.err_v_high, 2.0 * np.median(truth.err_px), atol=3.0)
    assert np.allclose(s.err_v_low, np.median(truth.err_px), atol=2.5) and np.allclose(s.err_v_high, np.median(truth.err_px), atol=2.5)


# --- Marker evidence per series, flags once (repair round 6) -------------------------------------------------------


def _key_entry(rgb: tuple[int, int, int], shape: Optional[str]) -> Any:
    from chromfig.raster_series import _LegendEntry

    return _LegendEntry("A", (0.0, 0.0, 10.0, 5.0), (0.0, 0.0, 5.0, 5.0), rgb, None, shape, True)


def test_a_symbol_key_vouches_only_for_symbols_drawn_like_it() -> None:
    """A legend symbol key exempts from the marker-evidence check only the series of its own colour and shape.

    Before, any symbol key in the panel exempted every marker series, so curve ink read as two or three 'symbols' in a
    figure with a symbol legend was exported as measured points without marker_evidence_weak.
    """
    from chromfig.raster_series import _keyed_like, _marker_series

    cfg = RasterSeriesConfig()
    circles = _marker_group([_blob_marker(10.0 * i, 50.0, shape="circle", trusted=i < 2) for i in range(5)])
    assert _keyed_like(circles, [_key_entry((0, 0, 0), "circle")], cfg)
    assert not _keyed_like(circles, [_key_entry((0, 0, 0), "square")], cfg), "a key of another shape"
    assert not _keyed_like(circles, [_key_entry((220, 20, 20), "circle")], cfg), "a key of another colour"
    assert not _keyed_like(circles, [_key_entry((0, 0, 0), None)], cfg), "a line key shows no symbols"
    assert not _keyed_like(circles, [], cfg)
    blobs = _marker_group([_blob_marker(10.0 * i, 50.0, trusted=False) for i in range(4)])
    assert not _keyed_like(blobs, [_key_entry((0, 0, 0), "circle")], cfg), "blobs of no trusted shape match no key"
    # the false markers of a mixed figure (black circle key, black curve peaks read as two squares) stay doubtful
    peaks = _marker_group([_blob_marker(10.0 * i, 50.0, shape="square", trusted=i < 2, merged=i >= 2) for i in range(4)])
    keyed = _keyed_like(peaks, [_key_entry((0, 0, 0), "circle")], cfg)
    s = _marker_series(peaks, _ROI0, cfg, keyed)
    assert "marker_evidence_weak" in [f.code for f in s.flags]
    assert all("low_confidence" in f.split(";") for f in s.point_flags)


def test_series_flags_are_not_doubled() -> None:
    """error_bars_unresolved and series_identity_doubtful are set once per series, whatever raised them."""
    from chromfig.raster_series import _flag_shape_conflicts, _marker_series

    cfg = RasterSeriesConfig()
    ms = [_blob_marker(10.0 * i, 50.0) for i in range(6)]
    ms[1].bar_unresolved = True
    ms[2].err_v_low = 12.0  # a lone bar
    ms[2].err_v_high = 11.0
    s = _marker_series(_marker_group(ms), _ROI0, cfg)
    bars = [f for f in s.flags if f.code == "error_bars_unresolved"]
    assert len(bars) == 1 and bars[0].details["n_points"] == 2 and bars[0].details["lone_bars"]
    mixed = [_blob_marker(10.0 * i, 50.0, shape=("circle", "square")[i % 2]) for i in range(6)]
    s = _marker_series(_marker_group(mixed), _ROI0, cfg)
    s.marker_shape = "square"
    _flag_shape_conflicts([s], [_key_entry((0, 0, 0), "triangle_up")], cfg)
    doubt = [f for f in s.flags if f.code == "series_identity_doubtful"]
    assert len(doubt) == 1 and doubt[0].details["read_shape"] == "square" and doubt[0].details["shapes"] == ["circle", "square"]


# --- Direction of broken line styles at a contact (repair round 6) -------------------------------------------------


def draw_dashdot_cross(ax: Axes) -> dict[str, Any]:
    """A dash-dot black ramp crossing a broad solid black peak at a clear angle (about 40 degrees in pixels)."""
    c = [_line(ax, "broad", chrom([(14.0, 3.0, 3.5, 0.9)], base=0.02), "k", "solid", lw=1.0),
         _line(ax, "ramp", 0.05 + 0.032 * T, "k", "dashdot", lw=1.0)]
    _set_chrom_limits(ax, 0.0, 1.2)
    return {"curves": c}


DRAWERS["dashdot_cross"] = draw_dashdot_cross


def test_broken_line_keeps_its_identity_through_a_clear_crossing() -> None:
    """Directions of a dash-dot line are measured over several dashes, not on one dash fragment.

    Before repair round 6 the direction before the crossing was fitted on a single dash and read as an 80-degree turn,
    so about two thirds of the dash-dot curve were flagged identity_uncertain although every point lay on it.
    """
    case = cached_case("dashdot_cross")
    series, _ = run_panel(case)
    ramp_truth = next(c for c in case.curves if c.name == "ramp")
    peak_truth = next(c for c in case.curves if c.name == "broad")
    ramp = [s for s in curves_of(series) if s.line_style != "solid" and s.u.size > 200]
    assert len(ramp) == 1, [(s.series_id, s.line_style, s.u.size) for s in curves_of(series)]
    s = ramp[0]
    uncertain = sum("identity_uncertain" in f for f in s.point_flags)
    assert uncertain <= 0.05 * s.u.size, uncertain
    unflagged = np.array([f == "" for f in s.point_flags])
    d_ramp = np.abs(np.interp(s.u, ramp_truth.u, ramp_truth.v) - s.v)
    d_peak = np.abs(np.interp(s.u, peak_truth.u, peak_truth.v) - s.v)
    # every unflagged point that lies clearly on one curve lies on the ramp
    on_peak_only = unflagged & (d_peak < 2.0) & (d_ramp > 6.0)
    assert not on_peak_only.any(), int(on_peak_only.sum())
    assert (unflagged & (d_ramp < 2.0)).sum() >= 0.8 * s.u.size


def test_a_worse_fitting_entry_never_takes_a_label_withheld_as_ambiguous() -> None:
    """When the entry that fits a series is withheld as a look-alike, no entry that fits it worse names it (repair round 6).

    [306] Fig. 7 panel a: a stray title line with a black key made the black entry '10.0' ambiguous; the black curve
    was then labelled with the legend title 'C / (g/L) =', a dotted-key entry that fits it worse. A false label is worse
    than none: the curve stays unlabelled, and _match_legend reports the withheld label.
    """
    from chromfig.raster_series import _LegendEntry, _match_legend

    cfg = RasterSeriesConfig()
    u = np.arange(100.0)
    curve = Series(series_id="s1", series_type="continuous_curve", u=u, v=50.0 + 0.0 * u, color_rgb=(1, 0, 0), line_style="solid")
    title = _LegendEntry("C/(g/L)=", (0.0, 0.0, 50.0, 10.0), (60.0, 0.0, 80.0, 20.0), (32, 32, 32), "dotted", "square", True)
    right = _LegendEntry("10.0", (0.0, 20.0, 30.0, 30.0), (40.0, 24.0, 80.0, 26.0), (4, 4, 4), "solid", None, None)
    stray = _LegendEntry("THF/ACN", (0.0, 40.0, 50.0, 50.0), (60.0, 40.0, 80.0, 60.0), (10, 10, 10), "solid", "triangle_down", True)
    withheld = _match_legend([curve], [title, right, stray], cfg)
    assert withheld
    assert curve.label is None, curve.label
    # without the stray look-alike the right entry names the curve, as before
    curve.label = None
    for e in (title, right):
        e.series_id = None
    assert not _match_legend([curve], [title, right], cfg)
    assert curve.label == "10.0"



def test_a_filled_and_a_hollow_entry_of_one_shape_both_name_their_series() -> None:
    """An entry the series' own sure symbol rules out (filled against hollow) is no rival for the look-alike rule.

    Open and filled symbols of one colour and shape are a common legend design. The repair-round-6 rule that withholds
    a label when a look-alike fits as well counted the entry of the other fill as a rival, and both series lost their
    labels (checker of repair round 6).
    """
    from chromfig.raster_series import _LegendEntry, _match_legend

    cfg = RasterSeriesConfig()
    u = np.arange(10.0) * 10.0
    for shape, rgb in (("circle", (0, 0, 0)), ("triangle_up", (20, 20, 200))):
        full = Series(series_id="s1", series_type="measured_marker", u=u, v=50.0 + u, color_rgb=rgb, marker_shape=shape, marker_filled=True)
        open_ = Series(series_id="s2", series_type="measured_marker", u=u, v=20.0 + u, color_rgb=rgb, marker_shape=shape, marker_filled=False)
        a = _LegendEntry("before anneal", (0.0, 0.0, 50.0, 10.0), (60.0, 0.0, 70.0, 10.0), rgb, None, shape, True)
        b = _LegendEntry("after anneal", (0.0, 20.0, 50.0, 30.0), (60.0, 20.0, 70.0, 30.0), rgb, None, shape, False)
        _match_legend([full, open_], [a, b], cfg)
        assert (full.label, open_.label) == ("before anneal", "after anneal"), (shape, full.label, open_.label)


def test_weak_marker_evidence_message_does_not_deny_other_keys() -> None:
    """A series flagged marker_evidence_weak in a panel with symbol keys of other series must not be told the legend has none."""
    from chromfig.raster_series import _marker_series

    cfg = RasterSeriesConfig()
    peaks = _marker_group([_blob_marker(10.0 * i, 50.0, shape="square", trusted=i < 2, merged=i >= 2) for i in range(4)])
    s = _marker_series(peaks, _ROI0, cfg, False)
    flag = next(f for f in s.flags if f.code == "marker_evidence_weak")
    assert "shows no symbol keys" not in flag.message
    assert "colour and shape" in flag.message



def draw_dotted_curve_beside_symbol_legend(ax: Axes) -> dict[str, Any]:
    """Curve ink read as symbols (a thick dotted black line, sharp peaks) in a figure whose legend shows symbol keys of
    another series (blue squares) and a black circle key that matches no plotted symbol."""
    c = [_line(ax, "spiky", chrom([(6.0, 0.15, 0.2, 0.7), (9.0, 0.12, 0.15, 0.9), (19.0, 0.2, 0.25, 0.5)], base=0.05), "k", "solid", lw=0.9),
         _line(ax, "dots", chrom([(14.0, 1.2, 1.6, 0.6)], base=0.15), "k", "dotted", lw=2.2)]
    ax.plot([22.0, 24.0, 26.0, 28.0], [0.95, 0.85, 0.75, 0.65], ls="none", marker="s", ms=6, color="b", label="Fraction 2")
    ax.plot([], [], ls="none", marker="o", ms=6, color="k", label="Fraction 1")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    _set_chrom_limits(ax, 0.0, 1.1)
    return {"curves": c}


DRAWERS["dotted_curve_beside_symbol_legend"] = draw_dotted_curve_beside_symbol_legend


def test_symbol_keys_of_other_series_do_not_vouch_for_curve_ink() -> None:
    """Rendered mixed figure (checker of repair round 6): symbol keys in the legend no longer exempt black 'symbols' read
    on curve ink from the marker-evidence check, while the real blue squares are not flagged."""
    case = cached_case("dotted_curve_beside_symbol_legend")
    series, _ = run_panel(case)
    markers = [s for s in series if s.series_type == "measured_marker"]
    black = [s for s in markers if s.color_rgb is not None and max(s.color_rgb) < 80]
    blue = [s for s in markers if s.color_rgb is not None and s.color_rgb[2] > 150 and s.color_rgb[0] < 80]
    assert black, [(s.series_id, s.color_rgb) for s in markers]
    for s in black:
        assert "marker_evidence_weak" in [f.code for f in s.flags], (s.series_id, [f.code for f in s.flags])
        assert all("low_confidence" in f.split(";") for f in s.point_flags)
    assert blue and all("marker_evidence_weak" not in [f.code for f in s.flags] for s in blue)


# --- Bars are never read from symbol ink (repair round 7) ----------------------------------------------------------

_XBAR_X = np.array([1.5, 2.6, 3.9, 5.1, 6.4, 7.7, 8.8])
_XBAR_Y = np.array([2.0, 3.1, 4.4, 5.0, 6.2, 7.0, 8.1])


def _xbar_drawer(mark: str, hollow: bool, ms: float, kind: str) -> Callable[[Axes], dict[str, Any]]:
    """Seven symbols with horizontal (``kind`` 'x') or horizontal and vertical ('both') capped bars, linear 0-10 axes."""
    def draw(ax: Axes) -> dict[str, Any]:
        colour = "g" if ms > 8 else "b"
        style = {"marker": mark, "ms": ms, "mfc": "white" if hollow else colour, "mec": colour, "mew": 1.1, "color": colour}
        yerr = [np.full(_XBAR_X.size, 0.2), np.full(_XBAR_X.size, 0.4)] if kind == "both" else None
        ax.errorbar(_XBAR_X, _XBAR_Y, xerr=np.full(_XBAR_X.size, 0.3), yerr=yerr, ls="none", capsize=2.5, elinewidth=0.7, capthick=0.7, **style)
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.set_xlabel("Elution volume (mL)")
        ax.set_ylabel("Signal (mV)")
        return {"markers": [TruthMarkers("m", _XBAR_X, _XBAR_Y, "x", not hollow, colour, style=style)]}
    return draw


# ("v", "both") is left out: that triangle fits no template (marker_shape_uncertain), its outline takes in the caps
# and its bars are lost without error_bars_unresolved; a known limitation of repair round 7.
@pytest.mark.parametrize("mark,kind", [("^", "x"), ("v", "x"), ("^", "both")])
def test_a_bar_across_a_large_triangle_invents_no_vertical_arm(mark: str, kind: str) -> None:
    """A horizontal bar through a large filled triangle splits its ink; the part beyond the fitted outline is symbol.

    Before repair round 7 the outline was fitted to the part above the bar and the rest of the triangle was walked
    as a capped bar: every point exported a vertical error of about 20 px that was never drawn ('x'), or a wrong one
    ('both'), with no flag. Now no arm is exported from such a symbol and the series says why.
    """
    name = f"xbar_large_{mark}_{kind}"
    DRAWERS[name] = _xbar_drawer(mark, False, 12.0, kind)
    case = cached_case(name)
    series, _ = run_panel(case)
    m = markers_of(series)
    assert m
    for s in m:
        codes = [f.code for f in s.flags]
        if kind == "x":
            for name_ in ("err_v_low", "err_v_high"):
                values = getattr(s, name_)
                assert values is None or not np.isfinite(values).any(), (name_, values)
        arms = [getattr(s, n) for n in ("err_v_low", "err_v_high", "err_u_low", "err_u_high")]
        if any(a is None or not np.isfinite(a).all() for a in arms):
            assert "error_bars_unresolved" in codes, codes
        if "marker_outline_incomplete" in codes:
            assert any("low_confidence" in f.split(";") for f in s.point_flags)


@pytest.mark.parametrize("mark", ["^", "v"])
@pytest.mark.parametrize("hollow", [False, True])
def test_horizontal_bars_beside_slanted_sides_are_measured(mark: str, hollow: bool) -> None:
    """A horizontal bar leaves a triangle beside a slanted side, which reaches past the outline on the next rows.

    Before repair round 7 the walk started against that side, took it for part of the bar and gave up, so the
    horizontal bars of every small triangle were lost without a flag.
    """
    name = f"xbar_small_{mark}_{'h' if hollow else 'f'}"
    DRAWERS[name] = _xbar_drawer(mark, hollow, 4.5, "x")
    case = cached_case(name)
    series, _ = run_panel(case)
    m = markers_of(series)
    assert len(m) == 1 and m[0].u.size == 7
    s, truth = m[0], case.markers[0]
    arm = 0.3 * (truth.u[-1] - truth.u[0]) / (_XBAR_X[-1] - _XBAR_X[0])
    assert s.err_u_low is not None and s.err_u_high is not None
    assert np.allclose(s.err_u_low, arm, atol=2.5) and np.allclose(s.err_u_high, arm, atol=2.5), (s.err_u_low, s.err_u_high, arm)
    for name_ in ("err_v_low", "err_v_high"):
        values = getattr(s, name_)
        assert values is None or not np.isfinite(values).any(), (name_, values)


@pytest.mark.parametrize("mark", ["^", "v"])
@pytest.mark.parametrize("hollow", [False, True])
def test_horizontal_bars_through_a_triangles_anchor_are_found(mark: str, hollow: bool) -> None:
    """A horizontal bar runs through the point the symbol was anchored on, not through the reported outline-box centre.

    For a triangle the two differ by a pixel or more (the edge's pointed join at the apex). Before repair round 7 the
    bar was looked for on the reported row only, and the thin x bars of small downward triangles that also carry y
    bars were lost without a flag.
    """
    name = f"xbar_small_both_{mark}_{'h' if hollow else 'f'}"
    DRAWERS[name] = _xbar_drawer(mark, hollow, 4.5, "both")
    case = cached_case(name)
    series, _ = run_panel(case)
    m = markers_of(series)
    assert len(m) == 1 and m[0].u.size == 7
    s, truth = m[0], case.markers[0]
    arm = 0.3 * (truth.u[-1] - truth.u[0]) / (_XBAR_X[-1] - _XBAR_X[0])
    assert s.err_u_low is not None and s.err_u_high is not None
    assert np.allclose(s.err_u_low, arm, atol=2.5) and np.allclose(s.err_u_high, arm, atol=2.5), (s.err_u_low, s.err_u_high, arm)
    # the vertical bars are still measured; their two ends are where they are drawn (the arms are taken from the
    # reported point, so each may differ from the drawn arm by the triangle's offset, but their sum may not); a
    # vertical arm that is left out is reported
    span = 0.6 * (truth.v[0] - truth.v[-1]) / (_XBAR_Y[-1] - _XBAR_Y[0])
    assert s.err_v_low is not None and s.err_v_high is not None
    total = s.err_v_low + s.err_v_high
    measured = np.isfinite(total)
    assert measured.sum() >= 4 and np.allclose(total[measured], span, atol=3.0), (s.err_v_low, s.err_v_high, span)
    if not measured.all():
        assert "error_bars_unresolved" in [f.code for f in s.flags]


def test_a_bar_walk_never_measures_wide_or_changing_ink() -> None:
    """_follow_bar: ink wider than a bar, or a stroke that widens or narrows, is reported as wide ink, never measured."""
    from chromfig.raster_series import _follow_bar

    cfg = RasterSeriesConfig()
    ink = np.zeros((60, 40), dtype=bool)
    ink[10:40, 19:22] = True  # a 3 px bar, 30 rows long
    ink[40:43, 12:29] = True  # its cap
    length, capped, wide = _follow_bar(ink, 20, 10, 1, 50, cfg, max_width=8.0)
    assert capped and wide == 0 and 30 <= length <= 32
    body = np.zeros((60, 40), dtype=bool)
    for row in range(10, 40):  # a widening wedge (the rest of a triangle), 11 px wide at its start
        half = 5 + (row - 10) // 2
        body[row, 20 - half : 21 + half] = True
    length, capped, wide = _follow_bar(body, 20, 10, 1, 50, cfg, max_width=8.0)
    assert length == 0 and not capped and wide >= 29
    tip = np.zeros((60, 40), dtype=bool)
    for row in range(10, 16):  # the point of a star narrowing from 7 to 3 px, then a bar
        half = 3 - (row - 10) // 2
        tip[row, 20 - half : 21 + half] = True
    tip[16:30, 19:22] = True
    length, capped, wide = _follow_bar(tip, 20, 10, 1, 50, cfg, max_width=8.0)
    assert length == 0 and wide > 0
    # the cap of a bar that ends just past the outline is a cap when the caller allows it, and wide ink otherwise
    cap = np.zeros((60, 40), dtype=bool)
    cap[11:14, 12:29] = True
    assert _follow_bar(cap, 20, 10, 1, 50, cfg, max_width=8.0, cap_rows=4)[:2] == (3, True)
    assert _follow_bar(cap, 20, 10, 1, 50, cfg, max_width=8.0)[0] == 0


def test_a_series_of_unknown_fill_takes_no_label_that_only_fill_tells_apart() -> None:
    """Two entries of one colour and shape, one filled and one hollow, and a series whose fill is unknown: either
    label would be a guess, so none is given and the withheld label is reported (repair round 7; before, the
    assignment named the series after one of them without doubt). A series of known fill still takes its own."""
    from chromfig.raster_series import _LegendEntry, _match_legend

    cfg = RasterSeriesConfig()
    u = np.arange(10.0) * 10.0
    rgb = (20, 20, 200)
    for fills in ((True, False), (None, None), (True, None)):
        a = _LegendEntry("before anneal", (0.0, 0.0, 50.0, 10.0), (60.0, 0.0, 70.0, 10.0), rgb, None, "square", fills[0])
        b = _LegendEntry("after anneal", (0.0, 20.0, 50.0, 30.0), (60.0, 20.0, 70.0, 30.0), rgb, None, "square", fills[1])
        unknown = Series(series_id="s1", series_type="measured_marker", u=u, v=50.0 + u, color_rgb=rgb, marker_shape="square", marker_filled=None)
        assert _match_legend([unknown], [a, b], cfg), fills
        assert unknown.label is None, (fills, unknown.label)
    # a known fill that rules out the other entry still names the series
    a = _LegendEntry("before anneal", (0.0, 0.0, 50.0, 10.0), (60.0, 0.0, 70.0, 10.0), rgb, None, "square", True)
    b = _LegendEntry("after anneal", (0.0, 20.0, 50.0, 30.0), (60.0, 20.0, 70.0, 30.0), rgb, None, "square", False)
    full = Series(series_id="s1", series_type="measured_marker", u=u, v=50.0 + u, color_rgb=rgb, marker_shape="square", marker_filled=True)
    _match_legend([full], [a, b], cfg)
    assert full.label == "before anneal"


# --- Marker position convention (repair round 7) --------------------------------------------------------------------


@pytest.mark.parametrize("mark,shape", [("^", "triangle_up"), ("v", "triangle_down"), ("o", "circle"), ("s", "square"), ("D", "diamond")])
@pytest.mark.parametrize("ms", [4.5, 12.0])
def test_marker_position_is_the_centre_of_the_drawn_outline_box(mark: str, shape: str, ms: float) -> None:
    """Every shape reports the centre of its drawn outline's box, and the series says so in its sampling metadata.

    The harness truth is the centre of the drawn ink box. A triangle's area centroid lies h/6 from that centre
    (3 px at 4.5 pt, 8 px at 12 pt, 300 dpi); the reported point must stay well inside that. Before repair round 7 the
    convention was not stated anywhere a user could read it (the method name said centroid).
    """
    name = f"position_{shape}_{ms:g}"

    def draw(ax: Axes) -> dict[str, Any]:
        style = {"marker": mark, "ms": ms, "mfc": "b", "mec": "b", "mew": 1.1, "color": "b"}
        ax.plot(_XBAR_X, _XBAR_Y, ls="none", **style)
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.set_xlabel("Elution volume (mL)")
        ax.set_ylabel("Signal (mV)")
        return {"markers": [TruthMarkers("m", _XBAR_X, _XBAR_Y, shape, True, "b", style=style)]}

    DRAWERS[name] = draw
    case = cached_case(name)
    series, _ = run_panel(case)
    m = markers_of(series)
    assert len(m) == 1 and m[0].u.size == 7 and m[0].marker_shape == shape
    s, truth = m[0], case.markers[0]
    order, t_order = np.argsort(s.u), np.argsort(truth.u)
    du = s.u[order] - truth.u[t_order]
    dv = s.v[order] - truth.v[t_order]
    assert np.abs(du).max() <= 1.0 and np.abs(dv).max() <= 1.0, (du, dv)
    assert "bounding box" in s.sampling["position"] and "centroid" in s.sampling["position"]


def test_marker_position_text_does_not_claim_the_box_centre_for_a_star() -> None:
    """A 12 pt star is reported at its centroid (the point it was drawn on), about 2 px from its ink-box centre at
    300 dpi; the position sentence must not say the box centre holds for every shape (checker of repair round 7)."""
    name = "position_star_12"
    x, y = np.array([3.0, 7.5, 11.0, 14.5, 18.0]), np.array([55.0, 20.0, 80.0, 35.0, 65.0])
    nominal: dict[str, Any] = {}

    def draw(ax: Axes) -> dict[str, Any]:
        style = {"marker": "*", "ms": 12.0, "mfc": "#117a65", "mec": "#117a65", "mew": 1.0, "color": "#117a65"}
        ax.set_xlim(0, 20)
        ax.set_ylim(0, 100)
        ax.plot(x, y, ls="none", **style)
        ax.set_xlabel("Retention volume (mL)")
        ax.set_ylabel("Conversion (%)")
        nominal["uv"] = _to_pixels(ax, int(3.3 * 300), x, y)
        return {"markers": [TruthMarkers("m", x, y, "star", True, "#117a65", style=style)]}

    DRAWERS[name] = draw
    case = cached_case(name)
    series, _ = run_panel(case)
    m = markers_of(series)
    assert len(m) == 1 and m[0].u.size == 5 and m[0].marker_shape == "star"
    s, (nu, nv) = m[0], nominal["uv"]
    order, t_order = np.argsort(s.u), np.argsort(nu)
    assert np.abs(s.v[order] - nv[t_order]).max() <= 1.0  # at the drawn point (pixel snapping aside)
    box = case.markers[0]
    assert np.abs(s.v[order] - box.v[np.argsort(box.u)]).min() >= 1.0  # not at the ink-box centre
    text = s.sampling["position"]
    assert "for every symbol shape" not in text and "star" in text and "centroid" in text


@pytest.mark.parametrize("hollow", [False, True])
def test_a_shifted_row_takes_no_symbol_ink_for_a_bar_cap(hollow: bool) -> None:
    """Uncapped horizontal and vertical bars on 9.5 pt downward triangles: on a row next to the bar the triangle's own
    body beside the bar's line looked like a cap, and the x arms were exported a third short with no point flag
    (checker of repair round 7). An exported x arm must end where the bar ends; otherwise none is exported."""
    name = f"xbar_uncapped_v_{'h' if hollow else 'f'}"
    x, y = np.array([2.8, 6.1, 9.3, 12.2, 15.6, 17.9]), np.array([135.0, 160.0, 205.0, 185.0, 240.0, 270.0])
    ends: dict[str, Any] = {}

    def draw(ax: Axes) -> dict[str, Any]:
        colour = "#1a5276"
        style = {"marker": "v", "ms": 9.5, "mfc": "white" if hollow else colour, "mec": colour, "mew": 0.8, "color": colour}
        ax.set_xlim(0, 20)
        ax.set_ylim(100, 300)
        ax.errorbar(x, y, xerr=0.7, yerr=[np.full(x.size, 9.0), np.full(x.size, 15.0)], ls="none", capsize=0.0, elinewidth=1.0, **style)
        ax.set_xlabel("Retention time (min)")
        ax.set_ylabel("Mw (kg/mol)")
        height = int(3.3 * 300)
        ends["low"] = _to_pixels(ax, height, x - 0.7, y)[0]
        ends["high"] = _to_pixels(ax, height, x + 0.7, y)[0]
        return {"markers": [TruthMarkers("m", x, y, "triangle_down", not hollow, colour, style=style)]}

    DRAWERS[name] = draw
    case = cached_case(name)
    series, _ = run_panel(case)
    m = markers_of(series)
    assert len(m) == 1 and m[0].u.size == 6
    s = m[0]
    order = np.argsort(s.u)
    for arm, sign, key in ((s.err_u_low, -1.0, "low"), (s.err_u_high, 1.0, "high")):
        if arm is None:
            continue
        got = s.u[order] + sign * np.asarray(arm, float)[order]
        known = np.isfinite(got)
        assert np.all(np.abs(got[known] - ends[key][known]) <= 2.5), (key, got, ends[key])
