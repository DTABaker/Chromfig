"""Tests of the figure-type rules and of the census evaluator.

Known answers come from the rule tables in docs/DEFINITIONS.md, from hand-computed slopes and
from the benchmark generator, whose truth records carry series coordinates and expected classes.
Census tests use the ``dev`` split only; hold-out entries are never read here.
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pytest

from chromfig.benchmark import census_classify as cc
from chromfig.benchmark import generate as gen
from chromfig.classify import ClassifyConfig, _is_trace as cc_is_trace, classify_figure, classify_panel, normalise_title, title_role
from chromfig.flags import make_flag
from chromfig.models import Axis, AxisCalibration, Classification, FigureCandidate, Panel, Series, Tick

ROOT = Path(__file__).resolve().parents[2]
TEST_PDFS = ROOT / "data"
FULL_SET = ROOT.parent.parent.parent / "Dataset Papers" / "Full-Set"


# --- Builders -------------------------------------------------------------------------------


def make_axis(
    orientation: str = "x",
    title: Optional[str] = None,
    *,
    ticks: Sequence[float] = (1.0, 2.0, 3.0),
    conf: Optional[float] = None,
    scale: Optional[str] = "linear",
    limits: Optional[tuple[float, float]] = (0.0, 100.0),
    role: str = "primary",
    log_quantity: bool = False,
    start: float = 0.0,
    end: float = 100.0,
    pos: float = 0.0,
) -> Axis:
    tick_list = [Tick(pos=float(i), label=str(v), value=float(v)) for i, v in enumerate(ticks)]
    calibration = None if scale is None else AxisCalibration(scale=scale, slope=1.0, intercept=0.0, method="test")
    return Axis(
        orientation=orientation,
        side="bottom" if orientation == "x" else "left",
        role=role,
        ticks=tick_list,
        title_raw=title,
        title_source=None if title is None else "ocr",
        title_conf=conf,
        calibration=calibration,
        limits=limits,
        is_log_quantity=log_quantity,
        line_start=start,
        line_end=end,
        line_pos=pos,
    )


def make_panel(x_title: Optional[str], y_title: Optional[str], *series: Series, panel_id: str = "main", **kwargs: Any) -> Panel:
    return Panel(panel_id=panel_id, axes=[make_axis("x", x_title), make_axis("y", y_title)], series=list(series), **kwargs)


def make_cand(caption: str = "", mentions: Sequence[str] = (), number: str = "3", is_scheme: bool = False) -> FigureCandidate:
    return FigureCandidate(
        figure_key=f"p001_fig{number}",
        pdf_path="test.pdf",
        page_number=1,
        page_size_pt=(600.0, 800.0),
        bbox_pt=(0.0, 0.0, 100.0, 100.0),
        figure_label=f"Fig. {number}",
        figure_number=number,
        caption=caption,
        mentions=list(mentions),
        is_scheme=is_scheme,
    )


def markers(elution: Sequence[float], mass: Sequence[float], *, label: Optional[str] = None, sid: str = "s") -> Series:
    """A measured-marker series of molar mass against elution with calibrated values."""
    x, y = np.asarray(elution, dtype=float), np.asarray(mass, dtype=float)
    return Series(sid, "measured_marker", u=x * 2.0, v=500.0 - y * 1e-3, x=x, y=y, label=label)


def trace(sid: str = "t", *, role: str = "primary", kind: str = "continuous_curve", center: float = 100.0, height: float = 300.0, n: int = 200) -> Series:
    """A Gaussian peak trace in pixels; the apex has the smallest ``v``."""
    u = np.arange(n, dtype=float)
    v = 500.0 - height * np.exp(-0.5 * ((u - center) / 15.0) ** 2)
    return Series(sid, kind, u=u, v=v, x=u, y=500.0 - v, y_axis_role=role)


# Hand-built series families on an elution axis 0-100 (limits of make_axis), M from 1e3 to 1e5.
MASSES = (1e3, 1e4, 1e5)
SEC_ELUTION = (60.0, 50.0, 40.0)  # higher M elutes earlier
LAC_ELUTION = (40.0, 50.0, 60.0)  # higher M elutes later
CRITICAL_ELUTION = (50.0, 50.05, 50.1)  # near-vertical


def contrast_series(*labels: Optional[str]) -> list[Series]:
    """SEC-like, critical and adsorption-like series, with optional labels."""
    columns = (SEC_ELUTION, CRITICAL_ELUTION, LAC_ELUTION)
    return [markers(c, MASSES, sid=f"s{i}", label=labels[i] if i < len(labels) else None) for i, c in enumerate(columns)]


def em_panel(*series: Series, panel_id: str = "main") -> Panel:
    return make_panel("Elution volume (mL)", "Molar mass (g/mol)", *series, panel_id=panel_id)


# --- Roles ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "title, role",
    [
        ("Elution Volume (mL)", "EV"),
        ("elution volume [mL]", "EV"),
        ("Retention volume (mL)", "EV"),
        ("SEC Elution volume (mL)", "EV"),
        ("elution volume, Ve )ml)", "EV"),
        ("Elution volume, Ve (ml)", "EV"),
        ("Ev (mL)", "EV"),
        ("V_e (mL)", "EV"),
        ("t_e / min", "ET"),
        ("t_E (min)", "ET"),
        ("RT (sec)", "ET"),
        ("RT(x 10^1 min)", "ET"),
        ("Rt (min)", "ET"),
        ("retention time [min]", "ET"),
        ("Time (minutes)", "TIME"),
        ("min", "TIME"),
        ("Molar mass (g/mol)", "M"),
        ("Molar Mass (g/mole)", "M"),
        ("molar mass [g · mol-1]", "M"),
        ("M_p / (g/mol)", "M"),
        ("Mp [kg/mol]", "M"),
        ("log10(MP)", "M"),
        ("log M", "M"),
        ("logM", "M"),
        ("M", "M"),
        ("IVI", "M"),
        ("(g/mol)", "M"),
        ("detector response (a.u.)", "R"),
        ("ELSD detector resonse (a. u.)", "R"),
        ("rel. UV intensity [%]", "R"),
        ("A_260 (a. u.)", "R"),
        ("UV280 Response", "R"),
        ("HPLC-UV signal @ 254 nm", "R"),
        ("adsorbance [a.u.]", "R"),
        ("NMR intensity", "R"),
        ("m/z", "MZ"),
        ("M/Z", "MZ"),
        ("ppm (t1)", "PPM"),
        ("1H-NMR (ppm)", "PPM"),
        ("Wavenumbers (cm-1)", "WN"),
        ("wi", "W"),
        ("w_i (%)", "W"),
        ("dw/dlog M", "W"),
        ("mol-%", "COMP"),
        ("MTBE (wt%)", "COMP"),
        ("TCB content [% v/v]", "COMP"),
        ("V_THF / V_total", "COMP"),
        ("K", "K"),
        ("N", "N"),
        ("n", "N"),
        ("m", "N"),
        ("Temperature [°C]", "TEMP"),
        ("Mw/Mn", "DISP"),
        ("Conversion (%)", "CONV"),
        ("ln([M]0/[M])", "CONV"),
        ("Product #", "UNK"),
        ("<R_g^2>", "UNK"),
    ],
)
def test_title_roles_for_printed_forms(title: str, role: str) -> None:
    assert title_role(title) == (role, False)


@pytest.mark.parametrize(
    "garbled, role",
    [
        ("Elutlon volurne (mL)", "EV"),
        ("Retentiun time", "ET"),
        ("Detectcr resporse", "R"),
        ("Molecu1ar weight", "M"),
        ("Inlensitv", "R"),
        ("E1ution volume (mL)", "EV"),
    ],
)
def test_title_roles_repair_garbled_ocr_words(garbled: str, role: str) -> None:
    assert title_role(garbled) == (role, True)


@pytest.mark.parametrize(
    "title, role",
    [
        ("Retention tirre (min)", "ET"),
        ("Elution tlme [min]", "ET"),
        ("R, (min)", "ET"),
        ("m fz", "MZ"),
        ("m Iz", "MZ"),
        ("Elution", "EV"),
        ("Volume (mL)", "EV"),
        ("[M+K+Na]*?", "UNK"),
        ("M+H", "UNK"),
    ],
)
def test_title_roles_for_real_ocr_forms(title: str, role: str) -> None:
    assert title_role(title)[0] == role


@pytest.mark.parametrize("title", ["Solution volume (mL)", "Dilution volume (mL)", "Detection time (min)", "Evolution time (min)"])
def test_repair_leaves_correctly_spelled_lookalikes_alone(title: str) -> None:
    role, repaired = title_role(title)
    assert not repaired and role != "EV" and role != "ET"


@pytest.mark.parametrize(
    "title, role",
    [
        # Lost subscript forms of the elution symbol keep the ET role.
        ("te / min", "ET"),
        ("te/ min", "ET"),
        ("te min", "ET"),
        ("tE (min)", "ET"),
        ("te (min)", "ET"),
        ("tR (min)", "ET"),
        # Forms that lost the subscript letter entirely are bare time, and so are bare units.
        ("t /min", "TIME"),
        ("t min", "TIME"),
        ("t. min", "TIME"),
        ("t_/ min", "TIME"),
        ("t, (min)", "TIME"),
        ("tz (min)", "TIME"),
        ("min", "TIME"),
        ("(min)", "TIME"),
        ("(sec)", "TIME"),
        ("Time (h)", "TIME"),
        # V_e with the subscript lost.
        ("V (mL)", "EV"),
        ("V. (mL)", "EV"),
        ("V, mL", "EV"),
        ("V / mL", "EV"),
        ("V[ml]", "EV"),
        ("UV (mL)", "R"),  # the detector, not a volume
        ("V", "UNK"),  # no unit: too little to say
        # OCR forms of m/z; Mz stays an average molar mass.
        ("mz", "MZ"),
        ("m z", "UNK"),
        ("yested a units mz", "MZ"),
        ("Mz (g/mol)", "M"),
        ("MZ", "M"),
        # Single letters.
        ("M", "M"),
        ("N", "N"),
        ("n", "N"),
        ("m", "N"),
        ("K", "K"),
        ("r", "UNK"),
        ("%", "COMP"),
    ],
)
def test_title_roles_for_forms_after_subscript_loss(title: str, role: str) -> None:
    assert title_role(title)[0] == role


@pytest.mark.parametrize("title", ["1309.78 ln", "1295.75 ln", "2451", "2,451", "250 nm"])
def test_numbers_are_not_titles(title: str) -> None:
    assert title_role(title) == ("NONE", False)


@pytest.mark.parametrize("title", ["13C NMR", "2θ (deg)", "1H-NMR (ppm)"])
def test_titles_starting_with_digits_stay_titles(title: str) -> None:
    assert title_role(title)[0] != "NONE"


def test_number_title_counts_as_absent_with_a_note() -> None:
    panel = Panel("main", axes=[make_axis("x", "1309.78 ln", ticks=()), make_axis("y", None)], series=[trace()])
    result = classify_panel(panel, make_cand("Fig. 13. MALDI-TOF-MS of a sample."))
    assert result.subtype == "mass_spectrum" and any("a number, not a title" in e for e in result.evidence)


def test_low_confidence_titles_count_as_absent_unless_the_match_is_distinctive() -> None:
    assert title_role("M,", conf=45.0) == ("NONE", False)  # a short symbol match is not trusted
    assert title_role("RT (sec)", conf=45.0) == ("NONE", False)
    assert title_role("nas 5", conf=46.0) == ("NONE", False)  # junk: no match at all
    assert title_role("M,", conf=75.0) == ("M", False)
    assert title_role("Elution volume (mL)", conf=45.0) == ("EV", False)  # distinctive words survive
    assert title_role("log10(Mp)", conf=58.0) == ("M", False)
    cfg = ClassifyConfig(min_title_conf=30.0)
    assert title_role("M,", conf=45.0, cfg=cfg) == ("M", False)
    strict = ClassifyConfig(low_conf_min_match_length=99)
    assert title_role("Elution volume (mL)", conf=45.0, cfg=strict) == ("NONE", False)


def test_normalisation_removes_multiplier_and_marks() -> None:
    assert normalise_title("M x 10^-3 (g/mol)") == "M (g/mol)"
    assert normalise_title("M_p / (g/mol)") == "Mp / (g/mol)"
    assert normalise_title("A–B") == "A-B"


def test_tick_values_never_assign_a_role() -> None:
    panel = Panel("main", axes=[make_axis("x", "Elution volume (mL)"), make_axis("y", None, ticks=(1e3, 1e4, 1e5), scale="log10", limits=(1e3, 1e5))])
    result = classify_panel(panel, make_cand("A plot."))
    assert result.label == "uncertain" and result.subtype == "U7"


# --- Routing table --------------------------------------------------------------------------


def continuous() -> Series:
    return trace()


def sparse_markers() -> Series:
    return Series("m", "measured_marker", u=np.arange(5.0), v=np.arange(5.0))


ROUTES = [
    ("R1_two_elution", "SEC elution volume (mL)", "HPLC elution volume (mL)", [], "", "other", "contour_2d"),
    ("R1_elution_time_vs_bare_time", "Elution volume (mL)", "Time (min)", [], "", "other", "contour_2d"),
    ("R1_ppm_vs_min", "ppm", "min", [], "", "other", "contour_2d"),
    ("R1_ppm_ppm", "ppm", "ppm (f2)", [], "", "other", "contour_2d"),
    ("R1_wavenumber_time", "Wavenumber (cm-1)", "Elution time (min)", [], "", "other", "contour_2d"),
    ("R2_molar_mass_contour", "Molar mass (g/mol)", "Elution time (min)", [], "2D contour plot of the blend.", "other", "contour_2d"),
    ("R2_cosy", "ppm", None, [], "1H-1H COSY spectrum.", "other", "contour_2d"),
    ("R3_mz", "m/z", "Relative intensity (%)", [continuous], "", "other", "mass_spectrum"),
    ("R4_ppm", "1H-NMR (ppm)", None, [continuous], "", "other", "nmr"),
    ("R4_wavenumber", "Wavenumber (cm-1)", "Transmittance (%)", [continuous], "", "other", "ftir"),
    ("R5_mwd_ordinate", "log M", "wi", [continuous], "", "other", "mwd"),
    ("R6_mmd_wording", "M", "Intensity", [continuous], "Molar mass distributions of the blends.", "other", "mwd"),
    ("R6_chromatogram_wording", "log M", "Detector response (a.u.)", [continuous], "Chromatograms of the fractions.", "chromatogram", "calibrated_x"),
    ("R6_no_wording", "log M", "Detector response (a.u.)", [continuous], "A plot of the data.", "uncertain", "U4"),
    ("R7_chromatogram", "Elution volume (mL)", "RI signal (mV)", [continuous], "", "chromatogram", None),
    ("R7_bare_time", "Time (minutes)", "ELSD response (a.u.)", [continuous], "", "chromatogram", None),
    ("R7_time_with_kinetics", "Time (min)", "UV signal (a.u.)", [continuous], "Kinetics of the reaction.", "uncertain", "U5"),
    ("R8_dense_no_ordinate", "Retention time (min)", None, [continuous], "", "chromatogram", None),
    ("R8_sparse_no_ordinate", "Retention time (min)", None, [sparse_markers], "", "uncertain", "U7"),
    ("R9_chrom_caption", None, "RI signal (mV)", [continuous], "SEC traces of the polymers.", "chromatogram", None),
    ("R9_no_caption", None, "RI signal (mV)", [continuous], "", "uncertain", "U7"),
    ("R9_two_untitled_numeric_axes", None, None, [continuous], "UV chromatograms and NMR contour plots.", "uncertain", "U7"),
    # Changed in the last repair round (classify-7 residual): a peak-shaped curve read against the composition axis
    # is not a detector trace; the chromatogram needs its trace on a response axis (test_r10_*).
    ("R10_trace_with_composition", "Elution volume (mL)", "mol-%", [continuous, sparse_markers], "", "uncertain", "U6"),
    ("R10_markers_only", "Elution volume (mL)", "mol-%", [sparse_markers], "", "uncertain", "U6"),
    ("R12_chain_length_calibration", "t_e / min", "N", [sparse_markers], "Calibration of the column with oligomers.", "other", "calibration_curve"),
    ("R12_chain_length_no_wording", "t_e / min", "N", [sparse_markers], "A plot.", "uncertain", "U6"),
    ("R13_conversion_time", "Time (h)", "Conversion (%)", [sparse_markers], "", "other", "kinetics"),
    ("R13_mass_conversion", "Conversion (%)", "M_n (kg/mol)", [sparse_markers], "", "other", "kinetics"),
    ("R13_time_mass_kinetic", "Time (h)", "M_n (kg/mol)", [sparse_markers], "Kinetic study of the polymerization.", "other", "kinetics"),
    ("R13_time_mass_bare", "Time (h)", "M_n (kg/mol)", [sparse_markers], "Mn data.", "uncertain", "U5"),
    ("R14_composition", "V_THF / V_total", "Elution volume (mL)", [sparse_markers], "", "other", "retention_vs_composition"),
    ("R14_temperature", "Temperature [°C]", "Elution volume (mL)", [sparse_markers], "", "other", "retention_vs_temperature"),
    ("R14_condition_map", "Temperature [°C]", "Chemical Composition (%)", [sparse_markers], "", "other", "condition_map"),
    ("R15_chain_length", "K", "N", [sparse_markers], "", "other", "retention_vs_chain_length"),
    ("R15_named_diagram", "K", "N", [sparse_markers], "Critical diagram from the simulations.", "uncertain", "U8"),
    ("R16_xy", "recycle delay [s]", "NMR intensity", [sparse_markers], "", "other", "xy"),
    ("U7_unknown_with_elution", "Elution volume (mL)", "wt_cyclic", [sparse_markers], "", "uncertain", "U7"),
    ("U8_named_with_composition_axis", "THF (vol%)", "Molar mass (g/mol)", [sparse_markers], "Critical diagram of PS.", "uncertain", "U8"),
    ("U8_named_with_unknown_axis", "Foo", "Bar", [sparse_markers], "Critical diagram of PS.", "uncertain", "U8"),
]


@pytest.mark.parametrize("case", ROUTES, ids=[r[0] for r in ROUTES])
def test_routing_rows(case: tuple[Any, ...]) -> None:
    _, x_title, y_title, builders, caption, label, subtype = case
    panel = make_panel(x_title, y_title, *(b() for b in builders))
    result = classify_panel(panel, make_cand(caption))
    assert (result.label, result.subtype) == (label, subtype), result.evidence
    assert all(isinstance(e, str) and e for e in result.evidence)
    assert any(e.startswith("rule:") for e in result.evidence) and any(e.startswith("roles:") for e in result.evidence)


def test_r9_untitled_axes_need_a_trace_and_no_numeric_y_scale() -> None:
    caption = "SEC traces of the polymers."
    no_y_numbers = Panel("main", axes=[make_axis("x", None), make_axis("y", None, ticks=())], series=[trace()])
    assert classify_panel(no_y_numbers, make_cand(caption)).label == "chromatogram"
    no_trace = Panel("main", axes=[make_axis("x", None), make_axis("y", None, ticks=())], series=[sparse_markers()])
    assert classify_panel(no_trace, make_cand(caption)).subtype == "U7"
    # R9 reads the CHROM word in the panel's clause, so another panel's caption text does not count.
    other_clause = make_panel(None, "RI signal (mV)", trace(), panel_id="b")
    cand = make_cand("Fig. 3. (a) SEC traces of the polymers; (b) something else.")
    assert classify_panel(other_clause, cand).subtype == "U7"


@pytest.mark.parametrize(
    "x_title, y_title, y_ticks, expected",
    [
        ("ppm", "ppm (f2)", (1.0, 2.0, 3.0), ("other", "contour_2d")),
        ("ppm", "ppm (f2)", (), ("other", "nmr")),  # a neighbouring ppm title read as the y title of a 1D spectrum
        ("Wavenumber (cm-1)", "Time (min)", (), ("other", "ftir")),
        ("Elution volume (mL)", "HPLC elution volume (mL)", (), ("uncertain", "U7")),  # falls through without a second dimension
        ("min", "min", (10.0, 12.0, 14.0), ("other", "contour_2d")),  # two time axes with numbers: a 2D map (LCxLC, or ppm misread)
        ("min", "min", (), ("other", "xy")),  # one time title is a neighbour's, misread: no second dimension
    ],
)
def test_contour_rule_needs_numeric_ticks_on_both_axes(x_title: str, y_title: str, y_ticks: Sequence[float], expected: tuple[str, str]) -> None:
    panel = Panel("main", axes=[make_axis("x", x_title), make_axis("y", y_title, ticks=y_ticks)], series=[trace()])
    result = classify_panel(panel, make_cand())
    assert (result.label, result.subtype) == expected, result.evidence


@pytest.mark.parametrize(
    "x_title, y_title, caption, expected",
    [
        (None, None, "Expanded 2-dimensional 1H-1H COSY NMR of the polymer.", ("other", "contour_2d")),
        ("mol)", None, "2D LC/SEC plots of the polymers.", ("other", "contour_2d")),
        (None, None, "Two-dimensional contour map of the blend.", ("other", "contour_2d")),
        (None, None, "2D-LC traces of the blend.", ("chromatogram", None)),  # chromatogram wording: R9, not a map
        (None, None, "SEC traces of the polymers.", ("chromatogram", None)),  # R9, no 2D wording; no numeric y ticks
    ],
)
def test_unreadable_axes_with_two_dimensional_wording(x_title: Optional[str], y_title: Optional[str], caption: str, expected: tuple[Any, Any]) -> None:
    panel = Panel("main", axes=[make_axis("x", x_title), make_axis("y", y_title, ticks=())], series=[trace()])
    result = classify_panel(panel, make_cand(caption))
    assert (result.label, result.subtype) == expected, result.evidence


def test_unreadable_axes_with_contour_wording_need_numeric_ticks() -> None:
    panel = Panel("main", axes=[make_axis("x", None, ticks=()), make_axis("y", None, ticks=())], series=[trace()])
    result = classify_panel(panel, make_cand("2D LC/SEC plot of the blend."))
    assert result.subtype != "contour_2d"


@pytest.mark.parametrize(
    "x_title, y_title, caption, expected",
    [
        ("M", "IM", "Fig. 13. MMD and chemical composition of EO-PO-EO 1900.", ("other", "mwd")),
        ("log M", "S So", "Molecular weight distributions of the blends.", ("other", "mwd")),
        ("M", "IM", "A plot of the data.", ("uncertain", "U7")),
        ("M", "Radius of gyration (nm)", "Molar mass distributions of the blends.", ("uncertain", "U7")),  # a real, unknown ordinate
    ],
)
def test_molar_mass_axis_with_unknown_ordinate_needs_distribution_wording(x_title: str, y_title: str, caption: str, expected: tuple[str, str]) -> None:
    panel = make_panel(x_title, y_title, trace())
    result = classify_panel(panel, make_cand(caption))
    assert (result.label, result.subtype) == expected, result.evidence


@pytest.mark.parametrize(
    "x_title, y_title, caption, expected",
    [
        ("AP", "UV absorbance (AU)", "Chromatogram of the sample; retention times are given.", ("chromatogram", None)),  # garbled x title
        ("Af", "RI signal (mV)", "SEC traces.", ("chromatogram", None)),
        ("Wavelength (nm)", "Absorbance", "UV-vis traces of the aliquots.", ("other", "xy")),  # a real title that is not an elution axis
        ("AP", "UV absorbance (AU)", "A plot.", ("other", "xy")),  # no chromatogram wording
    ],
)
def test_garbled_x_title_with_response_axis_and_chromatogram_wording(x_title: str, y_title: str, caption: str, expected: tuple[Any, Any]) -> None:
    panel = make_panel(x_title, y_title, trace())
    result = classify_panel(panel, make_cand(caption))
    assert (result.label, result.subtype) == expected, result.evidence


def test_elution_axis_with_unknown_ordinate_title_needs_trace_and_chromatogram_wording() -> None:
    with_words = classify_panel(make_panel("te (min)", "Viscosity", trace()), make_cand("LCCC chromatograms of the samples."))
    assert with_words.label == "chromatogram"
    no_words = classify_panel(make_panel("te (min)", "Viscosity", trace()), make_cand("A plot of the data."))
    assert no_words.subtype == "U7"
    markers_only = classify_panel(make_panel("te (min)", "Viscosity", sparse_markers()), make_cand("LCCC chromatograms of the samples."))
    assert markers_only.subtype == "U7"


def test_fragment_ordinate_title_counts_like_a_missing_one() -> None:
    # A title of at most three letters ("S So") says nothing about the axis: rule R8 treats it like NONE.
    peak = classify_panel(make_panel("te (min)", "S So", trace()), make_cand("A plot of the data."))
    assert peak.label == "chromatogram" and "rule:R8" in peak.evidence
    no_trace = classify_panel(make_panel("te (min)", "S So", sparse_markers()), make_cand("A plot."))
    assert no_trace.subtype == "U7"
    # The same holds for an absent title.
    untitled = classify_panel(make_panel("te (min)", None, trace()), make_cand("A plot of the data."))
    assert untitled.label == "chromatogram"


def test_elution_axis_with_untitled_ordinate_needs_a_trace_or_no_numeric_scale() -> None:
    line = Series("l", "continuous_curve", u=np.arange(100.0), v=np.arange(100.0))
    with_scale = Panel("main", axes=[make_axis("x", "Elution volume (mL)"), make_axis("y", None)], series=[line])
    assert classify_panel(with_scale, make_cand()).subtype == "U7"  # numeric y ticks and a monotonic line: maybe a critical diagram
    peak = Panel("main", axes=[make_axis("x", "Elution volume (mL)"), make_axis("y", None)], series=[trace()])
    assert classify_panel(peak, make_cand()).label == "chromatogram"
    no_scale = Panel("main", axes=[make_axis("x", "Elution volume (mL)"), make_axis("y", None, ticks=())], series=[line])
    assert classify_panel(no_scale, make_cand()).label == "chromatogram"  # untitled, no numbers: a fragment of a trace


@pytest.mark.parametrize(
    "x_title, y_title, caption, mentions, expected, promoted",
    [
        # Molar mass: elution or critical wording, or a named figure, settles it; a chromatogram word does not.
        # Read as elution, but an inferred elution axis cannot carry an unnamed critical diagram (3.5): uncertain.
        ("t /min", "M, (g/mol)", "Elution time (te) dependence of the peak molar mass at different mobile phase compositions.", ("CAP of linear PS.",), ("uncertain", "U1"), True),
        ("(min)", "Mw (kg/mol)", "Mw vs tE plots of PS at the CAP of PS.", (), ("uncertain", "U1"), True),
        ("t min", "M", "Critical diagram of PS on silica.", (), ("critical_diagram", "named"), True),
        ("t min", "M", "SEC calibration curve of PS standards.", (), ("other", "calibration_curve"), True),
        ("t min", "M", "Traces and molar masses of the polymers.", (), ("uncertain", "U5"), False),
        ("min", "Mn (g/mol)", "Molar mass of the polymers.", (), ("uncertain", "U5"), False),
        # Kinetic wording or a time axis in hours keeps the bare-time rows.
        ("min", "Mn (g/mol)", "Kinetics of the polymerization; elution at the critical point.", (), ("other", "kinetics"), False),
        ("Time (h)", "Mn (g/mol)", "Elution at the critical point of PS.", (), ("uncertain", "U5"), False),
        # Unreadable partner: chromatogram wording counts as well; hours and kinetics still block.
        ("Time minutes)", None, "Selected chemigrams of sample 4.", (), ("chromatogram", None), True),
        ("time [min]", None, "NMR elution of the blend components.", (), ("chromatogram", None), True),
        ("min", None, "Traces of the samples.", (), ("chromatogram", None), True),
        ("min", None, "A plot of the data.", (), ("uncertain", "U7"), False),
        ("min", None, "Kinetic traces of the reaction.", (), ("uncertain", "U7"), False),
    ],
)
def test_bare_time_axis_is_read_as_elution_only_when_the_figure_settles_it(
    x_title: str, y_title: Optional[str], caption: str, mentions: tuple[str, ...], expected: tuple[Any, Any], promoted: bool
) -> None:
    panel = make_panel(x_title, y_title, trace() if y_title is None else markers(SEC_ELUTION, MASSES, sid="m"))
    if y_title is None:
        panel.axis("y").ticks = []
    result = classify_panel(panel, make_cand(caption, mentions))
    assert (result.label, result.subtype) == expected, result.evidence
    assert any("time_axis_read_as_elution" in e for e in result.evidence) == promoted, result.evidence


def test_output_labels_are_declared() -> None:
    from chromfig.models import CLASS_LABELS

    for case in ROUTES:
        assert case[5] in CLASS_LABELS


def test_no_axes_and_schemes_are_other() -> None:
    assert classify_panel(Panel("main"), make_cand()).subtype == "scheme"
    panel = make_panel("Elution volume (mL)", "Detector response (a.u.)", trace())
    result = classify_panel(panel, make_cand("Scheme of the synthesis.", is_scheme=True))
    assert (result.label, result.subtype) == ("other", "scheme")


def test_axes_without_printed_numbers_are_schematic() -> None:
    panel = Panel("main", axes=[make_axis("x", "Retention volume", ticks=()), make_axis("y", "log M", ticks=())])
    assert classify_panel(panel, make_cand("Scheme of LC modes.")).subtype == "schematic"


def test_unreadable_tick_labels_do_not_count_as_absent() -> None:
    x_axis = make_axis("x", "Elution volume (mL)", ticks=())
    x_axis.ticks = [Tick(pos=1.0, label="l0?"), Tick(pos=2.0, label="2?")]  # printed, not parsed
    panel = Panel("main", axes=[x_axis, make_axis("y", "RI signal", ticks=())], series=[trace()])
    assert classify_panel(panel, make_cand()).label == "chromatogram"
    flagged = make_axis("x", "Elution volume (mL)", ticks=())
    flagged.flags.append(make_flag("tick_labels_unreadable", scope="axis"))
    panel = Panel("main", axes=[flagged, make_axis("y", "RI signal", ticks=())], series=[trace()])
    assert classify_panel(panel, make_cand()).label == "chromatogram"


def test_tick_marks_without_labels_are_not_a_schematic() -> None:
    x_axis = make_axis("x", None, ticks=())
    x_axis.ticks = [Tick(pos=float(i)) for i in range(5)]  # tick marks, no label could be read
    panel = Panel("main", axes=[x_axis, make_axis("y", "detector", ticks=())], series=[trace()])
    result = classify_panel(panel, make_cand())
    assert result.label == "uncertain" and result.subtype == "U7"


def test_caption_only_mass_spectrum_needs_mz_sized_ticks() -> None:
    caption = "Fig. 9 (a) LC-ESI-TOF-MS of polymer-2a. (b) Isotopic pattern of a doubly charged species."
    small = Panel("a", axes=[make_axis("x", None, ticks=(0.0, 5.0, 10.0, 15.0)), make_axis("y", None)], series=[trace()])
    assert classify_panel(small, make_cand(caption)).label == "uncertain"
    large = Panel("a", axes=[make_axis("x", None, ticks=(1000.0, 2000.0)), make_axis("y", None)], series=[trace()])
    assert classify_panel(large, make_cand(caption)).subtype == "mass_spectrum"
    inset = Panel("a", axes=[make_axis("x", None, ticks=()), make_axis("y", "%")], series=[trace()])
    assert classify_panel(inset, make_cand("Fig. 12 (a) MALDI-TOF MS of the first fraction. (b) Expansion.")).subtype == "mass_spectrum"


def test_caption_only_mass_spectrum_reads_the_panel_clause() -> None:
    caption = "Fig. 9 (a) UV detection of polymer-2a. (b) MALDI-TOF MS of the same sample."
    panel_a = Panel("a", axes=[make_axis("x", None, ticks=(1000.0, 2000.0)), make_axis("y", None)], series=[trace()])
    assert classify_panel(panel_a, make_cand(caption)).label == "uncertain"
    panel_b = Panel("b", axes=[make_axis("x", None, ticks=(1000.0, 2000.0)), make_axis("y", None)], series=[trace()])
    assert classify_panel(panel_b, make_cand(caption)).subtype == "mass_spectrum"


def test_bar_chart_needs_non_numeric_x_labels() -> None:
    x_axis = make_axis("x", "Sample", ticks=())
    x_axis.ticks = [Tick(pos=float(i), label=name) for i, name in enumerate(("A", "B", "C"))]
    panel = Panel("main", axes=[x_axis, make_axis("y", "Recovery (%)")])
    assert classify_panel(panel, make_cand()).subtype == "bar_chart"


def category_axis(title: Optional[str], n_ticks: int, values: Sequence[float] = ()) -> Axis:
    """An x axis with tick marks whose labels were not read (the category names went to the title)."""
    axis = make_axis("x", title, ticks=values)
    if not values:
        axis.ticks = [Tick(pos=float(10 * i)) for i in range(n_ticks)]
        axis.calibration = None
    return axis


def test_category_labels_read_as_the_title_give_a_bar_chart() -> None:
    # The labels PS-1..PS-6 under six bars arrive as one title line and the ticks carry no label.
    panel = Panel("main", axes=[category_axis("PS-1 PS-2 PS-3 PS-4 PS-5 PS-6", 6), make_axis("y", "Recovery (%)")])
    result = classify_panel(panel, make_cand())
    assert (result.label, result.subtype) == ("other", "bar_chart"), result.evidence
    assert "category_labels_read_as_title" in result.evidence
    assert any(f.code == "unsupported_plot_type" and f.details.get("subtype") == "bar_chart" for f in panel.flags)
    # Tick marks bounding the categories (one more mark than labels) still count.
    assert classify_panel(Panel("main", axes=[category_axis("A B C", 4), make_axis("y", "Yield")]), make_cand()).subtype == "bar_chart"


@pytest.mark.parametrize(
    "title, n_ticks, values",
    [
        ("Sample", 6, ()),  # one word: an ordinary unknown title
        ("PS-1 PS-2 PS-3", 8, ()),  # word count does not match the tick marks
        ("Radius of gyration", 3, (1.0, 2.0, 3.0)),  # a numeric axis is never a category axis
        ("Retention time (min)", 3, ()),  # a title with a role is a title
    ],
)
def test_category_title_needs_one_word_per_tick_and_no_numbers(title: str, n_ticks: int, values: Sequence[float]) -> None:
    panel = Panel("main", axes=[category_axis(title, n_ticks, values), make_axis("y", "Recovery (%)")])
    assert classify_panel(panel, make_cand()).subtype != "bar_chart"


@pytest.mark.parametrize(
    "title, quantity, expected",
    [
        ("m1z", "m/z", ("other", "mass_spectrum")),  # OCR reading of m/z that no title pattern knows, mapped by textparse
        ("m t z", "m/z", ("other", "mass_spectrum")),
        ("m1z", None, ("other", "xy")),  # without the parsed quantity the title is unknown
        ("Mz (g/mol)", "m/z", ("uncertain", "U4")),  # a matched title (z-average molar mass) keeps its role
    ],
)
def test_mass_spectrum_axis_from_the_parsed_quantity(title: str, quantity: Optional[str], expected: tuple[str, str]) -> None:
    x_axis = make_axis("x", title, ticks=(1000.0, 2000.0, 3000.0))
    x_axis.quantity = quantity
    panel = Panel("main", axes=[x_axis, make_axis("y", "Intens. [a.u.]")], series=[trace()])
    result = classify_panel(panel, make_cand("Spectrum of the sample."))
    assert (result.label, result.subtype) == expected, result.evidence


def test_unsupported_flags_of_the_pipeline_gates_are_kept() -> None:
    # A stick-spectrum flag set by the pipeline survives a re-classification; the classifier's own flag does not.
    panel = make_panel("Elution volume (mL)", "RI signal (mV)", trace())
    panel.flags.append(make_flag("unsupported_plot_type", scope="panel", subtype="stick_spectrum"))
    panel.flags.append(make_flag("unsupported_plot_type", scope="panel", subtype="contour_2d"))
    classify_panel(panel, make_cand())
    assert [f.details.get("subtype") for f in panel.flags if f.code == "unsupported_plot_type"] == ["stick_spectrum"]


def test_untitled_ordinate_without_numbers_and_many_markers_is_a_chromatogram() -> None:
    # A chromatogram drawn with symbols: markers of several traces pooled into one series, with gaps
    # and no single peak shape. Without numbers on the untitled axis it cannot be a molar-mass axis.
    # Here: 36 markers on one flank only (the rest of the peak lost), with a gap, so no peak shape.
    u = np.concatenate([np.linspace(0.0, 200.0, 18), np.linspace(450.0, 700.0, 18)])
    pooled = Series("s1", "measured_marker", u=u, v=np.linspace(700.0, 100.0, 36))
    no_numbers = Panel("main", axes=[make_axis("x", "R, (min)"), make_axis("y", None, ticks=())], series=[pooled])
    assert classify_panel(no_numbers, make_cand("SEC traces of the polymers.")).label == "chromatogram"
    with_numbers = Panel("main", axes=[make_axis("x", "R, (min)"), make_axis("y", None)], series=[pooled])
    assert classify_panel(with_numbers, make_cand("SEC traces of the polymers.")).subtype == "U7"
    few = Series("s1", "measured_marker", u=u[:20], v=pooled.v[:20])
    sparse = Panel("main", axes=[make_axis("x", "R, (min)"), make_axis("y", None, ticks=())], series=[few])
    assert classify_panel(sparse, make_cand("SEC traces of the polymers.")).subtype == "U7"


def test_swapped_chromatogram_axes_are_recorded() -> None:
    panel = make_panel("Detector response (a.u.)", "Elution volume (mL)", trace())
    result = classify_panel(panel, make_cand())
    assert result.label == "chromatogram" and "axes_swapped" in result.evidence


def test_caption_cannot_override_a_chromatogram_axis_pair() -> None:
    panel = make_panel("Elution volume (mL)", "RI signal (mV)", trace())
    result = classify_panel(panel, make_cand("Critical diagram of PS."))
    assert result.label == "chromatogram"
    assert result.conflicts and any(f.code == "classification_conflict" for f in panel.flags)


def test_low_confidence_symbol_title_stays_uncertain() -> None:
    panel = Panel("main", axes=[make_axis("x", "Elution volume (mL)"), make_axis("y", "M,", conf=30.0)], series=contrast_series())
    result = classify_panel(panel, make_cand("Critical diagram of PS."))
    assert result.label == "uncertain" and result.subtype == "U7"


# --- Slopes ---------------------------------------------------------------------------------


def slopes_in(result: Classification) -> list[float]:
    for item in result.evidence:
        if item.startswith("slopes:"):
            return [float(v) for v in item[len("slopes:") :].split(",")]
    return []


def test_slope_known_answer_on_a_log10_mass_axis() -> None:
    panel = Panel(
        "main",
        axes=[make_axis("x", "Elution volume (mL)", limits=(8.0, 18.0)), make_axis("y", "Molar mass (g/mol)", scale="log10", limits=(1e3, 1e5))],
        series=[markers((14.0, 12.0, 10.0), MASSES)],
    )
    # r = (10 - 14) / (5 - 3 decades) / 10 mL = -0.2
    assert slopes_in(classify_panel(panel, make_cand())) == pytest.approx([-0.2])


def test_slope_uses_the_title_for_log_quantity_axes() -> None:
    log_units = Panel(
        "main",
        axes=[make_axis("x", "Elution volume (mL)", limits=(8.0, 18.0)), make_axis("y", "log M", ticks=(3.0, 4.0, 5.0), limits=(3.0, 5.0), log_quantity=True)],
        series=[markers((14.0, 12.0, 10.0), (3.0, 4.0, 5.0))],
    )
    assert slopes_in(classify_panel(log_units, make_cand())) == pytest.approx([-0.2])
    decade_axis = Panel(
        "main",
        axes=[make_axis("x", "Elution volume (mL)", limits=(8.0, 18.0)), make_axis("y", "log10(MP)", scale="log10", limits=(1e3, 1e5), log_quantity=True)],
        series=[markers((14.0, 12.0, 10.0), MASSES)],
    )
    assert slopes_in(classify_panel(decade_axis, make_cand())) == pytest.approx([-0.2])


def test_slope_swapped_axes_and_units() -> None:
    swapped = Series("s", "measured_marker", u=np.arange(3.0), v=np.arange(3.0), x=np.array(MASSES), y=np.array((14.0, 12.0, 10.0)))
    panel = Panel(
        "main",
        axes=[make_axis("x", "Molar mass (g/mol)", scale="log10", limits=(1e3, 1e5)), make_axis("y", "V_e (mL)", limits=(18.0, 8.0))],
        series=[swapped],
    )
    result = classify_panel(panel, make_cand())
    assert slopes_in(result) == pytest.approx([-0.2]) and "axes_swapped" in result.evidence
    kg_per_mol = Panel(
        "main",
        axes=[make_axis("x", "Elution volume (mL)", limits=(8.0, 18.0)), make_axis("y", "Mw (kg/mol)", scale="log10", limits=(1.0, 100.0))],
        series=[markers((14.0, 12.0, 10.0), (1.0, 10.0, 100.0))],
    )
    assert slopes_in(classify_panel(kg_per_mol, make_cand())) == pytest.approx([-0.2])


def test_slope_uses_values_not_pixels_on_a_reversed_axis() -> None:
    series = markers((14.0, 12.0, 10.0), MASSES)
    series.v = series.v[::-1]  # pixel direction reversed; calibrated values unchanged
    panel = Panel(
        "main",
        axes=[make_axis("x", "Elution volume (mL)", limits=(8.0, 18.0)), make_axis("y", "Molar mass (g/mol)", scale="log10", limits=(1e5, 1e3))],
        series=[series],
    )
    assert slopes_in(classify_panel(panel, make_cand())) == pytest.approx([-0.2])


def test_slope_eligibility_filters() -> None:
    too_few = markers((14.0, 10.0), (1e3, 1e5))
    narrow = markers((14.0, 12.0, 10.0), (1000.0, 1200.0, 1400.0))  # 0.15 decades
    panel = em_panel(too_few, narrow)
    assert slopes_in(classify_panel(panel, make_cand())) == []


def test_lines_are_used_only_when_there_are_no_markers() -> None:
    fitted = Series("f", "fitted_line", u=np.arange(3.0), v=np.arange(3.0), x=np.array(SEC_ELUTION), y=np.array(MASSES))
    assert len(slopes_in(classify_panel(em_panel(fitted), make_cand()))) == 1
    with_markers = em_panel(fitted, markers(LAC_ELUTION, MASSES))
    assert slopes_in(classify_panel(with_markers, make_cand())) == pytest.approx([0.1])


def test_uncalibrated_series_give_no_slopes() -> None:
    panel = em_panel(Series("s", "measured_marker", u=np.arange(3.0), v=np.arange(3.0)))
    assert slopes_in(classify_panel(panel, make_cand())) == []


def test_no_slopes_from_relative_y_values_on_an_uncalibrated_molar_mass_axis() -> None:
    # apply_calibration writes fractions of the plot height into series.y when the y axis has no calibration.
    series = Series("s", "measured_marker", u=np.array([10.0, 20.0, 30.0]), v=np.array([100.0, 300.0, 500.0]), x=np.array([50.0, 55.0, 60.0]), y=np.array([0.8, 0.4, 0.1]))
    panel = Panel("main", axes=[make_axis("x", "Elution volume (mL)"), make_axis("y", "Molar mass (g/mol)", scale=None)], series=[series])
    assert slopes_in(classify_panel(panel, make_cand())) == []
    calibrated = Series("s", "measured_marker", u=np.array([10.0, 20.0, 30.0]), v=np.array([100.0, 300.0, 500.0]), x=np.array([50.0, 55.0, 60.0]), y=np.array([1e5, 1e4, 1e3]))
    panel2 = Panel("main", axes=[make_axis("x", "Elution volume (mL)"), make_axis("y", "Molar mass (g/mol)")], series=[calibrated])
    assert slopes_in(classify_panel(panel2, make_cand())) != []


# --- Molar mass against elution ---------------------------------------------------------------


@pytest.mark.parametrize(
    "panel_series, caption, mentions",
    [
        ([], "", ()),
        (contrast_series(), "", ()),
        (contrast_series(), "Molar mass as a function of elution volume.", ()),
        ([markers(SEC_ELUTION, MASSES)], "", ()),  # SEC-like, no caption: no decisive text
        ([markers(CRITICAL_ELUTION, MASSES)], "PS at the critical point of adsorption.", ()),  # single near-vertical series
        ([markers(LAC_ELUTION, MASSES)], "A plot.", ()),  # all adsorption-like
        ([markers(SEC_ELUTION, MASSES)], "PS at the critical point.", ()),  # SEC-like with critical wording, no calibration word
    ],
    ids=["axes_alone", "contrast_without_condition", "axes_with_plain_caption", "sec_no_caption", "critical_single", "all_lac", "sec_critical_word"],
)
def test_molar_mass_against_elution_alone_is_never_a_critical_diagram(panel_series: list[Series], caption: str, mentions: tuple[str, ...]) -> None:
    result = classify_panel(em_panel(*panel_series), make_cand(caption, mentions))
    assert result.label == "uncertain" and result.subtype == "U1", result.evidence


def test_axes_alone_are_uncertain_and_score_one_third() -> None:
    result = classify_panel(em_panel(), make_cand())
    assert result.subtype == "U1"
    assert result.score == pytest.approx(1.0 / 3.0)


def test_d3_named_critical_diagram() -> None:
    result = classify_panel(em_panel(*contrast_series()), make_cand("Critical diagram of PS on silica."))
    assert (result.label, result.subtype) == ("critical_diagram", "named")
    assert "named_cd:caption" in result.evidence


def test_d3_tolerates_one_ocr_error_in_critical() -> None:
    assert classify_panel(em_panel(), make_cand("Crltical diagrams of PS.")).label == "critical_diagram"
    # "Cortical" is at edit distance 2 from "critical", so it must not count.
    assert classify_panel(em_panel(), make_cand("Cortical diagrams of PS.")).label == "uncertain"


def test_d3_uses_citing_sentence_for_single_panel() -> None:
    result = classify_panel(em_panel(), make_cand("Molar mass versus Ve.", ["The critical diagram in Fig. 3 shows three regimes."]))
    assert result.label == "critical_diagram"


def test_d5_varied_condition_and_slope_contrast() -> None:
    panel = em_panel(*contrast_series("THF/ACN 60:40", "THF/ACN 49:51", "THF/ACN 45:55"))
    result = classify_panel(panel, make_cand("Molar mass against retention volume."))
    assert (result.label, result.subtype) == ("critical_diagram", "composition_family")
    assert "slope_contrast" in result.evidence and "vc:legend" in result.evidence
    assert result.score == pytest.approx(1.0)


@pytest.mark.parametrize(
    "labels, family",
    [
        (("30 °C", "40 °C", "50 °C"), "temperature_family"),
        (("THF + 0.1 % TEA", "THF + 0.01 % TEA", "THF + 0.005 % TEA"), "additive_family"),
        (("85 % THF", "80 % THF", "75 % THF"), "composition_family"),
    ],
)
def test_d5_family_subtype_follows_the_varied_parameter(labels: tuple[str, ...], family: str) -> None:
    result = classify_panel(em_panel(*contrast_series(*labels)), make_cand("A plot."))
    assert (result.label, result.subtype) == ("critical_diagram", family)


def test_d5_varied_condition_from_caption() -> None:
    result = classify_panel(em_panel(*contrast_series()), make_cand("Elution of PS at different mobile phase compositions."))
    assert (result.label, result.subtype) == ("critical_diagram", "composition_family")
    assert "vc:caption" in result.evidence


def test_d5_bare_number_labels_need_a_mapping() -> None:
    labels = ("100", "75", "60")
    plain = classify_panel(em_panel(*contrast_series(*labels)), make_cand("Molar mass against retention."))
    assert plain.label == "uncertain"
    mapped = classify_panel(em_panel(*contrast_series(*labels)), make_cand("Numbers denote vol.-% MEK in the eluent."))
    assert mapped.label == "critical_diagram"


def test_same_condition_on_two_polymers_is_not_a_varied_condition() -> None:
    panel = em_panel(markers(SEC_ELUTION, MASSES, label="d-PS, 49.5:50.5", sid="a"), markers(CRITICAL_ELUTION, MASSES, label="h-PS, 49.5:50.5", sid="b"))
    result = classify_panel(panel, make_cand("Molar mass against retention volume."))
    assert result.label == "uncertain" and not any(e.startswith("vc:") for e in result.evidence)


def test_d4_calibration_wording_without_critical_wording_stays_uncertain() -> None:
    panel = em_panel(*contrast_series("60:40", "50:50", "45:55"))
    result = classify_panel(panel, make_cand("Calibration dependences for several eluent mixtures."))
    assert result.subtype == "U3" and result.label == "uncertain"


def test_d6_varied_condition_and_critical_wording_score_below_d5() -> None:
    panel = em_panel()
    d6 = classify_panel(panel, make_cand("Elution at different compositions near the critical point."))
    assert (d6.label, d6.subtype) == ("critical_diagram", "composition_family")
    d5 = classify_panel(em_panel(*contrast_series()), make_cand("Elution at different compositions near the critical point."))
    assert d5.score > d6.score


def test_d7_named_calibration_curve_with_conflict_on_contrast() -> None:
    plain = classify_panel(em_panel(markers(SEC_ELUTION, MASSES)), make_cand("SEC calibration curve of PS standards."))
    assert (plain.label, plain.subtype) == ("other", "calibration_curve") and not plain.conflicts
    contrast = classify_panel(em_panel(*contrast_series()), make_cand("Calibration of PEG at the critical point of PMMA."))
    assert (contrast.label, contrast.subtype) == ("other", "calibration_curve") and contrast.conflicts


def test_calibration_standards_alone_do_not_name_a_calibration() -> None:
    result = classify_panel(em_panel(), make_cand("Elution of the calibration standards."))
    assert result.label == "uncertain"


def test_d8_two_series_contrast_at_critical_conditions() -> None:
    panel = em_panel(markers(SEC_ELUTION, MASSES, sid="a"), markers(CRITICAL_ELUTION, MASSES, sid="b"))
    result = classify_panel(panel, make_cand("Elution of PS at the critical point of PMMA."))
    assert (result.label, result.subtype) == ("critical_diagram", "two_series_contrast")


def test_d8_mode_text_counts_as_contrast_without_slopes() -> None:
    first = Series("a", "measured_marker", u=np.arange(3.0), v=np.arange(3.0), label="d-PS (SEC)")
    second = Series("b", "measured_marker", u=np.arange(3.0), v=np.arange(3.0), label="h-PS (LCCC)")
    result = classify_panel(em_panel(first, second), make_cand("Elution of PS at the CAP of h-PS."))
    assert (result.label, result.subtype) == ("critical_diagram", "two_series_contrast")
    assert "mode_text:labels" in result.evidence and not any(e.startswith("slopes:") for e in result.evidence)


def test_d9_sec_only_needs_a_caption_and_no_critical_wording() -> None:
    panel = em_panel(markers(SEC_ELUTION, MASSES, sid="a"), markers((70.0, 55.0, 42.0), MASSES, sid="b"))
    result = classify_panel(panel, make_cand("Molar mass against elution volume for two columns."))
    assert (result.label, result.subtype) == ("other", "calibration_curve")
    assert result.score == pytest.approx(2.0 / 3.0)


def test_d1_overlay_is_a_chromatogram() -> None:
    panel = em_panel(trace(), markers((80.0, 100.0, 120.0), MASSES))
    result = classify_panel(panel, make_cand("Overlaid RI trace and molar mass from MALS."))
    assert (result.label, result.subtype) == ("chromatogram", "molar_mass_overlay")


def test_d1_calibration_overlay_needs_calibration_wording() -> None:
    panel = em_panel(trace(), markers((80.0, 100.0, 120.0), MASSES))
    result = classify_panel(panel, make_cand("Overlaid RI trace and calibration curve."))
    assert (result.label, result.subtype) == ("chromatogram", "calibration_overlay")


def test_d2_dense_series_without_overlay_evidence_is_uncertain() -> None:
    panel = em_panel(trace())
    result = classify_panel(panel, make_cand("Critical diagram of PS."))
    assert result.subtype == "U2" and result.label == "uncertain"


def test_dense_markers_with_a_peak_shape_count_as_a_trace() -> None:
    u = np.arange(40.0)
    dense_peak = Series("d", "measured_marker", u=u, v=500.0 - 300.0 * np.exp(-0.5 * ((u - 20.0) / 5.0) ** 2))
    panel = make_panel("Retention time (min)", None, dense_peak)
    assert classify_panel(panel, make_cand()).label == "chromatogram"


def test_dense_markers_without_a_peak_are_not_a_trace() -> None:
    # 40 points in a straight line: a line through markers (or a crowded calibration), not a chromatogram.
    line = Series("d", "measured_marker", u=np.arange(40.0), v=np.arange(40.0))
    panel = make_panel("Retention time (min)", None, line)
    assert classify_panel(panel, make_cand()).subtype == "U7"


def test_scattered_marker_crowd_is_not_a_trace() -> None:
    # 40 markers with large gaps along the span, the peak only present by chance: not dense.
    u = np.concatenate([np.linspace(0.0, 10.0, 20), np.linspace(90.0, 100.0, 20)])
    crowd = Series("c", "measured_marker", u=u, v=500.0 - 300.0 * np.exp(-0.5 * ((u - 95.0) / 3.0) ** 2))
    panel = make_panel("Retention time (min)", None, crowd)
    assert classify_panel(panel, make_cand()).subtype == "U7"


def line_series(sid: str = "l", kind: str = "continuous_curve", *, elution: tuple[float, float] = (40.0, 60.0), n: int = 100) -> Series:
    """A dense straight line of molar mass against elution with calibrated values and matching pixels."""
    x = np.linspace(elution[0], elution[1], n)
    y = np.logspace(5.0, 3.0, n)
    u = x * 10.0
    v = 400.0 - 50.0 * np.log10(y)  # higher molar mass higher on the page
    return Series(sid, kind, u=u, v=v, x=x, y=y)


@pytest.mark.parametrize("kind", ["continuous_curve", "fitted_line"])
def test_hand_drawn_lines_do_not_block_a_named_critical_diagram(kind: str) -> None:
    panel = em_panel(line_series(kind=kind), line_series("m", kind=kind, elution=(70.0, 45.0)), *contrast_series())
    result = classify_panel(panel, make_cand("Critical diagram of PS on silica."))
    assert (result.label, result.subtype) == ("critical_diagram", "named"), result.evidence


def test_dense_line_with_varied_condition_reaches_the_family_rule() -> None:
    labels = ("THF/ACN 60:40", "THF/ACN 49:51", "THF/ACN 45:55")
    panel = em_panel(line_series(), *contrast_series(*labels))
    result = classify_panel(panel, make_cand("Molar mass against retention volume."))
    assert (result.label, result.subtype) == ("critical_diagram", "composition_family")


def test_polynomial_fit_on_a_calibration_does_not_block_it() -> None:
    panel = em_panel(line_series(n=164), markers(SEC_ELUTION, MASSES, sid="m"))
    result = classify_panel(panel, make_cand("SEC-NMR calibration of PI samples; solid lines = polynomial fits."))
    assert (result.label, result.subtype) == ("other", "calibration_curve")


def test_chromatographic_trace_on_a_molar_mass_axis_still_gives_u2() -> None:
    panel = em_panel(trace(), *contrast_series())
    result = classify_panel(panel, make_cand("Critical diagram of PS."))
    assert result.subtype == "U2" and "chromatographic_trace" in result.evidence


def test_dense_marker_trace_on_a_molar_mass_axis_gives_u2() -> None:
    u = np.arange(60.0)
    dense = Series("d", "measured_marker", u=u, v=500.0 - 300.0 * np.exp(-0.5 * ((u - 30.0) / 6.0) ** 2), x=u + 40.0, y=np.full(60, 5000.0))
    panel = em_panel(dense)
    assert classify_panel(panel, make_cand("Critical diagram of PS.")).subtype == "U2"


def test_dense_marker_crowd_does_not_block_a_critical_diagram() -> None:
    # 40 markers without a peak shape (a crowded critical diagram) must not count as a trace.
    x = np.linspace(40.0, 60.0, 40)
    crowd = Series("c", "measured_marker", u=x * 10.0, v=400.0 - 3.0 * x, x=x, y=np.logspace(5.0, 3.0, 40))
    result = classify_panel(em_panel(crowd), make_cand("Critical diagram of PS."))
    assert (result.label, result.subtype) == ("critical_diagram", "named")


def test_trace_test_needs_dense_points_and_a_return_toward_baseline() -> None:
    cfg = ClassifyConfig()
    # Rises to an apex in the middle but stays up on the right: not back near the baseline on both sides.
    u = np.arange(200.0)
    shoulder = 500.0 - 300.0 * np.exp(-0.5 * ((u - 100.0) / 15.0) ** 2)
    shoulder[u > 120.0] = 280.0
    assert not cc_is_trace(Series("s", "continuous_curve", u=u, v=shoulder), cfg)
    # A full peak over a baseline on both sides is a trace, also with a modest gap in the line.
    gapped_u = np.delete(u, np.arange(40, 60))
    gapped = Series("g", "continuous_curve", u=gapped_u, v=500.0 - 300.0 * np.exp(-0.5 * ((gapped_u - 100.0) / 15.0) ** 2))
    assert cc_is_trace(gapped, cfg)
    # Two points far apart joined across a large gap is not dense over its span.
    sparse_u = np.array([0.0, 1.0, 2.0, 100.0, 198.0, 199.0, 200.0])
    sparse = Series("s", "continuous_curve", u=sparse_u, v=np.array([500.0, 499.0, 498.0, 200.0, 498.0, 499.0, 500.0]))
    assert not cc_is_trace(sparse, cfg)


def test_coordinate_free_continuous_series_are_traces_by_type() -> None:
    """The census simulation has no coordinates, so a continuous kind stands in for the shape test."""
    assert cc_is_trace(Series("c", "continuous_curve", u=np.zeros(0), v=np.zeros(0)), ClassifyConfig())
    assert not cc_is_trace(Series("m", "measured_marker", u=np.zeros(0), v=np.zeros(0)), ClassifyConfig())


def test_fitted_line_with_many_points_is_not_a_dense_trace() -> None:
    line = Series("f", "fitted_line", u=np.arange(100.0), v=np.arange(100.0), x=np.linspace(40.0, 60.0, 100), y=np.logspace(5.0, 3.0, 100))
    panel = em_panel(markers(SEC_ELUTION, MASSES), line)
    result = classify_panel(panel, make_cand("SEC calibration curve; solid line = polynomial fit."))
    assert result.subtype == "calibration_curve"


# --- Secondary axes ---------------------------------------------------------------------------


def secondary_panel(role_title: str, *series: Series) -> Panel:
    return Panel(
        "main",
        axes=[make_axis("x", "Elution volume (mL)"), make_axis("y", "RI signal (mV)"), make_axis("y", role_title, role="secondary", scale="log10", limits=(1e3, 1e6))],
        series=list(series),
    )


def test_secondary_molar_mass_with_overlay_wording() -> None:
    panel = secondary_panel("Molar mass (g/mol)", trace())
    result = classify_panel(panel, make_cand("RI trace with molar mass from MALS."))
    assert (result.label, result.subtype) == ("chromatogram", "molar_mass_overlay")


def test_secondary_molar_mass_dense_points_in_the_peak_region() -> None:
    u = np.arange(80.0, 121.0)
    points = Series("m", "continuous_curve", u=u, v=np.full_like(u, 300.0), x=u, y=np.logspace(5.2, 4.8, u.size), y_axis_role="secondary")
    panel = secondary_panel("Molar mass (g/mol)", trace(), points)
    assert classify_panel(panel, make_cand("Traces.")).subtype == "molar_mass_overlay"


def test_secondary_molar_mass_sparse_broad_points_are_a_calibration() -> None:
    points = Series("m", "measured_marker", u=np.arange(5.0), v=np.arange(5.0), x=np.arange(5.0), y=np.logspace(3.0, 6.0, 5), y_axis_role="secondary")
    panel = secondary_panel("Molar mass (g/mol)", trace(), points)
    assert classify_panel(panel, make_cand("Traces.")).subtype == "calibration_overlay"


def test_secondary_molar_mass_with_dense_and_sparse_series_does_not_crash() -> None:
    u = np.arange(80.0, 121.0)
    dense = Series("d", "continuous_curve", u=u, v=np.full_like(u, 300.0), x=u, y=np.logspace(5.2, 4.8, u.size), y_axis_role="secondary")
    sparse = Series("s", "measured_marker", u=np.arange(5.0), v=np.arange(5.0), x=np.arange(5.0), y=np.logspace(3.0, 6.0, 5), y_axis_role="secondary")
    panel = secondary_panel("Molar mass (g/mol)", trace(), dense, sparse)
    assert classify_panel(panel, make_cand("Traces.")).subtype == "molar_mass_overlay"


def test_secondary_molar_mass_without_evidence_records_a_conflict() -> None:
    result = classify_panel(secondary_panel("Molar mass (g/mol)", trace()), make_cand("Traces."))
    assert result.label == "chromatogram" and result.subtype is None and result.conflicts


def test_secondary_composition_axis_subtypes() -> None:
    panel = secondary_panel("MTBE (wt%)", trace())
    assert classify_panel(panel, make_cand("Gradient separation of the samples.")).subtype == "gradient_overlay"
    assert classify_panel(panel, make_cand("Separation of the samples.")).subtype == "composition_overlay"


def test_secondary_response_on_molar_mass_primary_applies_d1() -> None:
    panel = Panel(
        "main",
        axes=[make_axis("x", "Elution volume (mL)"), make_axis("y", "Molar mass (g/mol)"), make_axis("y", "RI signal", role="secondary")],
        series=[trace(role="secondary")],
    )
    assert classify_panel(panel, make_cand()).subtype == "molar_mass_overlay"


# --- Text scope -------------------------------------------------------------------------------


CAPTION_AB = "Fig. 3. (a) Critical diagram of PS on silica; (b) SEC calibration curve of PS standards."


def test_caption_clause_applies_only_to_its_panel() -> None:
    panel_a = em_panel(panel_id="a")
    panel_b = em_panel(panel_id="b")
    cand = make_cand(CAPTION_AB)
    assert classify_panel(panel_a, cand).label == "critical_diagram"
    b = classify_panel(panel_b, cand)
    assert (b.label, b.subtype) == ("other", "calibration_curve")


def test_clause_includes_text_before_the_first_marker() -> None:
    cand = make_cand("Critical diagrams of PS: (a) on silica and (b) on C18.")
    assert classify_panel(em_panel(panel_id="b"), cand).label == "critical_diagram"


def test_markers_must_run_in_order_from_a() -> None:
    # A lone "b)" is not a panel marker sequence, so the whole caption applies.
    cand = make_cand("PS-b) and a critical diagram.")
    assert classify_panel(em_panel(panel_id="b"), cand).label == "critical_diagram"


def test_unscoped_sentence_cannot_name_a_panel_of_a_multipanel_figure() -> None:
    cand = make_cand("Molar mass against retention volume.", ["The critical diagram in Fig. 3 shows three regimes."], number="3")
    assert classify_panel(em_panel(panel_id="a"), cand).label == "uncertain"
    assert classify_panel(em_panel(panel_id="main"), cand).label == "critical_diagram"


@pytest.mark.parametrize(
    "sentence, expected",
    [
        ("Fig. 3a shows the critical diagram.", {"a"}),
        ("As seen in Fig. 3(b), this is the critical diagram.", {"b"}),
        ("As seen in Fig. 3 (b) and (c), this is the critical diagram.", {"b", "c"}),
        ("Figs. 3a-c are critical diagrams.", {"a", "b", "c"}),
        ("Figs. 3a and 4b are critical diagrams.", {"a"}),
        ("In Fig. 3 a critical diagram is shown.", set()),
    ],
)
def test_citing_sentence_scope(sentence: str, expected: set[str]) -> None:
    cand = make_cand("Molar mass against retention volume.", [sentence], number="3")
    for letter in "abcd":
        got = classify_panel(em_panel(panel_id=letter), cand).label
        assert got == ("critical_diagram" if letter in expected else "uncertain"), (letter, sentence)


def test_critical_wording_may_come_from_any_citing_sentence() -> None:
    panel = em_panel(panel_id="a", *contrast_series())
    cand = make_cand("Molar mass against elution at different compositions.", ["Critical conditions were reached for PS."], number="3")
    result = classify_panel(panel, cand)
    assert result.label == "critical_diagram" and any(e.startswith("vc:") for e in result.evidence)


def test_axes_alone_with_mixed_caption_and_unknown_panel_letter_uses_whole_caption() -> None:
    # Changed twice. The first repair made it uncertain with a conflict (the whole caption names both a critical
    # diagram and a calibration). In the last round the rule became: with the panel letter unknown, wording that
    # stands in one panel clause only is not attributed to this panel at all, so both names are recorded as
    # unattributed and the panel stays uncertain, now without a conflict of its own.
    result = classify_panel(em_panel(panel_id="p1"), make_cand(CAPTION_AB))
    assert any(e.startswith("clause:caption_unresolved") for e in result.evidence)
    assert (result.label, result.subtype) == ("uncertain", "U1"), result.evidence
    assert "caption_wording_unattributed:named_cd,named_cal" in result.evidence


# --- Figure level -----------------------------------------------------------------------------


def chrom_panel(panel_id: str) -> Panel:
    return Panel(panel_id, axes=[make_axis("x", "Elution volume (mL)"), make_axis("y", "RI signal")], series=[trace()])


def test_series_and_slope_evidence_is_recorded() -> None:
    result = classify_panel(em_panel(*contrast_series("60:40", "50:50", "45:55")), make_cand("A plot."))
    assert "series:measured_marker=3" in result.evidence
    assert "near_vertical_series:1" in result.evidence


def test_distribution_wording_is_not_overridden_by_an_incidental_calibration_word() -> None:
    panel = Panel("main", axes=[make_axis("x", "log M"), make_axis("y", None)], series=[trace()])
    caption = "Molar mass distributions calculated from the PS calibration."
    result = classify_panel(panel, make_cand(caption))
    assert (result.label, result.subtype) == ("other", "mwd"), result.evidence


def test_figure_with_agreeing_panels_keeps_label_and_subtype() -> None:
    panels = [chrom_panel("a"), chrom_panel("b")]
    result = classify_figure(panels, make_cand())
    assert (result.label, result.subtype) == ("chromatogram", None)
    assert all(p.classification.label == "chromatogram" for p in panels)
    assert "panel:a=chromatogram" in result.evidence


def test_mixed_figure_uses_precedence_and_notes_mixed() -> None:
    cd = em_panel(panel_id="b", *contrast_series())
    panels = [chrom_panel("a"), cd, chrom_panel("c")]
    result = classify_figure(panels, make_cand("Fig. 3. (a) Chromatograms (b) critical diagram (c) chromatograms."))
    assert (result.label, result.subtype) == ("critical_diagram", "mixed")
    mixed = [e for e in result.evidence if e.startswith("mixed:")]
    assert mixed == ["mixed:critical_diagram=1,chromatogram=2"]


def test_figure_other_only_when_all_panels_are_other() -> None:
    other = make_panel("m/z", "Intensity", trace(), panel_id="a")
    unknown = Panel("b", axes=[make_axis("x", "Foo"), make_axis("y", None, ticks=(5.0, 6.0, 7.0), start=500.0, end=600.0)], series=[trace()])
    result = classify_figure([other, unknown], make_cand())
    assert unknown.classification.subtype == "U7" and result.label == "uncertain"
    other2 = make_panel("ppm", None, trace(), panel_id="b")
    assert classify_figure([other, other2], make_cand()).label == "other"


def test_figure_without_panels_is_other() -> None:
    result = classify_figure([], make_cand())
    assert (result.label, result.subtype) == ("other", "scheme")
    assert result.evidence


def test_panel_left_at_u1_is_promoted_when_another_panel_is_a_critical_diagram() -> None:
    # Panel b carries evidence of its own: its legend varies the eluent composition and its series are not SEC-like.
    cd = em_panel(panel_id="a", *contrast_series())
    own = em_panel(
        markers(LAC_ELUTION, MASSES, label="THF/hexane 40:60", sid="b1"), markers((42.0, 52.0, 62.0), MASSES, label="THF/hexane 30:70", sid="b2"), panel_id="b"
    )
    cand = make_cand("Fig. 3. (a) Critical diagram of PS; (b) molar mass against retention volume of PB.", number="3")
    result = classify_figure([cd, own], cand)
    assert own.classification.label == "critical_diagram"
    assert own.classification.subtype == "panel_of_family"
    assert any(e.startswith("promoted:") for e in own.classification.evidence)
    assert any(f.code == "classification_low_evidence" for f in own.flags)  # part of the label rests on panel a
    assert result.label == "critical_diagram"
    # The earlier form of this test promoted a panel with axes and no series or text of its own: no longer (classify-4).
    bare = em_panel(panel_id="b")
    classify_figure([em_panel(panel_id="a", *contrast_series()), bare], cand)
    assert bare.classification.subtype == "U1"


def test_promotion_is_blocked_when_the_clause_names_something_else() -> None:
    cd = em_panel(panel_id="a", *contrast_series())
    other = em_panel(panel_id="b")
    cand = make_cand("Fig. 3. (a) Critical diagram of PS; (b) kinetic data at low conversion.", number="3")
    classify_figure([cd, other], cand)
    assert other.classification.label == "uncertain"


# --- Adversarial review repairs (classify-1 to classify-9) ----------------------------------------
# Each case below was a decided label reached from loose evidence; the rules must now give doubt instead.

LOG_M_AXIS = dict(ticks=(1e3, 1e4, 1e5), scale="log10", limits=(1e3, 1e5))


def log_em_panel(*series: Series, panel_id: str = "main", x_title: str = "Elution volume (mL)", y_title: str = "Molar mass (g/mol)") -> Panel:
    return Panel(panel_id, axes=[make_axis("x", x_title), make_axis("y", y_title, **LOG_M_AXIS)], series=list(series))


def sec_series(shift: float = 0.0, *, label: Optional[str] = None, sid: str = "s") -> Series:
    return markers(tuple(v + shift for v in SEC_ELUTION), MASSES, label=label, sid=sid)


@pytest.mark.parametrize(
    "labels, caption, mentions",
    [
        (("PS 25 °C", "PS 50 °C"), "SEC calibration curves of PS standards at 25 and 50 °C.", ("The LCCC experiments were run on the same column (Fig. 3).",)),
        (("THF", "toluene"), "Calibration curves of PS in various eluents measured before the critical conditions were determined.", ()),
        (("PS-b-PMMA 30/70", "PS-b-PMMA 50/50"), "Calibration curves of the PS blocks of PS-b-PMMA measured at the critical conditions of PMMA.", ()),
    ],
    ids=["temperatures_and_lccc_sentence", "eluents_and_critical_caption", "block_ratios_at_critical_conditions"],
)
def test_named_calibration_is_never_a_critical_diagram(labels: tuple[str, ...], caption: str, mentions: tuple[str, ...]) -> None:
    """classify-1: calibration wording for the panel outranks varied-condition and critical wording (D7 before D5, D6, D8)."""
    panel = log_em_panel(*(sec_series(2.0 * i, label=label, sid=f"s{i}") for i, label in enumerate(labels)))
    result = classify_panel(panel, make_cand(caption, mentions))
    assert (result.label, result.subtype) == ("other", "calibration_curve"), result.evidence
    assert "rule:D7" in result.evidence


def test_named_calibration_with_varied_condition_and_contrast_is_uncertain() -> None:
    """classify-1: calibration wording with a family that shows mode contrast is in doubt (D4), critical wording or not."""
    panel = em_panel(*contrast_series("60:40", "50:50", "45:55"))
    result = classify_panel(panel, make_cand("Calibration dependences for several eluent mixtures near the critical point."))
    assert (result.label, result.subtype) == ("uncertain", "U3"), result.evidence


@pytest.mark.parametrize(
    "labels, varied",
    [
        (("PS 1-3 kDa", "PMMA 2-5 kDa"), False),
        (("PS 1-30 kDa", "PS 50-300 kg/mol"), False),
        (("THF/ACN 60:40, 30 °C", "THF/ACN 50:50, 30 °C"), True),
        (("60:40", "50:50"), True),
    ],
    ids=["kDa_ranges", "two_digit_ranges", "ratios_with_comma", "bare_ratios"],
)
def test_molar_mass_ranges_in_labels_are_not_a_varied_condition(labels: tuple[str, ...], varied: bool) -> None:
    """classify-1 (case 31): a number range followed by a molar-mass unit is the standards' mass range, not a condition."""
    panel = em_panel(*(markers((10.0 + i, 11.0 + i, 12.0 + i), (1e5, 1e4, 1e3), label=label, sid=f"s{i}") for i, label in enumerate(labels)))
    result = classify_panel(panel, make_cand("Elution of the standards."))
    assert ("vc:legend" in result.evidence) == varied, result.evidence


def test_panel_named_both_critical_diagram_and_calibration_is_uncertain() -> None:
    """Rule 2 of the repair: a panel its authors call a calibration is never a critical diagram, even when named one too (D3)."""
    panel = em_panel(*contrast_series("60:40", "50:50", "45:55"))
    result = classify_panel(panel, make_cand("Critical diagram of PS; the dashed line is the SEC calibration in THF."))
    assert (result.label, result.subtype) == ("uncertain", "U1"), result.evidence
    assert "rule:D3" in result.evidence and result.conflicts
    assert any(f.code == "classification_conflict" for f in panel.flags)
    named = classify_panel(em_panel(*contrast_series("60:40", "50:50", "45:55")), make_cand("Critical diagram of PS."))
    assert named.label == "critical_diagram"  # the name alone still decides


@pytest.mark.parametrize(
    "caption, mentions",
    [
        ("log M against elution volume of PS in THF.", ("The LCCC experiments follow in Fig. 3.",)),  # critical wording in a citing sentence
        ("log M against elution volume of PS at different temperatures near the critical point.", ()),  # VC and CT in the caption
    ],
)
def test_sec_like_series_alone_never_give_an_unnamed_critical_diagram(caption: str, mentions: tuple[str, ...]) -> None:
    """classify-1: every series SEC-like is an SEC calibration family at most; without a name it stays U1."""
    panel = log_em_panel(sec_series(0.0, label="25 °C", sid="a"), sec_series(3.0, label="50 °C", sid="b"))
    result = classify_panel(panel, make_cand(caption, mentions))
    assert (result.label, result.subtype) == ("uncertain", "U1"), result.evidence
    assert "sec_only" in result.evidence
    named = classify_panel(log_em_panel(sec_series(0.0, label="25 °C", sid="a"), sec_series(3.0, label="50 °C", sid="b")), make_cand("Critical diagram of PS."))
    assert named.label == "critical_diagram"  # the authors' name still decides (D3)


def test_wording_of_another_panel_does_not_decide_this_one() -> None:
    """classify-1, classify-4: varied-condition and critical wording are read in the panel's own clause and sentences."""
    caption = "Fig. 4. (a) Elution volume of PS in THF/hexane of different compositions near the critical conditions; (b) log M against elution volume of PS in pure THF."
    panel_b = log_em_panel(sec_series(), panel_id="b")
    result = classify_panel(panel_b, make_cand(caption, number="4"))
    assert result.label == "uncertain", result.evidence
    assert not any(e.startswith(("vc:", "ct:")) for e in result.evidence)
    assert "ct_outside_panel:caption" in result.evidence and "vc_outside_panel:caption" in result.evidence
    # Wording elsewhere still blocks the SEC-calibration default (D9): it supports doubt, never a decision.
    assert result.subtype == "U1"
    # A citing sentence that names panel (a) only does not reach panel (b) either.
    sentence = classify_panel(log_em_panel(*contrast_series(), panel_id="b"), make_cand("Fig. 4. (a) PS; (b) PB.", ["Fig. 4a was measured at the critical point."], number="4"))
    assert sentence.label == "uncertain" and "ct_outside_panel:sentence" in sentence.evidence


@pytest.mark.parametrize(
    "labels, caption, mentions",
    [
        (("1000 Å", "60 Å"), "log M versus elution volume of PS on columns of two pore sizes.", ("As Fig. 3 shows, the critical conditions must be established for each column.",)),
        (("1000", "60"), "log M versus elution volume of PS on silica; numbers denote the pore size in Å.", ()),
    ],
    ids=["critical_sentence_d8", "bare_number_labels_d5"],
)
def test_exclusion_limit_stub_is_not_slope_contrast(labels: tuple[str, ...], caption: str, mentions: tuple[str, ...]) -> None:
    """classify-2: standards beyond the exclusion limit elute at one volume; a stub at one end of an SEC series is no mode change."""
    sec = markers((60.0, 50.0, 40.0), MASSES, label=labels[0], sid="a")
    stub = markers((35.0, 35.02, 35.05), (3e4, 6e4, 1e5), label=labels[1], sid="b")  # high-M end only, near-vertical
    result = classify_panel(log_em_panel(sec, stub), make_cand(caption, mentions))
    assert result.label == "uncertain", result.evidence
    assert "slope_contrast" not in result.evidence


@pytest.mark.parametrize("low_log_m, contrast", [(4.1, False), (3.9, True)], ids=["overlap_0.45", "overlap_0.55"])
def test_slope_contrast_needs_the_same_molar_mass_range(low_log_m: float, contrast: bool) -> None:
    """classify-2: the near-vertical series must share at least half (contrast_min_overlap) of the longer log M interval."""
    steep = markers((60.0, 50.0, 40.0), MASSES, sid="a")  # log M 3 to 5, r = -0.1
    flat_masses = tuple(10.0**v for v in (low_log_m, (low_log_m + 5.0) / 2.0, 5.0))
    flat = markers((35.0, 35.01, 35.02), flat_masses, sid="b")
    result = classify_panel(log_em_panel(steep, flat), make_cand("PS near the critical point of adsorption."))
    assert ("slope_contrast" in result.evidence) == contrast, result.evidence
    assert result.label == ("critical_diagram" if contrast else "uncertain")


def test_mode_words_count_only_as_mode_names() -> None:
    """classify-2: 'interaction' or 'exclusion' inside a free-text label does not name an elution mode."""
    column_names = log_em_panel(sec_series(label="SEC column A", sid="a"), sec_series(2.0, label="interaction column B", sid="b"))
    result = classify_panel(column_names, make_cand("log M against elution volume on two columns used to locate the critical point."))
    assert result.label == "uncertain" and "mode_text:labels" not in result.evidence
    modes = Panel("main", axes=em_panel().axes, series=[
        Series("a", "measured_marker", u=np.arange(3.0), v=np.arange(3.0), label="d-PS (SEC)"),
        Series("b", "measured_marker", u=np.arange(3.0), v=np.arange(3.0), label="h-PS (LAC)"),
    ])
    assert "mode_text:labels" in classify_panel(modes, make_cand("Elution of PS at the CAP of d-PS.")).evidence


def test_kinetics_plot_with_lccc_nearby_is_not_a_critical_diagram() -> None:
    """classify-3: critical wording does not make a bare time axis an elution axis; reaction wording blocks it."""
    times = (5.0, 20.0, 40.0, 60.0)
    panel = Panel("main", axes=[make_axis("x", "Time (min)", limits=(0.0, 60.0)), make_axis("y", "Mn (g/mol)", **LOG_M_AXIS)], series=[
        markers(times, (2e3, 8e3, 2e4, 4e4), label="60 °C", sid="a"), markers(times, (1e3, 3e3, 6e3, 1e4), label="80 °C", sid="b"),
    ])
    cand = make_cand("Evolution of Mn with time for the anionic polymerization of styrene at different temperatures.", ["The products in Fig. 3 were analysed by SEC and LCCC."])
    result = classify_panel(panel, cand)
    assert result.label == "uncertain" and result.subtype == "U5", result.evidence
    assert not any("time_axis_read_as_elution" in e for e in result.evidence)


@pytest.mark.parametrize(
    "caption, read_as_elution",
    [
        ("Growth of Mn with time during the ATRP of MMA; the samples were eluted in THF.", False),  # reaction wording wins
        ("Mn of PS at the CAP of PS.", False),  # critical wording alone is no elution context
        ("Mn of PS against elution time near the CAP of PS.", True),
        ("Mw vs tE plots of PS.", True),  # the printed symbol of elution time
    ],
)
def test_time_axis_needs_explicit_elution_wording(caption: str, read_as_elution: bool) -> None:
    panel = make_panel("t min", "M", markers(SEC_ELUTION, MASSES, sid="m"))
    result = classify_panel(panel, make_cand(caption))
    assert any("time_axis_read_as_elution" in e for e in result.evidence) == read_as_elution, result.evidence
    assert result.label == "uncertain"


def test_inferred_elution_axis_cannot_decide_an_unnamed_critical_diagram() -> None:
    """classify-3: a bare time axis read as elution is an inference; only the authors' name decides on it."""
    series = contrast_series("THF/ACN 60:40", "THF/ACN 49:51", "THF/ACN 45:55")
    unnamed = classify_panel(make_panel("t min", "M", *series), make_cand("Elution time dependence of M at the CAP of PS."))
    assert (unnamed.label, unnamed.subtype) == ("uncertain", "U1") and "elution_role_inferred" in unnamed.evidence
    printed = classify_panel(make_panel("te (min)", "M", *contrast_series("THF/ACN 60:40", "THF/ACN 49:51", "THF/ACN 45:55")), make_cand("M of PS at the CAP of PS."))
    assert printed.label == "critical_diagram"  # the same evidence with a printed elution title decides (D5)
    named = classify_panel(make_panel("t min", "M", *contrast_series()), make_cand("Critical diagram of PS."))
    assert named.label == "critical_diagram"


@pytest.mark.parametrize(
    "series_b, slopes_on_b",
    [([sec_series(sid="b1")], True), ([sec_series(sid="b1")], False)],
    ids=["sec_calibration_beside_family", "axes_only_beside_family"],
)
def test_promotion_needs_evidence_of_its_own(series_b: list[Series], slopes_on_b: bool) -> None:
    """classify-4: an SEC calibration panel or a panel with axes alone is not promoted beside a critical diagram."""
    family = em_panel(*contrast_series("THF/hexane 50:50", "THF/hexane 40:60", "THF/hexane 30:70"), panel_id="a")
    b = log_em_panel(*series_b, panel_id="b") if slopes_on_b else Panel("b", axes=[make_axis("x", "Elution volume (mL)"), make_axis("y", "Molar mass (g/mol)", scale=None)], series=series_b)
    cand = make_cand("Fig. 4. (a) Critical diagram of PS at different eluent compositions; (b) dependence of log M on elution volume of PS in pure THF (SEC mode).", number="4")
    classify_figure([family, b], cand)
    assert family.classification.label == "critical_diagram"
    assert b.classification.label == "uncertain", b.classification.evidence


def test_mass_spectrum_on_a_mass_axis_is_not_a_chromatogram() -> None:
    """classify-5: MS wording on an (M,R) panel routes to other, and with chromatogram wording too, to doubt."""
    xs = np.linspace(0.0, 400.0, 400)
    spectrum = Series("s", "continuous_curve", u=xs, v=500.0 - 300.0 * np.exp(-0.5 * ((xs - 200.0) / 30.0) ** 2))
    mass_axis = dict(ticks=(1000.0, 3000.0, 5000.0), limits=(1000.0, 5000.0))
    both = Panel("main", axes=[make_axis("x", "Mass (Da)", **mass_axis), make_axis("y", "Intensity (a.u.)", ticks=())], series=[spectrum])
    result = classify_panel(both, make_cand("MALDI-TOF mass spectrum of fraction 3 collected from the LCCC chromatogram."))
    assert (result.label, result.subtype) == ("uncertain", "U4") and result.conflicts
    ms_only = Panel("main", axes=[make_axis("x", "Mass (Da)", **mass_axis), make_axis("y", "Intensity (a.u.)", ticks=())], series=[spectrum])
    ms_result = classify_panel(ms_only, make_cand("MALDI-TOF mass spectrum of fraction 3."))
    assert (ms_result.label, ms_result.subtype) == ("other", "mass_spectrum") and "rule:R6" in ms_result.evidence


def test_calibrated_x_chromatogram_needs_a_trace() -> None:
    """classify-5: four response-factor markers against M are no chromatogram, whatever the caption cites."""
    response = markers((1e3, 1e4, 1e5, 1e6), (0.5, 1.0, 1.3, 1.4), sid="r")
    panel = Panel("main", axes=[make_axis("x", "Molar mass (g/mol)", **LOG_M_AXIS), make_axis("y", "ELSD response (a.u.)", ticks=(0.0, 1.0, 2.0))], series=[response])
    result = classify_panel(panel, make_cand("ELSD response of PEG standards from peak areas of the chromatograms in Fig. 3."))
    assert (result.label, result.subtype) == ("uncertain", "U4"), result.evidence
    peak = Panel("main", axes=[make_axis("x", "log M"), make_axis("y", "Detector response (a.u.)")], series=[trace()])
    assert classify_panel(peak, make_cand("Chromatograms of the fractions.")).subtype == "calibrated_x"


@pytest.mark.parametrize("x_title", ["λ (nm)", "λ"])
def test_short_title_naming_a_quantity_is_not_a_fragment(x_title: str) -> None:
    """classify-6: a symbol with a unit, or a Greek symbol, names the axis; R9 must not read it as missing."""
    panel = Panel("main", axes=[make_axis("x", x_title, ticks=(250.0, 300.0, 350.0)), make_axis("y", "Absorbance", ticks=(0.0, 0.5, 1.0))], series=[trace()])
    result = classify_panel(panel, make_cand("UV spectra recorded at the peak maximum of the chromatogram in Fig. 3."))
    assert result.label != "chromatogram", result.evidence


@pytest.mark.parametrize("max_letters, fragment", [(1, False), (2, True)])
def test_fragment_threshold(max_letters: int, fragment: bool) -> None:
    """classify-9: the fragment limit (fragment_max_letters) decides whether a two-letter scrap reads as a missing title."""
    panel = make_panel("te (min)", "AP", trace())
    result = classify_panel(panel, make_cand("A plot of the data."), ClassifyConfig(fragment_max_letters=max_letters))
    assert (result.label == "chromatogram") == fragment, result.evidence


def test_r9_needs_a_trace_on_a_numeric_response_scale() -> None:
    """classify-6: with an untitled x axis, a monotonic line under a numeric response scale is not a chromatogram."""
    line = Series("l", "continuous_curve", u=np.arange(100.0), v=500.0 - 3.0 * np.arange(100.0))
    panel = Panel("main", axes=[make_axis("x", None), make_axis("y", "Absorbance", ticks=(0.0, 0.5, 1.0))], series=[line])
    assert classify_panel(panel, make_cand("Chromatogram of the sample.")).subtype == "U7"
    peak = Panel("main", axes=[make_axis("x", None), make_axis("y", "Absorbance", ticks=(0.0, 0.5, 1.0))], series=[trace()])
    assert classify_panel(peak, make_cand("Chromatogram of the sample.")).label == "chromatogram"


def test_gradient_program_alone_is_not_a_chromatogram() -> None:
    """classify-7: (E, composition) needs a detector trace; a ramp is a gradient program (3.6)."""
    ramp = Series("g", "continuous_curve", u=np.linspace(0.0, 300.0, 300), v=np.linspace(500.0, 200.0, 300))
    result = classify_panel(make_panel("Elution volume (mL)", "THF (vol%)", ramp), make_cand("Gradient profile used for the separation."))
    assert (result.label, result.subtype) == ("uncertain", "U6") and "gradient_wording" in result.evidence
    # Changed in the last repair round: the trace used to sit on the composition axis itself; a detector trace
    # needs a response axis, here a secondary y axis titled as detector response.
    panel = Panel(
        "main",
        axes=[make_axis("x", "Elution volume (mL)"), make_axis("y", "THF (vol%)"), make_axis("y", "RI signal (mV)", role="secondary")],
        series=[ramp, trace(role="secondary")],
    )
    with_trace = classify_panel(panel, make_cand("Gradient separation of the blend."))
    assert (with_trace.label, with_trace.subtype) == ("chromatogram", "composition_overlay"), with_trace.evidence


def test_mark_houwink_markers_are_not_a_distribution() -> None:
    """classify-8: the fragment-title MWD row needs a peak-shaped trace; '[η]' markers do not give mwd."""
    panel = Panel("main", axes=[make_axis("x", "M (g/mol)", **LOG_M_AXIS), make_axis("y", "[η]", ticks=(1.0, 10.0, 100.0))], series=[markers((1e3, 1e4, 1e5), (3.0, 12.0, 50.0))])
    result = classify_panel(panel, make_cand("Mark-Houwink plot derived from the molar mass distributions."))
    assert result.subtype != "mwd", result.evidence


@pytest.mark.parametrize("title, role", [("Adsorbance", "R"), ("Detector resonse", "R"), ("V_EtOH / V_total", "COMP"), ("Concentration (M)", "UNK"), ("Concentration (a.u.)", "R")])
def test_single_paper_patterns_are_general(title: str, role: str) -> None:
    """classify-9: printed typos reach R through the word repair; volume ratios of any solvent are COMP; a molar concentration is not M."""
    assert title_role(title)[0] == role


def test_every_threshold_is_stated_in_the_definitions() -> None:
    """classify-9: each ClassifyConfig threshold is named in docs/DEFINITIONS.md, where its reason is given."""
    import dataclasses

    text = (Path(__file__).resolve().parents[1] / "docs" / "DEFINITIONS.md").read_text(encoding="utf-8")
    missing = [f.name for f in dataclasses.fields(ClassifyConfig) if f"`{f.name}`" not in text]
    assert not missing, missing


def test_overlay_needs_a_chromatographic_trace() -> None:
    """Review suspicion: a hand-drawn curve with an interior maximum on a critical diagram is not an overlay trace (D1)."""
    u = np.linspace(0.0, 200.0, 200)
    hump = Series("h", "continuous_curve", u=u, v=400.0 - 100.0 * np.sin(np.pi * u / 200.0) + 0.5 * u)  # apex inside, ends stay high
    panel = em_panel(hump, *contrast_series("THF/ACN 60:40", "THF/ACN 49:51", "THF/ACN 45:55"))
    result = classify_panel(panel, make_cand("Molar masses from MALS against elution volume at different compositions."))
    assert result.label == "critical_diagram" and "rule:D1" not in result.evidence, result.evidence


def test_panel_ranges_with_a_minus_sign_are_expanded() -> None:
    """A citing sentence 'Figure 4a−d' (U+2212) scopes all four panels."""
    panel = em_panel(*contrast_series("THF/ACN 60:40", "THF/ACN 49:51", "THF/ACN 45:55"), panel_id="c")
    result = classify_panel(panel, make_cand("Fig. 4. (a) PS; (b) PS; (c) PS; (d) PS.", ["Figure 4a−d shows the elution at the CAP of PS."], number="4"))
    assert "ct:sentence" in result.evidence


def test_census_dashed_line_beside_markers_is_a_fit() -> None:
    """Review suspicion: without coordinates a dashed line would count as a trace; beside markers it is a fit."""
    with_markers = cc.simulated_panel({"x_label": "Elution volume (mL)", "y_label": "M", "series": [{"kind": "markers_only"}, {"kind": "dashed_or_dotted"}]})
    assert [s.series_type for s in with_markers.series] == ["measured_marker", "fitted_line"]
    alone = cc.simulated_panel({"x_label": "Elution volume (mL)", "y_label": "RI", "series": [{"kind": "continuous"}, {"kind": "dashed_or_dotted"}]})
    assert [s.series_type for s in alone.series] == ["continuous_curve", "continuous_curve"]


def test_stacked_panels_inherit_a_shared_x_title() -> None:
    top = Panel("a", axes=[make_axis("x", None, pos=100.0), make_axis("y", "RI signal")], series=[trace()])
    middle = Panel("b", axes=[make_axis("x", None, pos=200.0), make_axis("y", "RI signal")], series=[trace()])
    bottom = Panel("c", axes=[make_axis("x", "Elution volume (mL)", pos=300.0), make_axis("y", "RI signal")], series=[trace()])
    result = classify_figure([top, middle, bottom], make_cand())
    assert result.label == "chromatogram" and result.subtype is None
    assert any("inherited_axis_role:x=EV" in e for e in top.classification.evidence)


def test_inheritance_requires_alignment() -> None:
    # Not aligned, and the tick values do not repeat: nothing to inherit.
    panel = Panel("a", axes=[make_axis("x", None, ticks=(1.0, 2.0, 4.0), start=500.0, end=600.0), make_axis("y", "RI signal")], series=[trace()])
    donor = Panel("b", axes=[make_axis("x", "Elution volume (mL)", start=0.0, end=100.0), make_axis("y", "RI signal")], series=[trace()])
    classify_figure([panel, donor], make_cand())
    assert panel.classification.subtype == "U7"


def grid_panel(panel_id: str, x_title: Optional[str], y_title: Optional[str], *, row: int, col: int, y_ticks: Sequence[float] = (40.0, 80.0, 120.0, 160.0), **kwargs: Any) -> Panel:
    """A panel of a figure grid with axes at given rows and columns (pixel positions of the axis lines)."""
    x_axis = make_axis("x", x_title, ticks=(0.8, 0.9, 1.0, 1.1), pos=1000.0 * (row + 1), start=100.0 + 700.0 * col, end=700.0 + 700.0 * col)
    y_axis = make_axis("y", y_title, ticks=y_ticks, pos=100.0 + 700.0 * col, start=100.0 + 1000.0 * row, end=700.0 + 1000.0 * row)
    return Panel(panel_id, axes=[x_axis, y_axis], series=[markers((14.0, 12.0, 10.0), MASSES, sid="s")], **kwargs)


def test_panels_of_a_grid_inherit_a_repeated_axis() -> None:
    # Stacked panels in one column print the same y axis (same column, identical numeric ticks).
    top = grid_panel("a", "K", "N", row=0, col=0)
    bottom = grid_panel("b", "K", None, row=1, col=0)
    classify_figure([top, bottom], make_cand())
    assert bottom.classification.subtype == "retention_vs_chain_length"
    assert any("inherited_axis_role:y=N" in e for e in bottom.classification.evidence)


def test_repeated_axis_needs_identical_ticks_and_the_same_column() -> None:
    top = grid_panel("a", "K", "N", row=0, col=0)
    other_ticks = grid_panel("b", "K", None, row=1, col=0, y_ticks=(40.0, 80.0, 120.0, 200.0))
    classify_figure([top, other_ticks], make_cand())
    assert other_ticks.classification.subtype == "U7"
    # Only two ticks: too little to say the axes repeat.
    top2 = grid_panel("a", "K", "N", row=0, col=0, y_ticks=(40.0, 80.0))
    short = grid_panel("b", "K", None, row=1, col=0, y_ticks=(40.0, 80.0))
    classify_figure([top2, short], make_cand())
    assert short.classification.subtype == "U7"
    # Another column of the figure with the same y ticks does not lend its title to this one.
    left = grid_panel("a", "K", "N", row=0, col=0)
    right = grid_panel("b", "K", None, row=1, col=1)
    classify_figure([left, right], make_cand())
    assert right.classification.subtype == "U7"


def test_title_without_a_role_is_not_lent() -> None:
    # A neighbour's garbled, role-less title must not be lent: it would hide the missing title.
    garbled = Panel("a", axes=[make_axis("x", "Elution volume (mL)", pos=100.0), make_axis("y", "S So", ticks=(), pos=0.0, start=0.0, end=100.0)], series=[trace()])
    untitled = Panel("b", axes=[make_axis("x", "Elution volume (mL)", pos=200.0), make_axis("y", None, ticks=(), pos=0.0, start=0.0, end=100.0)], series=[trace()])
    classify_figure([garbled, untitled], make_cand())
    assert not any("inherited_axis_role" in e for e in untitled.classification.evidence)
    assert untitled.classification.label == "chromatogram"  # (E,NONE) with a peak trace, no numeric y scale


def test_repeated_grid_axis_lends_a_title_without_a_role() -> None:
    # A grid column repeats an axis even when its title is a quantity outside the role vocabulary.
    donor = Panel("a", axes=[make_axis("x", "r", ticks=(0.0, 5.0, 10.0), pos=100.0), make_axis("y", "<R_g^2>", ticks=(10.0, 20.0, 30.0, 40.0), pos=50.0, start=0.0, end=100.0)], series=[trace()])
    repeat = Panel("b", axes=[make_axis("x", "r", ticks=(0.0, 5.0, 10.0), pos=250.0), make_axis("y", None, ticks=(10.0, 20.0, 30.0, 40.0), pos=50.0, start=150.0, end=250.0)], series=[trace()])
    classify_figure([donor, repeat], make_cand())
    assert (repeat.classification.label, repeat.classification.subtype) == ("other", "xy"), repeat.classification.evidence
    assert any("inherited_axis_role:y=UNK" in e for e in repeat.classification.evidence)
    # Without the repeated axis the same panel stays unreadable.
    alone = Panel("b", axes=[make_axis("x", "r", ticks=(0.0, 5.0, 10.0), pos=250.0), make_axis("y", None, ticks=(10.0, 20.0, 30.0, 40.0), pos=50.0, start=150.0, end=250.0)], series=[trace()])
    classify_figure([alone], make_cand())
    assert alone.classification.subtype == "U7"


def test_title_inherited_by_axes_is_noted_in_the_evidence() -> None:
    axis = make_axis("x", "t. min", pos=100.0)
    axis.title_source = "inherited"
    axis.flags.append(make_flag("axis_title_inherited", scope="axis", source_panel="a"))
    panel = Panel("b", axes=[axis, make_axis("y", "UV signal")], series=[trace()])
    result = classify_panel(panel, make_cand("Traces."))
    assert result.label == "chromatogram" and any("inherited_axis_title:x from panel a" in e for e in result.evidence)


def test_aligned_axes_with_different_tick_values_do_not_share_a_title() -> None:
    panel = Panel("a", axes=[make_axis("x", None, ticks=(100.0, 200.0, 300.0)), make_axis("y", "RI signal")], series=[trace()])
    donor = Panel("b", axes=[make_axis("x", "Elution volume (mL)", ticks=(1.0, 2.0, 3.0)), make_axis("y", "RI signal")], series=[trace()])
    classify_figure([panel, donor], make_cand())
    assert panel.classification.subtype == "U7"


def test_inset_inherits_from_its_parent() -> None:
    parent = Panel("main", axes=[make_axis("x", "m/z"), make_axis("y", "Intensity")], series=[trace()])
    inset = Panel("inset", axes=[make_axis("x", None, start=50.0, end=60.0), make_axis("y", None, start=5.0, end=9.0)], inset_of="main", series=[trace()])
    classify_figure([parent, inset], make_cand())
    assert inset.classification.subtype == "mass_spectrum"
    assert any(e.startswith("inherited_axis_role:x=MZ") for e in inset.classification.evidence)


def test_broken_axis_segments_inherit_along_the_axis_line() -> None:
    left = make_axis("x", None, pos=300.0, start=0.0, end=100.0)
    right = make_axis("x", "Retention time (min)", pos=300.0, start=120.0, end=220.0)
    left.flags.append(make_flag("broken_axis", scope="axis"))
    right.flags.append(make_flag("broken_axis", scope="axis"))
    first = Panel("s1", axes=[left, make_axis("y", "UV signal")], series=[trace()])
    second = Panel("s2", axes=[right, make_axis("y", "UV signal")], series=[trace()])
    classify_figure([first, second], make_cand())
    assert first.classification.label == "chromatogram"


def test_shared_axis_flag_points_to_the_donor() -> None:
    axis = make_axis("x", None, start=500.0, end=600.0)
    axis.flags.append(make_flag("shared_axis_calibration", scope="axis", source_panel="b"))
    panel = Panel("a", axes=[axis, make_axis("y", "RI signal")], series=[trace()])
    donor = Panel("b", axes=[make_axis("x", "Elution volume (mL)"), make_axis("y", "RI signal")], series=[trace()])
    classify_figure([panel, donor], make_cand())
    assert panel.classification.label == "chromatogram"


# --- A borrowed role supports a decision but does not make it alone (3.6) ---------------------


def side_by_side(left_y: Optional[str], right_y: Optional[str], left: Sequence[Series], right: Sequence[Series], *,
                 x_title: str = "Elution time (min)", left_ticks: Sequence[float] = (), right_ticks: Sequence[float] = ()) -> tuple[Panel, Panel]:
    """Two panels in one row: their y axes span the same height (aligned), at different x positions."""
    a = Panel("a", axes=[make_axis("x", x_title, pos=100.0, start=0.0, end=100.0), make_axis("y", left_y, ticks=left_ticks, pos=0.0)], series=list(left))
    b = Panel("b", axes=[make_axis("x", x_title, pos=100.0, start=300.0, end=400.0), make_axis("y", right_y, ticks=right_ticks, pos=300.0)], series=list(right))
    return a, b


def test_borrowed_response_role_without_a_trace_is_uncertain() -> None:
    """[306] Fig. 3a (rapid titles): degree of polymerization against elution time, three marker series, its own y title
    unread; the response role came from the neighbouring chromatogram panel only, and R7 decided chromatogram on it."""
    cal = [markers((10.0, 20.0, 30.0), (5.0, 10.0, 15.0), sid=f"m{i}") for i in range(3)]
    a, b = side_by_side(None, "RI signal", cal, [trace()], left_ticks=(5.0, 10.0, 15.0))
    classify_figure([a, b], make_cand())
    c = a.classification
    assert (c.label, c.subtype) == ("uncertain", "U9"), c.evidence
    assert "rule:R7" in c.evidence and "blocked:chromatogram" in c.evidence and "no_own_trace" in c.evidence
    assert "inherited_role_unconfirmed:y=R from panel b" in c.evidence
    assert any(f.code == "classification_low_evidence" for f in a.flags)
    assert b.classification.label == "chromatogram"
    # Chromatogram wording does not stand in for the missing trace.
    a, b = side_by_side(None, "RI signal", cal, [trace()], left_ticks=(5.0, 10.0, 15.0))
    classify_figure([a, b], make_cand("Chromatograms of the samples."))
    assert a.classification.subtype == "U9", a.classification.evidence


def test_borrowed_response_role_with_an_own_trace_stays_a_chromatogram() -> None:
    a, b = side_by_side("RI signal", None, [trace()], [trace("t2", center=80.0)])
    classify_figure([a, b], make_cand())
    assert b.classification.label == "chromatogram", b.classification.evidence
    assert "inherited_axis_role:y=R from panel a" in b.classification.evidence


def stacked(y_titles: Sequence[Optional[str]], series: Sequence[Sequence[Series]], ticks: Sequence[float] = (0.0, 50.0, 100.0, 150.0)) -> list[Panel]:
    """Panels stacked in one column; one y title printed for all, the y axes repeat the same tick values."""
    panels = []
    for i, (title, own) in enumerate(zip(y_titles, series)):
        top = 150.0 * i
        x_axis = make_axis("x", "Elution volume (mL)", pos=top + 100.0)
        y_axis = make_axis("y", title, ticks=ticks, pos=0.0, start=top, end=top + 100.0)
        panels.append(Panel("abc"[i], axes=[x_axis, y_axis], series=list(own)))
    return panels


def test_stacked_chromatograms_sharing_one_y_title_keep_their_label() -> None:
    panels = stacked([None, "RI signal", None], [[trace("t1")], [trace("t2")], [trace("t3")]])
    result = classify_figure(panels, make_cand())
    assert result.label == "chromatogram" and result.subtype is None
    for panel in panels:
        assert panel.classification.label == "chromatogram", (panel.panel_id, panel.classification.evidence)
        assert not any(e.startswith("inherited_role_unconfirmed") for e in panel.classification.evidence)
    assert "inherited_axis_role:y=R from panel b" in panels[0].classification.evidence


def test_repeated_ticks_do_not_replace_the_trace_of_a_chromatogram() -> None:
    # The column repeats the response axis exactly, but the top panel draws markers: no detector trace of its own.
    panels = stacked([None, "RI signal", None], [[markers((10.0, 20.0, 30.0), (40.0, 80.0, 120.0))], [trace("t2")], [trace("t3")]])
    classify_figure(panels, make_cand())
    c = panels[0].classification
    assert (c.label, c.subtype) == ("uncertain", "U9") and "no_own_trace" in c.evidence, c.evidence


def test_borrowed_role_needs_own_evidence_for_other_decisions() -> None:
    # R15 on an aligned axis whose ticks confirm nothing (no numbers to compare): no evidence of the panel's own.
    left = Panel("a", axes=[make_axis("x", "K", pos=100.0), make_axis("y", "N", ticks=(), pos=0.0)], series=[markers((0.2, 0.4, 0.6), (10.0, 20.0, 30.0))])
    right = Panel("b", axes=[make_axis("x", "K", pos=100.0, start=300.0, end=400.0), make_axis("y", None, ticks=(), pos=300.0)], series=[markers((0.2, 0.4, 0.6), (10.0, 20.0, 30.0))])
    classify_figure([left, right], make_cand())
    c = right.classification
    assert (c.label, c.subtype) == ("uncertain", "U9"), c.evidence
    assert "blocked:other/retention_vs_chain_length" in c.evidence and "no_own_evidence" in c.evidence
    assert left.classification.subtype == "retention_vs_chain_length"


def test_borrowed_mz_role_needs_a_trace_or_wording() -> None:
    def pair() -> tuple[Panel, Panel]:
        top = Panel("a", axes=[make_axis("x", "m/z", pos=100.0), make_axis("y", "Intensity", pos=0.0)], series=[trace()])
        below = Panel("b", axes=[make_axis("x", None, ticks=(), pos=250.0), make_axis("y", "Intensity", pos=0.0, start=150.0, end=250.0)],
                      series=[markers((10.0, 20.0, 30.0), (1.0, 2.0, 3.0))])
        return top, below

    top, below = pair()
    classify_figure([top, below], make_cand())
    assert below.classification.subtype == "U9" and "blocked:other/mass_spectrum" in below.classification.evidence, below.classification.evidence
    top, below = pair()
    classify_figure([top, below], make_cand("MALDI-TOF mass spectra of the fractions."))
    assert below.classification.subtype == "mass_spectrum", below.classification.evidence


def test_borrowed_role_that_changes_only_the_subtype_needs_own_evidence() -> None:
    # Own roles: a molar-mass x axis, an unread y title, a trace and MMD wording (other/mwd by R6). The y role borrowed
    # from the neighbour (ln k) would make it other/retention_vs_chain_length: same class, but the subtype rests on the
    # borrowed role alone and contradicts the panel's own evidence, so it is not decided.
    left = Panel("a", axes=[make_axis("x", "M (g/mol)", ticks=(1e3, 1e4, 1e5), pos=100.0), make_axis("y", "ln k", ticks=(0.0, 1.0, 2.0), pos=0.0)],
                 series=[markers((1e3, 1e4, 1e5), (0.5, 1.0, 1.5))])
    right = Panel("b", axes=[make_axis("x", "M (g/mol)", ticks=(1e3, 1e4, 1e5), pos=100.0, start=300.0, end=400.0), make_axis("y", None, ticks=(), pos=300.0)],
                  series=[trace()])
    classify_figure([left, right], make_cand("Molar mass distributions of the samples."))
    c = right.classification
    assert (c.label, c.subtype) == ("uncertain", "U9"), c.evidence
    assert "blocked:other/retention_vs_chain_length" in c.evidence and "no_own_evidence" in c.evidence


def test_borrowed_role_is_confirmed_by_the_rows_wording_or_an_own_signal_trace() -> None:
    # R13 on a borrowed conversion axis (no ticks to compare): U9 without wording, kinetics with the kinetic wording R13 reads.
    def kinetics() -> tuple[Panel, Panel]:
        a = Panel("a", axes=[make_axis("x", "Time (h)", pos=100.0), make_axis("y", "Conversion (%)", ticks=(0.0, 20.0, 40.0, 60.0, 80.0), pos=0.0)],
                  series=[markers((1.0, 2.0, 3.0), (20.0, 40.0, 60.0))])
        b = Panel("b", axes=[make_axis("x", "Time (h)", pos=100.0, start=300.0, end=400.0), make_axis("y", None, ticks=(), pos=300.0)],
                  series=[markers((1.0, 2.0, 3.0), (25.0, 45.0, 65.0))])
        return a, b

    a, b = kinetics()
    classify_figure([a, b], make_cand())
    assert b.classification.subtype == "U9" and "blocked:other/kinetics" in b.classification.evidence, b.classification.evidence
    a, b = kinetics()
    classify_figure([a, b], make_cand("Kinetics of the polymerization."))
    assert (b.classification.label, b.classification.subtype) == ("other", "kinetics"), b.classification.evidence
    # R5 on a borrowed w(log M) axis: the panel's own continuous trace confirms a distribution; markers alone do not.
    def distribution(own: Sequence[Series]) -> Panel:
        a = Panel("a", axes=[make_axis("x", "M (g/mol)", ticks=(1e3, 1e4, 1e5), pos=100.0), make_axis("y", "w(log M)", ticks=(0.0, 0.5, 1.0), pos=0.0)], series=[trace()])
        b = Panel("b", axes=[make_axis("x", "M (g/mol)", ticks=(1e3, 1e4, 1e5), pos=100.0, start=300.0, end=400.0), make_axis("y", None, ticks=(), pos=300.0)],
                  series=list(own))
        classify_figure([a, b], make_cand())
        return b

    assert distribution([trace("t2")]).classification.subtype == "mwd"
    assert distribution([markers((1e3, 1e4, 1e5), (0.2, 0.8, 0.3))]).classification.subtype == "U9"


def test_borrowed_role_that_does_not_decide_leaves_the_outcome() -> None:
    # An own m/z title decides R3 whatever the borrowed y role: nothing to check.
    left = Panel("a", axes=[make_axis("x", "m/z", pos=100.0), make_axis("y", "Intensity", ticks=(), pos=0.0)], series=[trace()])
    right = Panel("b", axes=[make_axis("x", "m/z", pos=100.0, start=300.0, end=400.0), make_axis("y", None, ticks=(), pos=300.0)],
                  series=[markers((10.0, 20.0, 30.0), (1.0, 2.0, 3.0))])
    classify_figure([left, right], make_cand())
    assert right.classification.subtype == "mass_spectrum", right.classification.evidence
    assert "inherited_axis_role:y=R from panel a" in right.classification.evidence


# --- Flags and determinism --------------------------------------------------------------------


def test_flags_are_set_once_and_replaced_on_repeat() -> None:
    panel = make_panel("Elution volume (mL)", "RI signal", trace())
    cand = make_cand("Critical diagram of PS.")
    classify_panel(panel, cand)
    classify_panel(panel, cand)
    assert [f.code for f in panel.flags].count("classification_conflict") == 1
    panel.flags.append(make_flag("no_series_found", scope="panel"))
    classify_panel(panel, make_cand("Chromatograms."))
    assert not any(f.code == "classification_conflict" for f in panel.flags)
    assert any(f.code == "no_series_found" for f in panel.flags)


def test_low_evidence_and_unsupported_flags() -> None:
    weak = Panel("main", axes=[make_axis("x", "Elution volume (mL)"), make_axis("y", None)])
    classify_panel(weak, make_cand())
    assert any(f.code == "classification_low_evidence" for f in weak.flags)
    contour = make_panel("SEC elution volume (mL)", "HPLC elution volume (mL)")
    classify_panel(contour, make_cand())
    assert any(f.code == "unsupported_plot_type" for f in contour.flags)


def test_classification_is_deterministic() -> None:
    def build() -> list[Panel]:
        return [em_panel(panel_id="a", *contrast_series("60:40", "50:50", "45:55")), chrom_panel("b")]

    first = classify_figure(build(), make_cand(CAPTION_AB))
    second = classify_figure(build(), make_cand(CAPTION_AB))
    assert first == second


# --- Benchmark truth --------------------------------------------------------------------------


def _one_case_per_recipe() -> list[gen.BenchmarkCase]:
    by_recipe: dict[str, gen.BenchmarkCase] = {}
    for case in gen.list_cases(None):
        if case.recipe.recipe_id not in by_recipe or case.delivery.key == "vector":
            by_recipe[case.recipe.recipe_id] = case
    return list(by_recipe.values())


RECIPE_IDS = sorted({case.recipe.recipe_id for case in gen.list_cases(None)})


@pytest.fixture(scope="session")
def recipe_truth(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, Any]]:
    """Truth records for one rendering of every benchmark recipe."""
    out = tmp_path_factory.mktemp("classify_truth")
    gen.generate_cases(_one_case_per_recipe(), out, gen.DEFAULT_SEED)
    truth: dict[str, dict[str, Any]] = {}
    for path in sorted((out / "truth").iterdir()):
        record = json.loads(path.read_text(encoding="utf-8"))
        truth[record["attributes"]["recipe"]] = record
    return truth


def _truth_axis(spec: dict[str, Any], orientation: str, role: str, rect: tuple[float, ...], segment: bool) -> Axis:
    x0, y0, x1, y1 = rect
    side = spec["side"]
    position = {"bottom": y1, "top": y0, "left": x0, "right": x1}[side]
    start, end = (x0, x1) if orientation == "x" else (y0, y1)
    ticks = [Tick(pos=float(v), value=float(v) if spec.get("numeric", True) else None, label=str(label)) for v, label in zip(spec["ticks"], spec["tick_labels"])]
    axis = Axis(
        orientation=orientation,
        side=side,
        role=role,
        ticks=ticks,
        title_raw=spec["label"] or None,
        title_source="pdf_text" if spec["label"] else None,
        title_conf=100.0 if spec["label"] else None,
        quantity=spec.get("quantity"),
        unit=spec.get("unit"),
        multiplier=spec.get("multiplier"),
        is_log_quantity=bool(spec.get("is_log_quantity")),
        calibration=AxisCalibration(scale="log10" if spec["scale"] == "log" else "linear", slope=1.0, intercept=0.0, method="truth"),
        limits=(float(spec["limits"][0]), float(spec["limits"][1])),
        line_pos=float(position),
        line_start=float(start),
        line_end=float(end),
    )
    if segment:
        axis.flags.append(make_flag("broken_axis", scope="axis"))
    return axis


def _truth_panel(spec: dict[str, Any], *, with_labels: bool = True) -> Panel:
    rect = tuple(float(v) for v in spec["plot_rect_pt"])
    panel = Panel(spec["panel_id"], printed_label=spec.get("printed_label"), plot_rect=rect, inset_of=spec.get("inset_of"))
    segment = spec.get("segment_of") is not None
    for axis_spec, orientation, role in ((spec.get("x"), "x", "primary"), (spec.get("y"), "y", "primary"), (spec.get("y2"), "y", "secondary")):
        if axis_spec is not None:
            panel.axes.append(_truth_axis(axis_spec, orientation, role, rect, segment))
    for series in spec.get("series", []):
        x, y = np.asarray(series["x"], dtype=float), np.asarray(series["y"], dtype=float)
        u, v = gen.panel_to_page(spec, x, y, series["y_axis"])
        panel.series.append(
            Series(series["series_id"], series["type"], u=np.asarray(u), v=np.asarray(v), x=x, y=y, y_axis_role=series["y_axis"], label=series.get("label") if with_labels else None)
        )
    if with_labels and spec.get("legend"):
        panel.legend_entries = [{"label": entry.get("label")} for entry in spec["legend"]["entries"]]
    return panel


def _truth_candidate(record: dict[str, Any], *, with_text: bool = True) -> FigureCandidate:
    number = re.search(r"(\d+)", record["figure_label"] or "")
    return FigureCandidate(
        figure_key=record["case_id"],
        pdf_path="benchmark",
        page_number=int(record["page_number"]),
        page_size_pt=tuple(record["page_size_pt"]),
        bbox_pt=tuple(record["figure_bbox_pt"]),
        figure_label=record["figure_label"],
        figure_number=None if number is None else number.group(1),
        caption=record["caption"] if with_text else "",
        mentions=list(record["citing_sentences"]) if with_text else [],
        is_scheme=record["expected_subtype"] == "scheme",
    )


@pytest.mark.parametrize("recipe", RECIPE_IDS)
def test_benchmark_truth_gets_its_expected_class(recipe: str, recipe_truth: dict[str, dict[str, Any]]) -> None:
    record = recipe_truth[recipe]
    panels = [_truth_panel(p) for p in record["panels"]]
    result = classify_figure(panels, _truth_candidate(record))
    assert result.label in record["acceptable_classes"], result.evidence
    for panel, spec in zip(panels, record["panels"]):
        assert panel.classification.label == spec["expected_class"], (spec["panel_id"], panel.classification.evidence)


def test_benchmark_figure_label_matches_the_generator_convention(recipe_truth: dict[str, dict[str, Any]]) -> None:
    for recipe, record in recipe_truth.items():
        panels = [_truth_panel(p) for p in record["panels"]]
        assert classify_figure(panels, _truth_candidate(record)).label == record["expected_class"]


def test_axes_and_series_without_text_never_give_a_critical_diagram(recipe_truth: dict[str, dict[str, Any]]) -> None:
    """Without caption, citing sentences and series names, varied condition cannot be established."""
    for recipe, record in recipe_truth.items():
        panels = [_truth_panel(p, with_labels=False) for p in record["panels"]]
        classify_figure(panels, _truth_candidate(record, with_text=False))
        labels = {p.classification.label for p in panels}
        assert "critical_diagram" not in labels, recipe


def test_measured_slopes_agree_with_the_generator_modes(recipe_truth: dict[str, dict[str, Any]]) -> None:
    """Each series' slope sign must match its elution mode in the generator (independent truth)."""
    checked = 0
    for record in recipe_truth.values():
        for spec in record["panels"]:
            modes = [s.get("elution_mode") for s in spec.get("series", []) if s["type"] == "measured_marker"]
            if len(modes) < 2 or not any(modes) or spec["expected_class"] != "critical_diagram":
                continue
            panel = _truth_panel(spec)
            slopes = slopes_in(classify_panel(panel, _truth_candidate(record)))
            assert len(slopes) == len(modes), spec["panel_id"]
            for slope, mode in zip(slopes, modes):
                checked += 1
                if mode == "sec":
                    assert slope <= -0.02, (record["case_id"], slope, mode)
                elif mode == "lac":
                    assert slope >= 0.02, (record["case_id"], slope, mode)
                elif mode == "critical":
                    assert abs(slope) <= 0.02, (record["case_id"], slope, mode)
    assert checked >= 20


# --- Census evaluator -------------------------------------------------------------------------


def census_panel(**overrides: Any) -> dict[str, Any]:
    panel: dict[str, Any] = {
        "panel_id": "main",
        "class": "chromatogram",
        "subtype": "SEC trace",
        "x_label": "Elution volume (mL)",
        "y_label": "RI signal (a.u.)",
        "secondary_y_label": None,
        "x_scale": "linear",
        "y_scale": "none",
        "x_tick_labels": ["10", "12", "14"],
        "y_tick_labels": [],
        "secondary_y_tick_labels": None,
        "series": [{"label": "PS", "kind": "continuous"}],
        "notes": "free text from the annotator",
        "difficulties": ["low resolution"],
    }
    panel.update(overrides)
    return panel


def write_gold(tmp_path: Path) -> Path:
    gold = tmp_path / "gold"
    gold.mkdir()
    (gold / "split.json").write_text(json.dumps({"dev": ["dev one.pdf"], "holdout": ["[9] secret.pdf"]}), encoding="utf-8")
    entries = [
        {"pdf": "dev one.pdf", "corpus": "test", "figures": [{"page": 2, "figure_id": "Fig. 1", "panels": [census_panel()]}]},
        {"pdf": "[9] secret.pdf", "corpus": "test", "figures": [{"page": 3, "figure_id": "Fig. 9", "panels": [census_panel()]}]},
    ]
    (gold / "census_mixed.json").write_text(json.dumps(entries), encoding="utf-8")
    return gold


def test_load_census_returns_only_the_requested_split(tmp_path: Path) -> None:
    gold = write_gold(tmp_path)
    assert [e["pdf"] for e in cc.load_census("dev", gold)] == ["dev one.pdf"]
    assert [e["pdf"] for e in cc.load_census("holdout", gold)] == ["[9] secret.pdf"]
    with pytest.raises(ValueError):
        cc.load_census("everything", gold)


def test_dev_evaluation_does_not_see_holdout_figures(tmp_path: Path) -> None:
    gold = write_gold(tmp_path)
    evaluation = cc.evaluate_census("dev", [], gold, candidates_by_pdf={"dev one.pdf": []})
    assert {p.pdf for p in evaluation.panels} == {"dev one.pdf"}
    assert {f.figure_id for f in evaluation.figures} == {"Fig. 1"}


def test_simulation_ignores_census_labels_and_free_text() -> None:
    plain = census_panel(class_="x")
    altered = census_panel(**{"class": "critical_diagram", "subtype": "critical diagram", "notes": "critical diagram", "difficulties": ["calibration"]})
    cand = make_cand("Traces of the polymers.")
    assert classify_figure([cc.simulated_panel(plain)], cand) == classify_figure([cc.simulated_panel(altered)], cand)


def test_simulated_panel_fields() -> None:
    panel = cc.simulated_panel(census_panel(y_label="Molar mass (g/mol)", y_scale="log", y_tick_labels=["1000", "10000"], series=[{"label": "60:40", "kind": "markers_with_line"}]))
    y_axis = panel.axis("y")
    assert y_axis.title_raw == "Molar mass (g/mol)" and y_axis.calibration.scale == "log10"
    assert [t.value for t in y_axis.ticks] == [1000.0, 10000.0]
    assert panel.series[0].series_type == "measured_marker" and panel.series[0].label == "60:40"
    assert panel.legend_entries == [{"label": "60:40", "series_id": "s1"}]
    assert cc.simulated_panel(census_panel(), use_series_labels=False).series[0].label is None


def test_simulated_panel_without_axes_or_titles_is_empty() -> None:
    assert cc.simulated_panel(census_panel(x_label=None, y_label=None, x_scale="none", x_tick_labels=[], series=[])).axes == []


def test_candidate_matching_by_label_and_page() -> None:
    near = make_cand(number="2")
    near.page_number = 5
    far = make_cand(number="2")
    far.page_number = 9
    scheme = make_cand(number="2", is_scheme=True)
    scheme.page_number = 5
    assert cc.match_candidate([far, near, scheme], {"figure_id": "FIGURE 2", "page": 5}) is near
    assert cc.match_candidate([far, near, scheme], {"figure_id": "Scheme 2", "page": 5}) is scheme
    assert cc.match_candidate([far, near], {"figure_id": "Fig. 3", "page": 5}) is None


def test_expected_figure_label_convention() -> None:
    assert cc.expected_figure_label(["chromatogram", "critical_diagram", "other"]) == "critical_diagram"
    assert cc.expected_figure_label(["calibration_curve", "chromatogram"]) == "chromatogram"
    assert cc.expected_figure_label(["calibration_curve", "other"]) == "other"


def test_confusion_matrix_totals(tmp_path: Path) -> None:
    gold = write_gold(tmp_path)
    evaluation = cc.evaluate_census("dev", [], gold, candidates_by_pdf={"dev one.pdf": []})
    matrix = cc.confusion_matrix(evaluation)
    assert sum(v for row in matrix.values() for v in row.values()) == len(evaluation.panels)
    assert matrix["chromatogram"]["chromatogram"] == 1
    report = cc.format_report(evaluation)
    assert "split=dev" in report and "chromatogram" in report


def test_dev_census_titles_alone_never_give_a_critical_diagram_or_a_wrong_chromatogram() -> None:
    """Real census axis data, without captions or series names: (E,M) panels must stay uncertain."""
    entries = cc.load_census("dev")
    evaluation = cc.evaluate_census("dev", [], candidates_by_pdf={e["pdf"]: [] for e in entries}, use_series_labels=False)
    assert evaluation.panels
    assert not [p for p in evaluation.panels if p.predicted == "critical_diagram"]
    for outcome in evaluation.panels:
        if outcome.predicted == "chromatogram":
            assert outcome.census_class == "chromatogram", (outcome.pdf, outcome.figure_id, outcome.panel_id)


def _corpus_dirs() -> list[Path]:
    """The corpus folders; ``CHROMFIG_PDF_DIRS`` replaces the search for copies outside the repository."""
    if os.environ.get("CHROMFIG_PDF_DIRS"):
        return cc.default_pdf_dirs()
    return [TEST_PDFS, FULL_SET] if TEST_PDFS.is_dir() and FULL_SET.is_dir() else []


@lru_cache(maxsize=1)
def _dev_evaluation() -> cc.CensusEvaluation:
    from chromfig.ocr import OcrEngine

    engine = OcrEngine()
    return cc.evaluate_census("dev", _corpus_dirs(), ocr=engine if engine.available else None)


def test_dev_census_measurement_with_real_captions() -> None:
    if not _corpus_dirs():
        pytest.skip("corpus not available")
    evaluation = _dev_evaluation()
    assert not evaluation.missing_pdfs
    assert len(evaluation.panels) == 312
    matrix = cc.confusion_matrix(evaluation)
    wrong = [p for p in evaluation.panels if not p.correct and p.predicted != "uncertain"]
    assert not wrong, [cc._describe(p) for p in wrong]
    for census_class in ("calibration_curve", "other", "chromatogram"):
        assert matrix[census_class]["critical_diagram"] == 0
    assert matrix["critical_diagram"]["critical_diagram"] >= 29
    # 144 before the last repair round: [223] Fig. 8 (a peak-shaped curve read against a mol-% axis, no response axis)
    # is now uncertain/U6 by the R10 rule (3.6), on purpose; the floor follows.
    assert matrix["chromatogram"]["chromatogram"] >= 143
    assert matrix["calibration_curve"]["other"] == 6
    assert matrix["other"]["other"] == 124
    calibration = [p for p in evaluation.panels if p.census_class == "calibration_curve"]
    assert all(p.predicted_subtype == "calibration_curve" for p in calibration)


# --- Last repair round: residual holes found by the checker of the first round -----------------


def test_unresolved_scope_wording_of_one_clause_does_not_decide_another_panel() -> None:
    """classify-1 residual (V1b): panel letters unread, 'critical diagram' only in clause (a); an SEC-only panel."""
    cand = make_cand("Fig. 4. (a) Critical diagram of PMMA in acetone/cyclohexane; (b) PMMA standards in THF.", number="4")
    result = classify_panel(em_panel(sec_series(), panel_id="p2"), cand)
    assert result.label == "uncertain", result.evidence
    assert "caption_wording_unattributed:named_cd" in result.evidence


def test_unresolved_scope_own_evidence_still_decides() -> None:
    """The same caption: a panel with its own varied-condition labels and slope contrast is still a critical diagram."""
    cand = make_cand("Fig. 4. (a) Critical diagram of PMMA in acetone/cyclohexane; (b) PMMA standards in THF.", number="4")
    panel = em_panel(*contrast_series("THF/hexane 60:40", "THF/hexane 50:50", "THF/hexane 40:60"), panel_id="p1")
    result = classify_panel(panel, cand)
    assert result.label == "critical_diagram" and result.evidence[0] == "rule:D5", result.evidence


def test_unresolved_scope_wording_said_of_every_panel_decides() -> None:
    """Wording before the first panel marker, or in every clause alike, applies to every panel."""
    contrast = contrast_series()
    in_prefix = make_cand("Fig. 4. Critical diagrams of PS: (a) on silica; (b) on C18.", number="4")
    assert classify_panel(em_panel(*contrast, panel_id="p1"), in_prefix).label == "critical_diagram"
    in_every = make_cand("Fig. 4. (a) PS at the CAP on silica; (b) PS at the CAP on C18.", number="4")
    result = classify_panel(em_panel(*contrast, panel_id="p2"), in_every)
    assert result.label == "critical_diagram" and "ct:caption" in result.evidence, result.evidence
    in_one = make_cand("Fig. 4. (a) PS at the CAP on silica; (b) PS on C18.", number="4")
    result = classify_panel(em_panel(*contrast, panel_id="p2"), in_one)
    assert result.label == "uncertain" and "caption_wording_unattributed:ct" in result.evidence, result.evidence


def test_unresolved_scope_figure_wide_name_contradicted_by_own_series_is_uncertain() -> None:
    """A name said of every panel decides only where the panel's own series do not contradict it."""
    cand = make_cand("Fig. 4. Critical diagram of PS: (a) on silica; (b) on C18.", number="4")
    sec_only = classify_panel(em_panel(sec_series(), panel_id="p1"), cand)
    assert (sec_only.label, sec_only.subtype) == ("uncertain", "U1") and sec_only.conflicts, sec_only.evidence
    resolved = classify_panel(em_panel(sec_series(), panel_id="a"), cand)  # letter read: the clause is the panel's own
    assert resolved.label == "critical_diagram"
    calibration = make_cand("Fig. 4. Calibration of PS: (a) on silica; (b) on C18.", number="4")
    mixed = classify_panel(em_panel(*contrast_series(), panel_id="p1"), calibration)
    assert (mixed.label, mixed.subtype) == ("uncertain", "U1") and mixed.conflicts, mixed.evidence


def test_opposite_sign_contrast_needs_a_shared_mass_range() -> None:
    """classify-2 residual (V2a/V2b): a stub at one end with a slightly positive slope is not an adsorption series."""
    cand = make_cand("Fig. 2. log M versus elution volume of PS at critical conditions of PMMA.")
    # Slopes +0.035 and +0.029 of the axis per decade (LAC-like by sign), spanning 0.52 and 0.70 decades at the two ends of the 2 decades of the SEC series (shared fraction 0.26 and 0.35).
    for stub in (markers((40.0, 40.9, 41.8), (3e4, 5e4, 1e5)), markers((60.0, 61.0, 62.0), (1e3, 2e3, 5e3))):
        result = classify_panel(em_panel(sec_series(sid="a"), stub), cand)
        assert result.label == "uncertain" and "slope_contrast" not in result.evidence, result.evidence
    full = markers(LAC_ELUTION, MASSES, sid="b")  # an adsorption series over the same range still contrasts
    result = classify_panel(em_panel(sec_series(sid="a"), full), cand)
    assert result.label == "critical_diagram" and "slope_contrast" in result.evidence, result.evidence


def test_r10_gradient_program_returning_to_start_is_not_a_chromatogram() -> None:
    """classify-7 residual (V7a): a trapezoid program 0 -> 100 -> 0 % rises and falls like a peak."""
    u = np.linspace(0.0, 300.0, 300)
    program = Series("g", "continuous_curve", u=u, v=np.interp(u, [0, 20, 200, 220, 250, 300], [500, 500, 200, 200, 500, 500]))
    assert cc_is_trace(program, ClassifyConfig())  # the shape test alone cannot tell it from a trace
    result = classify_panel(make_panel("Elution volume (mL)", "THF (vol%)", program), make_cand("Gradient program, including the return to initial conditions."))
    assert (result.label, result.subtype) == ("uncertain", "U6") and "peak_shaped_curve_on_composition_axis" in result.evidence


def test_ms_wording_in_a_citing_sentence_counts() -> None:
    """classify-5 residual (V5a): the caption says 'spectrum ... chromatogram', the text names MALDI-TOF."""
    panel = Panel("main", axes=[make_axis("x", "Mass (Da)", ticks=(1000.0, 2000.0, 3000.0)), make_axis("y", "Intensity (a.u.)")], series=[trace()])
    cand = make_cand("Fig. 7. Spectrum of fraction 2 taken from the LCCC chromatogram.", ["The MALDI-TOF spectrum (Fig. 7) shows the oligomer series."], number="7")
    result = classify_panel(panel, cand)
    assert (result.label, result.subtype) == ("uncertain", "U4") and result.conflicts, result.evidence


def test_unit_only_title_that_no_elution_axis_carries_is_not_a_scrap() -> None:
    """classify-6 residual (V6): x title 'nm' (the lambda lost) under a UV band is not read as a chromatogram."""
    cand = make_cand("Fig. 9. UV spectrum at the apex of the main peak of the chromatogram.", number="9")
    panel = Panel("main", axes=[make_axis("x", "nm", ticks=(250.0, 300.0, 350.0)), make_axis("y", "Absorbance", ticks=(0.0, 0.5, 1.0))], series=[trace()])
    result = classify_panel(panel, cand)
    assert (result.label, result.subtype) == ("uncertain", "U7") and "unit_only_title:nm" in result.evidence, result.evidence
    # A unit of volume or time is what an elution axis carries: such a title stays an unresolved scrap (R9).
    panel = Panel("main", axes=[make_axis("x", "mL", ticks=(5.0, 10.0, 15.0)), make_axis("y", "Absorbance", ticks=(0.0, 0.5, 1.0))], series=[trace()])
    assert classify_panel(panel, cand).label == "chromatogram"
    # cm3 is a unit of volume too (checker round 6: it was read as a non-elution unit).
    for title in ("cm3", "cm³", "(cm^3)"):
        panel = Panel("main", axes=[make_axis("x", title, ticks=(5.0, 10.0, 15.0)), make_axis("y", "Absorbance", ticks=(0.0, 0.5, 1.0))], series=[trace()])
        result = classify_panel(panel, cand)
        assert result.label == "chromatogram" and not any(e.startswith("unit_only_title") for e in result.evidence), (title, result.evidence)


def test_census_splits_are_those_of_evaluate() -> None:
    from chromfig.benchmark import evaluate as ev

    assert cc.SPLITS is ev.CENSUS_SPLITS


def test_load_census_refuses_a_pdf_listed_in_two_splits(tmp_path: Path) -> None:
    gold = write_gold(tmp_path)
    split = {"dev": ["dev one.pdf"], "holdout": ["[9] secret.pdf"], "holdout_touched": ["dev one.pdf"]}
    (gold / "split.json").write_text(json.dumps(split), encoding="utf-8")
    with pytest.raises(ValueError, match="more than one split"):
        cc.load_census("dev", gold)


def test_load_census_reads_the_touched_split(tmp_path: Path) -> None:
    gold = write_gold(tmp_path)
    split = {"dev": ["dev one.pdf"], "holdout": [], "holdout_touched": ["[9] secret.pdf"]}
    (gold / "split.json").write_text(json.dumps(split), encoding="utf-8")
    assert [e["pdf"] for e in cc.load_census("holdout_touched", gold)] == ["[9] secret.pdf"]


def test_census_dashed_fit_beside_markers_is_not_read_as_a_trace() -> None:
    """Without coordinates a dashed line would pass as a chromatographic trace (D2); beside markers it is a fit."""
    census = {
        "x_label": "Elution volume (mL)", "y_label": "Molar mass (g/mol)", "x_tick_labels": ["5", "10"], "y_tick_labels": ["1000", "100000"],
        "x_scale": "linear", "y_scale": "log", "series": [{"kind": "markers_only"}, {"kind": "dashed_or_dotted"}],
    }
    panel = cc.simulated_panel(census)
    classify_figure([panel], make_cand("Fig. 3. Molar mass against elution volume of PS standards."))
    assert panel.classification.evidence[0] != "rule:D2" and "chromatographic_trace" not in panel.classification.evidence, panel.classification.evidence


def test_unattributed_calibration_name_blocks_an_unnamed_critical_diagram() -> None:
    """Letters unread, 'calibration' in one clause: the panel may be that calibration, so own D5 evidence cannot decide."""
    cand = make_cand("Fig. 4. (a) Calibration of the column with PS standards; (b) PS in THF/hexane.", number="4")
    panel = em_panel(*contrast_series("THF/hexane 60:40", "THF/hexane 50:50", "THF/hexane 40:60"), panel_id="p1")
    result = classify_panel(panel, cand)
    assert (result.label, result.subtype) == ("uncertain", "U1") and "named_cal_unattributed" in result.evidence, result.evidence


def test_unattributed_critical_name_blocks_a_calibration() -> None:
    """'Calibration' said of every panel, 'critical diagram' in one clause: no panel is decided a calibration."""
    cand = make_cand("Fig. 4. Calibration curves of PS: (a) on silica; (b) critical diagram on C18.", number="4")
    result = classify_panel(em_panel(sec_series(), panel_id="p1"), cand)
    assert (result.label, result.subtype) == ("uncertain", "U1") and "named_cd_unattributed" in result.evidence, result.evidence


def test_unattributed_wording_blocks_decisions_that_rest_on_its_absence() -> None:
    """MS wording in one clause blocks R9 for a panel whose letter is unread; it does not decide a mass spectrum."""
    cand = make_cand("Fig. 5. Chromatograms and spectra of fraction 3: (a) MALDI-TOF MS; (b) UV detection.", number="5")
    panel = Panel("p2", axes=[make_axis("x", None), make_axis("y", "Absorbance", ticks=(0.0, 0.5, 1.0))], series=[trace()])
    result = classify_panel(panel, cand)
    assert (result.label, result.subtype) == ("uncertain", "U7") and "caption_wording_unattributed:ms" in result.evidence, result.evidence


def test_ms_wording_in_a_citing_sentence_decides_no_mass_spectrum() -> None:
    """Cited MS wording only blocks: without other evidence a molar-mass axis with a response stays uncertain."""
    panel = Panel("main", axes=[make_axis("x", "Mass (Da)", ticks=(1000.0, 2000.0, 3000.0)), make_axis("y", "Intensity (a.u.)")], series=[trace()])
    result = classify_panel(panel, make_cand("Fig. 7. Fraction 2.", ["Fraction 2 was also analysed by MALDI-TOF MS (Fig. 7)."], number="7"))
    assert (result.label, result.subtype) == ("uncertain", "U4"), result.evidence


# --- Integration round: caption mapping phrases go through the panel attribution ---------------


MAPPING_IN_ONE_CLAUSE = "Fig. 4. (a) PS in THF/hexane, numbers denote vol.-% THF; (b) PS standards on C18."


def test_unresolved_scope_mapping_phrase_of_another_panel_does_not_make_bare_numbers_a_condition() -> None:
    """Checker round 6, problem 1: letters unread, the mapping phrase stands in clause (a) only. It may describe
    another panel's numbers, so this panel's bare numbers are no varied condition and D5 does not decide."""
    panel = em_panel(*contrast_series("100", "75", "60"), panel_id="p2")
    result = classify_panel(panel, make_cand(MAPPING_IN_ONE_CLAUSE, number="4"))
    assert result.label == "uncertain" and "vc:legend" not in result.evidence, result.evidence
    assert "caption_wording_unattributed:vc_mapping" in result.evidence, result.evidence


def test_mapping_phrase_said_of_every_panel_or_in_the_panels_clause_still_decides() -> None:
    """The same labels: a mapping phrase before the first marker applies to every panel; with the letter read,
    the phrase in the panel's own clause applies to it and the phrase in another clause does not."""
    prefix = make_cand("Fig. 4. Numbers denote vol.-% THF. (a) PS on silica; (b) PS on C18.", number="4")
    result = classify_panel(em_panel(*contrast_series("100", "75", "60"), panel_id="p2"), prefix)
    assert result.label == "critical_diagram" and "vc:legend" in result.evidence, result.evidence
    own = classify_panel(em_panel(*contrast_series("100", "75", "60"), panel_id="a"), make_cand(MAPPING_IN_ONE_CLAUSE, number="4"))
    assert own.label == "critical_diagram" and "vc:legend" in own.evidence, own.evidence
    other = classify_panel(em_panel(*contrast_series("100", "75", "60"), panel_id="b"), make_cand(MAPPING_IN_ONE_CLAUSE, number="4"))
    assert other.label == "uncertain" and "vc:legend" not in other.evidence, other.evidence


def test_unattributed_mapping_phrase_blocks_an_unnamed_calibration() -> None:
    """Without the phrase the bare numbers say nothing and two SEC-like series would be an unnamed calibration (D9);
    a phrase that may describe them is a possible varied condition and leaves the panel uncertain."""
    series = (sec_series(label="100", sid="a"), sec_series(0.5, label="75", sid="b"))
    result = classify_panel(em_panel(*series, panel_id="p2"), make_cand(MAPPING_IN_ONE_CLAUSE, number="4"))
    assert (result.label, result.subtype) == ("uncertain", "U1"), result.evidence
    assert "caption_wording_unattributed:vc_mapping" in result.evidence, result.evidence
    plain = classify_panel(em_panel(*series, panel_id="p2"), make_cand("Fig. 4. (a) PS in THF/hexane; (b) PS standards on C18.", number="4"))
    assert plain.label == "other" and "rule:D9" in plain.evidence, plain.evidence


# --- Integration round: user-visible sentences say where the wording came from -----------------


def ms_axis_panel(panel_id: str = "main") -> Panel:
    return Panel(panel_id, axes=[make_axis("x", "Mass (Da)", ticks=(1000.0, 2000.0, 3000.0)), make_axis("y", "Intensity (a.u.)")], series=[trace()])


def test_r6_conflict_names_unattributed_wording_as_possibly_about_another_panel() -> None:
    """Checker round 6, problem 3: letters unread, MS wording said of every panel, chromatogram wording in clause (b)
    only. The conflict must not call the chromatogram wording the panel's own."""
    cand = make_cand("Fig. 5. MALDI-TOF mass spectra of the fractions: (a) fraction 1; (b) LCCC chromatogram of the sample.", number="5")
    result = classify_panel(ms_axis_panel("p2"), cand)
    assert (result.label, result.subtype) == ("uncertain", "U4"), result.evidence
    assert result.conflicts == [
        "mass-spectrometry wording in caption wording said of every panel; chromatogram wording in caption wording "
        "that may describe another panel; neither decides the panel"
    ], result.conflicts
    assert not any("for the panel" in c for c in result.conflicts)


def test_r6_conflict_names_the_panels_own_clause_and_a_citing_sentence() -> None:
    """Letter read, both kinds in the panel's own clause; and a single panel whose MS wording is in a citing sentence."""
    cand = make_cand("Fig. 5. (a) MALDI-TOF spectrum of the LCCC chromatogram's main peak; (b) UV trace.", number="5")
    own = classify_panel(ms_axis_panel("a"), cand)
    assert own.conflicts == [
        "mass-spectrometry wording in the panel's caption clause; chromatogram wording in the panel's caption clause; neither decides the panel"
    ], own.conflicts
    cited = make_cand("Fig. 7. Spectrum of fraction 2 taken from the LCCC chromatogram.", ["The MALDI-TOF spectrum (Fig. 7) shows the oligomer series."], number="7")
    result = classify_panel(ms_axis_panel(), cited)
    assert result.conflicts == [
        "mass-spectrometry wording in a sentence citing the panel; chromatogram wording in the caption; neither decides the panel"
    ], result.conflicts
    both = classify_panel(ms_axis_panel("b"), make_cand("Fig. 8. (a) UV; (b) MALDI spectrum of the chromatogram's first peak.", ["The ESI-MS data (Fig. 8b) confirm the end groups."], number="8"))
    assert both.conflicts == [
        "mass-spectrometry wording in the panel's caption clause and in a sentence citing the panel; chromatogram wording in the panel's caption clause; "
        "neither decides the panel"
    ], both.conflicts


def test_u6_reason_names_the_missing_response_axis_trace() -> None:
    """Checker round 6, problem 3: the U6 reason stands beside peak_shaped_curve_on_composition_axis, so it must say
    that a curve on the composition axis is not counted, rather than that no chromatogram trace exists."""
    u = np.linspace(0.0, 300.0, 300)
    program = Series("g", "continuous_curve", u=u, v=np.interp(u, [0, 20, 200, 220, 250, 300], [500, 500, 200, 200, 500, 500]))
    result = classify_panel(make_panel("Elution volume (mL)", "THF (vol%)", program), make_cand("Gradient program."))
    assert result.subtype == "U6" and "peak_shaped_curve_on_composition_axis" in result.evidence, result.evidence
    reason = next(e for e in result.evidence if e.startswith("reason:"))
    assert "without a chromatogram trace" not in reason, reason
    assert "detector trace on a response axis" in reason and "plotted against the composition axis is not counted" in reason, reason
