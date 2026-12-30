"""Tests for chromfig.calibrate.

The tests use known answers, invariants, measurements taken from real published
figures (with the paper's own numbers as independent truth), and seeded random
sweeps that compare recovered parameters with the generating truth.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from chromfig.calibrate import (
    CalibConfig,
    check_log_lattice,
    estimate_decade_length,
    evenly_spaced_step,
    fit_axis,
)
from chromfig.flags import FLAG_DEFINITIONS
from chromfig.models import AxisCalibration, Tick

AXIS_LENGTH = 1000.0


def make_ticks(positions, values=None) -> list[Tick]:
    """Build ticks; ``None`` values are unlabelled."""
    values = values if values is not None else [None] * len(positions)
    return [
        Tick(pos=float(p), value=None if v is None else float(v), label=None if v is None else str(v))
        for p, v in zip(positions, values)
    ]


def codes(flags) -> set[str]:
    return {flag.code for flag in flags}


def lattice_points(anchor_pos, decade_px, anchor_exponent, exponents, mantissas=range(1, 10)):
    """(position, value) pairs of an exact lattice with 10**anchor_exponent at anchor_pos."""
    points = []
    for k in exponents:
        for m in mantissas:
            points.append((anchor_pos + decade_px * (k - anchor_exponent + math.log10(m)), m * 10.0**k))
    return points


def relative_error(calibration, positions, expected):
    measured = np.asarray(calibration.px_to_value(np.asarray(positions, dtype=float)))
    return np.abs(measured - np.asarray(expected, dtype=float)) / np.abs(expected)


# ----------------------------------------------------------------------------
# Exact fits
# ----------------------------------------------------------------------------


def test_exact_linear_recovers_slope_and_intercept():
    positions = 120.0 + 80.0 * np.arange(10)
    values = 0.25 * positions - 40.0  # known answer
    ticks = make_ticks(positions, values)

    calibration, flags = fit_axis(ticks, AXIS_LENGTH)

    assert calibration is not None and calibration.scale == "linear"
    assert calibration.slope == pytest.approx(0.25, rel=1e-12)
    assert calibration.intercept == pytest.approx(-40.0, abs=1e-9)
    assert calibration.method == "tick_labels"
    assert calibration.n_ticks_used == 10 and calibration.n_ticks_rejected == 0
    assert calibration.rms_px == pytest.approx(0.0, abs=1e-9)
    assert all(t.used_in_fit for t in ticks)
    assert all(t.residual_px == pytest.approx(0.0, abs=1e-8) for t in ticks)
    assert not [f for f in flags if f.severity != "info"]


def test_exact_linear_on_descending_y_axis():
    positions = 800.0 - 75.0 * np.arange(6)  # v decreases as the value increases
    values = np.arange(6) * 5.0
    calibration, _ = fit_axis(make_ticks(positions, values), AXIS_LENGTH)

    assert calibration.slope == pytest.approx(-5.0 / 75.0, rel=1e-12)
    assert float(calibration.px_to_value(800.0)) == pytest.approx(0.0, abs=1e-9)
    assert float(calibration.px_to_value(425.0)) == pytest.approx(25.0, abs=1e-9)


def test_exact_log_decades_recovers_parameters():
    positions = 100.0 + 200.0 * np.arange(5)
    values = 10.0 ** (np.arange(5) + 2)
    ticks = make_ticks(positions, values)

    calibration, flags = fit_axis(ticks, AXIS_LENGTH)

    assert calibration.scale == "log10"
    assert calibration.slope == pytest.approx(1.0 / 200.0, rel=1e-12)
    assert calibration.intercept == pytest.approx(1.5, abs=1e-12)
    assert calibration.alternative_scale is None
    assert "scale_ambiguous" not in codes(flags)
    assert all(t.used_in_fit for t in ticks)


def test_exact_log_with_one_two_five_labels():
    values = [200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0]
    positions = [700.0 - 250.0 * math.log10(v / 200.0) for v in values]
    calibration, flags = fit_axis(make_ticks(positions, values), AXIS_LENGTH)

    assert calibration.scale == "log10"
    assert calibration.n_ticks_used == 6
    assert float(calibration.px_to_value(700.0)) == pytest.approx(200.0, rel=1e-9)
    assert 1.0 / calibration.slope == pytest.approx(-250.0, rel=1e-12)
    assert "scale_ambiguous" not in codes(flags)


@pytest.mark.parametrize("values", [[10.0, 20.0, 30.0, 40.0], [1000.0, 1100.0, 1210.0, 1331.0]])
def test_round_trip_through_calibration(values):
    positions = [100.0, 300.0, 500.0, 700.0]
    calibration, _ = fit_axis(make_ticks(positions, values), AXIS_LENGTH)
    assert calibration.scale == ("linear" if values[1] - values[0] == values[2] - values[1] else "log10")
    assert np.allclose(calibration.value_to_px(np.array(values)), positions, atol=1e-6)
    assert np.allclose(calibration.px_to_value(np.array(positions)), values, rtol=1e-9)


def test_narrow_log_fit_needs_more_than_one_extra_inlier():
    # Labels 100..105 span a ratio of 1.05, so log10 and linear differ by under 0.3 px.
    # The second tick is displaced so that log10 keeps it (6 inliers) and linear does
    # not (5): one marginal inlier must not turn a narrow axis into a log axis.
    positions = [100.0, 162.552, 221.762, 281.751, 341.16, 400.0]
    values = [100.0, 101.0, 102.0, 103.0, 104.0, 105.0]
    calibration, flags = fit_axis(make_ticks(positions, values), 350.0)
    assert calibration.scale == "linear"
    assert calibration.n_ticks_rejected == 1
    assert "scale_ambiguous" not in codes(flags)


def test_narrow_log_fit_is_used_only_when_linear_cannot_explain_labels():
    # A 1.3x geometric series on a short 1000 px axis: linear explains only 2 of 4 labels.
    only_log, flags = fit_axis(make_ticks([100.0, 300.0, 500.0, 700.0], [1000.0, 1100.0, 1210.0, 1331.0]), 1000.0)
    assert only_log.scale == "log10"
    assert only_log.rms_px == pytest.approx(0.0, abs=1e-8)
    assert "scale_ambiguous" not in codes(flags)
    # Labels 1000, 1100, 1200 on a linear axis fit log10 almost as well; linear must win.
    linear, _ = fit_axis(make_ticks([100.0, 300.0, 500.0], [1000.0, 1100.0, 1200.0]), 1000.0)
    assert linear.scale == "linear"


def test_geometric_labels_prefer_log_by_residual_when_both_fit():
    # Narrow range: linear and log10 both explain the labels within tolerance, but
    # log10 fits exactly.
    values = [1000.0, 1100.0, 1210.0, 1331.0]
    positions = [100.0, 200.0, 300.0, 400.0]
    calibration, flags = fit_axis(make_ticks(positions, values), 2000.0)
    assert calibration.scale == "log10"
    assert calibration.rms_px == pytest.approx(0.0, abs=1e-9)
    assert calibration.alternative_scale == "linear"
    assert "scale_ambiguous" not in codes(flags)


# ----------------------------------------------------------------------------
# Wrong labels
# ----------------------------------------------------------------------------


def test_one_wrong_label_among_many_is_rejected_and_flagged():
    positions = 100.0 + 90.0 * np.arange(10)
    values = 10.0 * np.arange(10)
    values[6] = 999.0  # known wrong label
    ticks = make_ticks(positions, values)

    calibration, flags = fit_axis(ticks, AXIS_LENGTH)

    assert calibration.scale == "linear"
    assert calibration.n_ticks_used == 9 and calibration.n_ticks_rejected == 1
    assert calibration.slope == pytest.approx(10.0 / 90.0, rel=1e-12)
    assert calibration.intercept == pytest.approx(-100.0 / 9.0, rel=1e-9)
    assert not ticks[6].used_in_fit
    assert abs(ticks[6].residual_px) > 1000.0  # 999 lies far above the axis top
    assert ticks[6].value == 999.0  # never silently corrected
    assert all(t.used_in_fit for i, t in enumerate(ticks) if i != 6)
    outlier = next(f for f in flags if f.code == "tick_label_outliers_rejected")
    assert outlier.details["tick_indices"] == [6]
    assert outlier.details["values"] == [999.0]


def test_two_wrong_labels_among_many():
    positions = 50.0 + 100.0 * np.arange(9)
    values = 2.5 * np.arange(9)
    values[1] = 300.0
    values[7] = -80.0
    ticks = make_ticks(positions, values)

    calibration, flags = fit_axis(ticks, AXIS_LENGTH)

    assert calibration.n_ticks_used == 7 and calibration.n_ticks_rejected == 2
    assert calibration.slope == pytest.approx(0.025, rel=1e-12)
    assert sorted(next(f for f in flags if f.code == "tick_label_outliers_rejected").details["tick_indices"]) == [1, 7]


def test_wrong_labels_that_equal_other_labels_are_not_a_broken_axis():
    # OCR digit confusions (3->8, 5->6) produce duplicates of other labels; scattered
    # rejected labels are not a restarted axis.
    positions = 100.0 + 80.0 * np.arange(10)
    values = 10.0 * np.arange(10)
    values[3] = 80.0
    values[5] = 60.0
    ticks = make_ticks(positions, values)

    calibration, flags = fit_axis(ticks, AXIS_LENGTH)

    assert calibration is not None
    assert calibration.n_ticks_rejected == 2
    assert "broken_axis" not in codes(flags)
    assert "tick_label_outliers_rejected" in codes(flags)


def test_wrong_decade_label_on_log_axis():
    positions = 100.0 + 180.0 * np.arange(6)
    values = 10.0 ** np.arange(1.0, 7.0)
    values[2] = 2000.0  # 10^3 misread
    ticks = make_ticks(positions, values)

    calibration, flags = fit_axis(ticks, AXIS_LENGTH)

    assert calibration.scale == "log10"
    assert calibration.n_ticks_used == 5 and calibration.n_ticks_rejected == 1
    assert 1.0 / calibration.slope == pytest.approx(180.0, rel=1e-12)
    assert "tick_label_outliers_rejected" in codes(flags)
    assert not ticks[2].used_in_fit


def test_small_error_within_tolerance_is_kept_but_visible_in_residual():
    positions = np.arange(7) * 150.0 + 100.0
    values = np.arange(7) * 100.0
    positions_noisy = positions.copy()
    positions_noisy[3] += 1.2  # inside the 1.5 px band
    ticks = make_ticks(positions_noisy, values)

    calibration, _ = fit_axis(ticks, AXIS_LENGTH)

    assert calibration.n_ticks_used == 7
    assert ticks[3].residual_px == pytest.approx(1.2 * (1 - 1 / 7.0), abs=0.05)


def test_unlabelled_ticks_stay_unlabelled_and_out_of_the_fit():
    positions = [100.0, 150.0, 200.0, 250.0, 300.0]
    ticks = make_ticks(positions, [0.0, None, 1.0, None, 2.0])

    calibration, _ = fit_axis(ticks, AXIS_LENGTH)

    assert calibration.n_ticks_used == 3
    for tick in (ticks[1], ticks[3]):
        assert tick.value is None
        assert not tick.used_in_fit
        assert tick.residual_px is None


# ----------------------------------------------------------------------------
# OCR alternatives
# ----------------------------------------------------------------------------


def test_ocr_alternative_resolves_misread_label():
    positions = 100.0 + 100.0 * np.arange(6)
    values = [0.0, 5.0, 10.0, 15.0, 2.0, 25.0]  # "20" misread as "2,0" -> 2.0
    ticks = make_ticks(positions, values)

    calibration, flags = fit_axis(ticks, AXIS_LENGTH, alternatives={4: [20.0]})

    assert calibration.n_ticks_used == 6 and calibration.n_ticks_rejected == 0
    assert ticks[4].value == 20.0
    assert ticks[4].used_in_fit
    assert calibration.slope == pytest.approx(0.05, rel=1e-12)
    assert "tick_label_outliers_rejected" not in codes(flags)


def test_main_reading_kept_when_it_fits():
    positions = 100.0 + 100.0 * np.arange(5)
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    ticks = make_ticks(positions, values)

    calibration, _ = fit_axis(ticks, AXIS_LENGTH, alternatives={2: [30.0], 3: [4000.0]})

    assert [t.value for t in ticks] == values
    assert calibration.n_ticks_used == 5


def test_alternative_used_for_tick_without_main_value():
    positions = [100.0, 200.0, 300.0, 400.0]
    ticks = make_ticks(positions, [10.0, None, 30.0, 40.0])

    calibration, _ = fit_axis(ticks, AXIS_LENGTH, alternatives={1: [20.0]})

    assert calibration.n_ticks_used == 4
    assert ticks[1].value == 20.0 and ticks[1].used_in_fit


def test_consistent_readings_prefer_main_values():
    # "1,000" etc.: both readings of every label form an exact line of equal size.
    positions = [100.0, 300.0, 500.0, 700.0]
    main = [1.0, 1.5, 2.0, 2.5]
    ticks = make_ticks(positions, main)
    alternatives = {i: [v * 1000.0] for i, v in enumerate(main)}

    calibration, _ = fit_axis(ticks, AXIS_LENGTH, alternatives=alternatives)

    assert calibration.scale == "linear"
    assert calibration.slope == pytest.approx(0.0025, rel=1e-12)
    assert [t.value for t in ticks] == main


def test_alternative_that_only_breaks_consensus_is_not_taken():
    positions = 100.0 + 100.0 * np.arange(6)
    values = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
    ticks = make_ticks(positions, values)

    calibration, _ = fit_axis(ticks, AXIS_LENGTH, alternatives={2: [31.0], 4: [1e6]})

    assert calibration.n_ticks_used == 6
    assert ticks[2].value == 30.0 and ticks[4].value == 50.0


# ----------------------------------------------------------------------------
# Ten-to-the-power labels read as integers ("104" for 10^4)
# ----------------------------------------------------------------------------

POWER_ALTERNATIVES = {0: [1e4], 1: [1e5], 2: [1e6]}


def power_axis_ticks(extra_positions=()):
    return make_ticks([100.0, 300.0, 500.0, *extra_positions], [104.0, 105.0, 106.0, *([None] * len(extra_positions))])


def test_powers_read_as_integers_alone_are_flagged_ambiguous():
    ticks = power_axis_ticks()

    calibration, flags = fit_axis(ticks, 500.0, alternatives=POWER_ALTERNATIVES)

    assert "scale_ambiguous" in codes(flags)
    assert calibration is not None
    assert calibration.alternative_scale == ({"log10": "linear", "linear": "log10"}[calibration.scale])
    # Documented default: power-of-ten readings of every label are preferred.
    assert calibration.scale == "log10"
    assert [t.value for t in ticks] == [1e4, 1e5, 1e6]
    assert float(calibration.px_to_value(300.0)) == pytest.approx(1e5, rel=1e-9)


def test_powers_read_as_integers_resolved_to_log_by_lattice_minor_ticks():
    decade = [100.0 + 200.0 * (k + math.log10(m)) for k in (0, 1) for m in range(2, 10)]
    ticks = power_axis_ticks(decade)

    calibration, flags = fit_axis(ticks, 500.0, alternatives=POWER_ALTERNATIVES)

    assert calibration.scale == "log10"
    assert "scale_ambiguous" not in codes(flags)
    assert "log_scale_from_minor_ticks" in codes(flags)
    assert float(calibration.px_to_value(100.0)) == pytest.approx(1e4, rel=1e-9)
    assert ticks[0].value == 1e4


def test_powers_read_as_integers_resolved_to_linear_by_even_minor_ticks():
    even = [p for p in np.arange(100.0, 500.5, 40.0) if p not in (100.0, 300.0, 500.0)]
    ticks = power_axis_ticks(even)

    calibration, flags = fit_axis(ticks, 500.0, alternatives=POWER_ALTERNATIVES)

    assert calibration.scale == "linear"
    assert "scale_ambiguous" not in codes(flags)
    assert [t.value for t in ticks[:3]] == [104.0, 105.0, 106.0]
    assert calibration.slope == pytest.approx(1.0 / 200.0, rel=1e-12)


def test_two_power_labels_read_as_integers_keep_one_format():
    ticks = make_ticks([100.0, 600.0], [103.0, 105.0])

    calibration, flags = fit_axis(ticks, 800.0, alternatives={0: [1e3], 1: [1e5]})

    # Either reading style is consistent; a mix of 103 and 10^5 is not.
    assert "scale_ambiguous" in codes(flags) and "calibration_few_ticks" in codes(flags)
    assert calibration.scale == "log10"
    assert [t.value for t in ticks] == [1e3, 1e5]


def test_one_correct_power_label_breaks_the_tie_by_consensus():
    # 1000 was read correctly; 10^4 and 10^5 were read as 104 and 105.
    ticks = make_ticks([100.0, 300.0, 500.0], [1000.0, 104.0, 105.0])

    calibration, flags = fit_axis(ticks, 500.0, alternatives={1: [1e4], 2: [1e5]})

    assert calibration.scale == "log10"
    assert [t.value for t in ticks] == [1000.0, 1e4, 1e5]
    assert "scale_ambiguous" not in codes(flags)


def test_integers_near_100_without_alternatives_are_not_called_log():
    # log10(104..106) is nearly evenly spaced, but a log axis does not span 2 %.
    ticks = make_ticks([100.0, 300.0, 500.0], [104.0, 105.0, 106.0])

    calibration, flags = fit_axis(ticks, 500.0)

    assert calibration.scale == "linear"
    assert "scale_ambiguous" not in codes(flags)
    assert calibration.slope == pytest.approx(0.005, rel=1e-12)


def test_consecutive_powers_with_more_labels_still_ambiguous_without_evidence():
    ticks = make_ticks(100.0 + 150.0 * np.arange(5), [102.0, 103.0, 104.0, 105.0, 106.0])
    alternatives = {i: [10.0 ** (i + 2)] for i in range(5)}

    calibration, flags = fit_axis(ticks, 800.0, alternatives=alternatives)

    assert "scale_ambiguous" in codes(flags)
    assert calibration.scale == "log10"


# ----------------------------------------------------------------------------
# Two labels
# ----------------------------------------------------------------------------


def test_two_labels_without_minor_ticks_linear_and_flagged():
    ticks = make_ticks([100.0, 500.0], [2.0, 4.0])

    calibration, flags = fit_axis(ticks, AXIS_LENGTH)

    assert calibration.scale == "linear"
    assert calibration.slope == pytest.approx(0.005, rel=1e-12)
    assert "calibration_few_ticks" in codes(flags)
    # Two labels fit a log10 scale exactly as well, and nothing else decides: the scale is in doubt
    # (calibration-5; this test asserted the opposite before repair round 5).
    assert "scale_ambiguous" in codes(flags)
    assert calibration.alternative_scale == "log10"


def test_two_power_labels_without_minor_ticks_log_but_ambiguous():
    ticks = make_ticks([100.0, 500.0], [1e4, 1e5])

    calibration, flags = fit_axis(ticks, AXIS_LENGTH)

    assert calibration.scale == "log10"
    assert {"calibration_few_ticks", "scale_ambiguous"} <= codes(flags)
    assert calibration.alternative_scale == "linear"
    assert 1.0 / calibration.slope == pytest.approx(400.0, rel=1e-12)


def test_two_labels_decade_apart_without_minor_ticks_stay_linear_but_flagged():
    ticks = make_ticks([100.0, 500.0], [200.0, 2000.0])

    calibration, flags = fit_axis(ticks, AXIS_LENGTH)

    assert calibration.scale == "linear"
    assert {"calibration_few_ticks", "scale_ambiguous"} <= codes(flags)
    assert calibration.alternative_scale == "log10"


def test_two_power_labels_with_lattice_minor_ticks_resolved():
    minor = [100.0 + 400.0 * math.log10(m) for m in range(2, 10)]
    ticks = make_ticks([100.0, 500.0, *minor], [1e4, 1e5, *([None] * len(minor))])

    calibration, flags = fit_axis(ticks, AXIS_LENGTH)

    assert calibration.scale == "log10"
    assert {"calibration_few_ticks", "log_scale_from_minor_ticks"} <= codes(flags)
    assert "scale_ambiguous" not in codes(flags)
    assert calibration.n_ticks_used == 2  # minor ticks confirm the scale, they do not set it
    assert not any(t.used_in_fit for t in ticks[2:])
    assert all(t.value is None for t in ticks[2:])


def test_two_power_labels_with_only_a_few_lattice_ticks_still_resolve():
    # Three minor ticks are too few for a searched (single-label) lattice, but enough
    # to confirm a lattice whose p0 and D were fixed by two labels.
    minor = [100.0 + 400.0 * math.log10(m) for m in (2, 3, 5)]
    ticks = make_ticks([100.0, 500.0, *minor], [1e4, 1e5, None, None, None])

    calibration, flags = fit_axis(ticks, AXIS_LENGTH)

    assert calibration.scale == "log10"
    assert "scale_ambiguous" not in codes(flags)
    assert {"calibration_few_ticks", "log_scale_from_minor_ticks"} <= codes(flags)
    assert estimate_decade_length(np.array([t.pos for t in ticks]), 100.0, 1e4).accepted is False


def test_two_power_labels_with_even_minor_ticks_are_linear():
    minor = [100.0 + 400.0 * i / 9.0 for i in range(1, 9)]
    ticks = make_ticks([100.0, 500.0, *minor], [1e4, 1e5, *([None] * len(minor))])

    calibration, flags = fit_axis(ticks, AXIS_LENGTH)

    assert calibration.scale == "linear"
    assert "calibration_few_ticks" in codes(flags)
    assert "scale_ambiguous" not in codes(flags)
    assert float(calibration.px_to_value(300.0)) == pytest.approx(55000.0, rel=1e-9)


def test_two_labels_with_single_midpoint_tick_gives_no_scale_evidence():
    ticks = make_ticks([100.0, 300.0, 500.0], [1e4, None, 1e5])

    calibration, flags = fit_axis(ticks, AXIS_LENGTH)

    assert calibration.scale == "log10"
    assert "scale_ambiguous" in codes(flags)


def test_lattice_of_minor_ticks_exposes_misplaced_label():
    # Synthetic version of [319] Fig. 6: the labelled position of 10000 is not the
    # 10^4 tick, so the minor ticks disagree with the two labels. The lattice wins.
    decade_px = -300.0
    top = 40.0
    positions = [top + decade_px * (5 - (k + math.log10(m)) * 1.0) * -1 for k in (3, 4) for m in range(1, 10)]
    positions = sorted(p for p in positions if p >= 30.0 and p <= 500.0) + [top]
    positions = sorted(set(positions))
    bottom = positions[-1]
    values = [1e5 if p == top else (1e4 if p == bottom else None) for p in positions]
    ticks = make_ticks(positions, values)

    calibration, flags = fit_axis(ticks, AXIS_LENGTH)

    assert calibration.method == "log_lattice_single_label"
    assert 1.0 / calibration.slope == pytest.approx(decade_px, rel=1e-6)
    assert float(calibration.px_to_value(top)) == pytest.approx(1e5, rel=1e-6)
    assert {"log_calibration_single_label", "tick_label_outliers_rejected"} <= codes(flags)
    rejected = next(t for t in ticks if t.value == 1e4)
    assert not rejected.used_in_fit


def test_contradictory_decade_labels_against_the_lattice_return_none():
    # 10^4 and 10^6 are printed one lattice decade apart: both labels sit on decade
    # ticks, but they disagree about which decades those are. Nothing decides.
    decade_px = -250.0
    points = lattice_points(600.0, decade_px, 4, (3, 4), range(1, 10)) + [(600.0 + decade_px, 1e5)]
    positions = sorted({round(p, 9) for p, _ in points})
    p_low, p_high = 600.0, 600.0 + decade_px
    values = [1e4 if p == p_low else (1e6 if p == p_high else None) for p in positions]
    ticks = make_ticks(positions, values)

    calibration, flags = fit_axis(ticks, AXIS_LENGTH)

    assert calibration is None
    assert "calibration_failed" in codes(flags)


# ----------------------------------------------------------------------------
# Single-label calibration
# ----------------------------------------------------------------------------


def lattice_tick_list(points, anchor_value):
    positions = [p for p, _ in points]
    values = [anchor_value if math.isclose(v, anchor_value) else None for _, v in points]
    return make_ticks(positions, values)


def test_single_label_accepted_on_full_lattice():
    points = lattice_points(700.0, -320.0, 4, (3, 4)) + [(700.0 - 320.0, 1e5)]
    ticks = lattice_tick_list(points, 1e4)

    calibration, flags = fit_axis(ticks, 1200.0)

    assert calibration is not None
    assert calibration.scale == "log10"
    assert calibration.method == "log_lattice_single_label"
    assert 1.0 / calibration.slope == pytest.approx(-320.0, rel=1e-9)
    assert float(calibration.px_to_value(700.0)) == pytest.approx(1e4, rel=1e-9)
    assert "log_calibration_single_label" in codes(flags)
    assert all(t.used_in_fit for t in ticks)
    assert calibration.n_ticks_used == 19
    assert sum(t.value is not None for t in ticks) == 1  # no value is invented for minor ticks


def test_single_label_anchor_with_nonunit_mantissa():
    points = lattice_points(300.0, 280.0, 3, (2, 3, 4))
    anchor = (300.0 + 280.0 * math.log10(5.0), 5000.0)
    ticks = lattice_tick_list(points, 5000.0)

    calibration, _ = fit_axis(ticks, 1000.0)

    assert calibration.method == "log_lattice_single_label"
    assert float(calibration.px_to_value(anchor[0])) == pytest.approx(5000.0, rel=1e-9)
    assert float(calibration.px_to_value(300.0)) == pytest.approx(1000.0, rel=1e-9)
    assert 1.0 / calibration.slope == pytest.approx(280.0, rel=1e-9)


def test_single_label_tolerates_missing_and_noisy_ticks():
    rng = np.random.default_rng(11)
    points = lattice_points(500.0, -260.0, 4, (3, 4, 5))
    points = [point for point in points if 60.0 <= point[0] <= 900.0]
    drop = {3, 11, 15}
    points = [point for i, point in enumerate(points) if i not in drop]
    ticks = []
    for p, v in points:
        anchor = math.isclose(v, 1e4)
        ticks.append(Tick(pos=p + (0.0 if anchor else float(rng.normal(0.0, 0.25))), value=1e4 if anchor else None))

    calibration, flags = fit_axis(ticks, 1000.0)

    assert calibration is not None
    assert 1.0 / calibration.slope == pytest.approx(-260.0, rel=5e-3)
    assert float(calibration.px_to_value(500.0)) == pytest.approx(1e4, rel=0.02)


def test_single_label_rejected_with_too_few_ticks():
    points = lattice_points(600.0, -300.0, 4, (4,), (1, 2, 5))
    ticks = lattice_tick_list(points, 1e4)

    calibration, flags = fit_axis(ticks, AXIS_LENGTH)

    assert calibration is None
    assert "calibration_failed" in codes(flags)
    assert "log_calibration_single_label" not in codes(flags)


def test_single_label_needs_six_ticks_on_the_lattice():
    # One decade with ticks 1, 2, 3, 4, 5: enough mantissas (4), full coverage, but too few ticks.
    five = lattice_points(600.0, -300.0, 4, (4,), (1, 2, 3, 4, 5))
    ticks = lattice_tick_list(five, 1e4)
    calibration, flags = fit_axis(ticks, AXIS_LENGTH)
    assert calibration is None
    assert "calibration_failed" in codes(flags)

    # Adding m = 6 reaches the minimum: the same axis is now accepted.
    six = lattice_points(600.0, -300.0, 4, (4,), (1, 2, 3, 4, 5, 6))
    ticks = lattice_tick_list(six, 1e4)
    calibration, flags = fit_axis(ticks, AXIS_LENGTH)
    assert calibration is not None
    assert 1.0 / calibration.slope == pytest.approx(-300.0, rel=1e-9)
    assert "log_calibration_single_label" in codes(flags)


def test_single_label_rejected_on_linear_axis_with_minor_ticks():
    positions = 80.0 + 37.0 * np.arange(25)
    values = [5000.0 if i == 7 else None for i in range(25)]
    ticks = make_ticks(positions, values)

    calibration, flags = fit_axis(ticks, 1000.0)

    assert calibration is None
    assert "calibration_failed" in codes(flags)
    assert all(not t.used_in_fit and t.residual_px is None for t in ticks)


@pytest.mark.parametrize("step", [12.0, 25.0, 37.3, 52.0, 74.0, 99.0, 130.0])
@pytest.mark.parametrize("anchor_value", [1e3, 5e4, 2e2, 9e5])
def test_single_label_never_accepted_on_even_ticks(step, anchor_value):
    positions = 40.0 + step * np.arange(min(60, int(940.0 / step)))
    assert estimate_decade_length(positions, float(positions[3]), anchor_value) is None or not estimate_decade_length(positions, float(positions[3]), anchor_value).accepted


@pytest.mark.parametrize("shift, accepted", [(2.0, True), (4.0, False)])
def test_single_label_anchor_must_sit_on_its_lattice_value(shift, accepted):
    # The band for the labelled tick is twice the 1.5 px lattice band: a few px of
    # label-position noise is tolerated, a tick four px away is not the labelled tick.
    points = lattice_points(600.0, -300.0, 4, (3, 4))
    ticks = lattice_tick_list(points, 1e4)
    anchor = next(t for t in ticks if t.value == 1e4)
    anchor.pos += shift

    calibration, flags = fit_axis(ticks, 1000.0)

    if accepted:
        assert calibration is not None
        assert anchor.used_in_fit
        assert 1.0 / calibration.slope == pytest.approx(-300.0, rel=0.005)
    else:
        assert calibration is None
        assert "calibration_failed" in codes(flags)


def test_single_label_rejected_for_non_lattice_label():
    points = lattice_points(700.0, -300.0, 4, (3, 4))
    positions = [p for p, _ in points]
    ticks = make_ticks(positions, [2500.0 if math.isclose(p, points[6][0]) else None for p in positions])

    calibration, flags = fit_axis(ticks, AXIS_LENGTH)

    assert calibration is None
    assert "calibration_failed" in codes(flags)


def test_single_label_rejected_when_label_contradicts_lattice_anchor():
    # 20000 misread as 10000: the anchor would sit on a position that is m=2.
    points = lattice_points(600.0, -300.0, 4, (3, 4))
    positions = [p for p, _ in points]
    anchor_pos = 600.0 - 300.0 * math.log10(2.0)
    ticks = make_ticks(positions, [1e4 if math.isclose(p, anchor_pos) else None for p in positions])

    calibration, flags = fit_axis(ticks, AXIS_LENGTH)

    assert calibration is None
    assert "calibration_failed" in codes(flags)


def test_single_label_rejected_on_irregular_ticks():
    rng = np.random.default_rng(3)
    positions = np.sort(rng.uniform(50.0, 950.0, 20))
    ticks = make_ticks(positions, [1000.0 if i == 8 else None for i in range(20)])

    calibration, flags = fit_axis(ticks, AXIS_LENGTH)

    assert calibration is None
    assert "calibration_failed" in codes(flags)


def test_single_label_with_title_naming_log_is_refused():
    points = lattice_points(700.0, -300.0, 4, (3, 4))
    ticks = lattice_tick_list(points, 1e4)

    calibration, flags = fit_axis(ticks, 1200.0, title_is_log=True)

    assert calibration is None
    assert "calibration_failed" in codes(flags)


def test_single_label_with_power_alternative_anchors_lattice():
    points = lattice_points(600.0, -300.0, 4, (3, 4))
    positions = [p for p, _ in points]
    ticks = make_ticks(positions, [104.0 if math.isclose(p, 600.0) else None for p in positions])
    index = next(i for i, t in enumerate(ticks) if t.value == 104.0)

    calibration, _ = fit_axis(ticks, AXIS_LENGTH, alternatives={index: [1e4]})

    assert calibration is not None
    assert ticks[index].value == 1e4
    assert float(calibration.px_to_value(600.0)) == pytest.approx(1e4, rel=1e-9)


# ----------------------------------------------------------------------------
# Lattice functions
# ----------------------------------------------------------------------------


def test_check_log_lattice_known_positions():
    positions = np.array([p for p, _ in lattice_points(200.0, 300.0, 0, (0, 1))] + [800.0])
    check = check_log_lattice(positions, 200.0, 300.0)

    assert check.accepted
    assert check.n_on_lattice == 19
    assert check.rms_px == pytest.approx(0.0, abs=1e-8)
    assert check.coverage == pytest.approx(1.0)
    assert check.n_mantissas == 8
    assert check.decades[1] == pytest.approx(math.log10(2.0))
    assert not check.evenly_spaced


def test_check_log_lattice_reports_residuals_of_an_off_lattice_tick():
    positions = np.array([200.0 + 300.0 * math.log10(m) for m in (2, 3, 4, 5)] + [230.0])
    check = check_log_lattice(positions, 200.0, 300.0)

    assert check.n_on_lattice == 4
    assert check.n_ticks == 5
    assert not check.on_lattice[-1]
    assert abs(check.residuals_px[-1]) > 20.0


def test_check_log_lattice_rejects_even_spacing_even_when_it_matches():
    # 1, 2, 4, 8 lie on the lattice and are evenly spaced: the guard must reject.
    positions = np.array([100.0 + 300.0 * math.log10(m) for m in (1, 2, 4, 8)])
    check = check_log_lattice(positions, 100.0, 300.0)

    assert check.n_on_lattice == 4
    assert check.evenly_spaced
    assert not check.accepted


def test_check_log_lattice_rejects_decades_only():
    positions = 100.0 + 250.0 * np.arange(4)
    assert not check_log_lattice(positions, 100.0, 250.0).accepted


def test_check_log_lattice_rejects_wrong_decade_length():
    positions = np.array([200.0 + 300.0 * math.log10(m) for m in range(1, 10)])
    assert not check_log_lattice(positions, 200.0, 210.0).accepted


@pytest.mark.parametrize("decade_px", [150.0, -420.0, 777.0])
def test_estimate_decade_length_recovers_known_d(decade_px):
    points = lattice_points(500.0, decade_px, 4, (3, 4))
    positions = np.array([p for p, _ in points])
    check = estimate_decade_length(positions, 500.0, 1e4)

    assert check.accepted
    assert check.decade_px == pytest.approx(decade_px, rel=1e-9)
    assert check.n_on_lattice == 18
    # decades are absolute log10 values when an anchor is supplied
    assert sorted(np.round(check.decades, 6)) == sorted(np.round(np.log10([v for _, v in points]), 6))


def test_estimate_decade_length_needs_a_lattice_label():
    positions = np.array([p for p, _ in lattice_points(500.0, 300.0, 4, (3, 4))])
    assert estimate_decade_length(positions, 500.0, 2500.0) is None
    assert estimate_decade_length(positions, 500.0, -10.0) is None
    assert estimate_decade_length(positions[:1], 500.0, 1e4) is None


def test_evenly_spaced_step_with_missing_ticks():
    positions = 10.0 + 25.0 * np.array([0, 1, 2, 4, 5, 6, 7, 9, 10])
    assert evenly_spaced_step(positions) == pytest.approx(25.0, rel=1e-6)


def test_evenly_spaced_step_is_none_for_log_lattice_and_small_steps():
    lattice = [100.0 + 300.0 * math.log10(m) for m in range(1, 10)]
    assert evenly_spaced_step(np.array(lattice)) is None
    assert evenly_spaced_step(np.arange(0.0, 30.0, 2.0)) is None  # step too small to resolve
    assert evenly_spaced_step(np.array([1.0, 2.0])) is None


# ----------------------------------------------------------------------------
# Monotonicity, degeneracy and domain rules
# ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "values",
    [
        [200.0, 400.0, 600.0, 200.0, 400.0, 600.0],
        [200.0, 400.0, 600.0, 200.0, 400.0, 600.0, 200.0, 400.0, 600.0],
        [200.0, 400.0, 600.0, 800.0, 200.0, 400.0],
        [10.0, 20.0, 30.0, 40.0, 30.0, 20.0],
    ],
)
def test_repeating_or_mirrored_labels_return_none_as_broken_axis(values):
    ticks = make_ticks(100.0 + 80.0 * np.arange(len(values)), values)

    calibration, flags = fit_axis(ticks, AXIS_LENGTH)

    assert calibration is None
    assert "broken_axis" in codes(flags)
    assert all(not t.used_in_fit for t in ticks)
    assert [t.value for t in ticks] == values


@pytest.mark.parametrize(
    "values",
    [
        [5.0, 1.0, 9.0, 3.0, 7.0],
        [1.0, 3.0, 2.0, 5.0, 4.0],
        [10.0, 30.0, 20.0],
        [1.0, 2.0, 1.0, 2.0],
    ],
)
def test_non_monotonic_labels_return_none(values):
    ticks = make_ticks(100.0 + 80.0 * np.arange(len(values)), values)

    calibration, flags = fit_axis(ticks, AXIS_LENGTH)

    assert calibration is None
    assert flags
    assert all(not t.used_in_fit and t.residual_px is None for t in ticks)


def test_identical_values_return_none():
    calibration, flags = fit_axis(make_ticks([100.0, 200.0, 300.0], [5.0, 5.0, 5.0]), AXIS_LENGTH)
    assert calibration is None
    assert "calibration_failed" in codes(flags)


def test_coincident_positions_return_none():
    calibration, flags = fit_axis(make_ticks([200.0, 200.2], [1.0, 2.0]), AXIS_LENGTH)
    assert calibration is None
    assert "calibration_failed" in codes(flags)


def test_labels_clustered_in_small_part_of_axis_are_refused():
    # Two labels 10 px apart on a 2000 px axis would extrapolate ~200x.
    calibration, flags = fit_axis(make_ticks([400.0, 410.0], [1.0, 2.0]), 2000.0)
    assert calibration is None
    assert "calibration_failed" in codes(flags)


def test_no_labels_and_no_ticks():
    assert fit_axis([], AXIS_LENGTH) == (None, [])
    ticks = make_ticks([100.0, 200.0, 300.0])
    assert fit_axis(ticks, AXIS_LENGTH) == (None, [])


def test_unparsable_labels_are_reported():
    ticks = make_ticks([100.0, 200.0, 300.0])
    ticks[0].label = "n/a"
    ticks[1].label = "??"

    calibration, flags = fit_axis(ticks, AXIS_LENGTH)

    assert calibration is None
    assert codes(flags) == {"tick_labels_unreadable"}


@pytest.mark.parametrize(
    "values",
    [[0.0, 10.0, 20.0, 30.0], [-1.0, 0.0, 1.0, 2.0], [-30.0, -20.0, -10.0]],
)
def test_zero_or_negative_labels_cannot_be_log(values):
    ticks = make_ticks(100.0 + 100.0 * np.arange(len(values)), values)

    calibration, flags = fit_axis(ticks, AXIS_LENGTH)

    assert calibration.scale == "linear"
    assert calibration.alternative_scale is None
    assert "scale_ambiguous" not in codes(flags)


def test_two_labels_with_zero_are_linear_without_ambiguity():
    calibration, flags = fit_axis(make_ticks([100.0, 400.0], [0.0, 1000.0]), AXIS_LENGTH)
    assert calibration.scale == "linear"
    assert calibration.alternative_scale is None
    assert codes(flags) == {"calibration_few_ticks"}


def test_log_axis_with_stray_zero_label_rejects_only_the_zero():
    ticks = make_ticks(100.0 + 150.0 * np.arange(5), [0.0, 1.0, 10.0, 100.0, 1000.0])

    calibration, flags = fit_axis(ticks, AXIS_LENGTH)

    assert calibration.scale == "log10"
    assert calibration.n_ticks_used == 4 and calibration.n_ticks_rejected == 1
    assert not ticks[0].used_in_fit
    assert ticks[0].value == 0.0
    assert ticks[0].residual_px is None  # log10(0) has no pixel position


# ----------------------------------------------------------------------------
# Titles that name a logarithm
# ----------------------------------------------------------------------------


def test_log_title_with_small_labels_is_linear_in_log_units():
    ticks = make_ticks([100.0, 300.0, 500.0], [3.0, 4.0, 5.0])

    calibration, flags = fit_axis(ticks, 500.0, title_is_log=True)

    assert calibration.scale == "linear"
    assert calibration.slope == pytest.approx(0.005, rel=1e-12)
    assert "log units" in calibration.notes


def test_log_title_with_two_labels_stays_linear_even_for_powers():
    ticks = make_ticks([100.0, 500.0], [1e4, 1e5])

    calibration, flags = fit_axis(ticks, AXIS_LENGTH, title_is_log=True)

    assert calibration.scale == "linear"
    assert "calibration_few_ticks" in codes(flags)
    assert "scale_ambiguous" not in codes(flags)


def test_log_title_with_raw_decade_labels_uses_log10():
    ticks = make_ticks([100.0, 300.0, 500.0], [1e3, 1e4, 1e5])

    calibration, _ = fit_axis(ticks, 500.0, title_is_log=True)

    assert calibration.scale == "log10"
    assert "raw values" in calibration.notes


# ----------------------------------------------------------------------------
# Tolerances and flags
# ----------------------------------------------------------------------------


def test_inlier_tolerance_follows_axis_length():
    positions = np.arange(8) * 400.0 + 100.0
    values = np.arange(8) * 10.0
    shifted = positions.copy()
    shifted[3] += 8.0  # within 0.4 % of a 3000 px axis, outside 1.5 px
    assert fit_axis(make_ticks(shifted, values), 3000.0)[0].n_ticks_rejected == 0
    assert fit_axis(make_ticks(shifted, values), 500.0)[0].n_ticks_rejected == 1


def test_inlier_tolerance_capped_by_label_spacing():
    # A 6 px error is within 0.4 % of a 4000 px axis, but labels are only 20 px apart.
    positions = np.arange(8) * 20.0 + 100.0
    values = np.arange(8) * 1.0
    shifted = positions.copy()
    shifted[4] += 6.0

    calibration, _ = fit_axis(make_ticks(shifted, values), 4000.0)

    assert calibration.n_ticks_rejected == 1


def test_label_centre_positions_get_a_wider_band():
    positions = np.arange(8) * 100.0 + 50.0
    values = np.arange(8) * 10.0
    shifted = positions.copy()
    shifted[3] += 6.0  # outside the 3.2 px band of an 800 px axis, inside 3x that
    ink = make_ticks(shifted, values)
    centres = make_ticks(shifted, values)
    for tick in centres:
        tick.position_source = "label_center"

    assert fit_axis(ink, 800.0)[0].n_ticks_rejected == 1
    assert fit_axis(centres, 800.0)[0].n_ticks_rejected == 0


def test_high_residual_is_flagged_but_keeps_the_fit():
    base = np.arange(9) * 100.0 + 50.0
    offsets = np.array([2.8, -2.8, 2.8, -2.8, 2.8, -2.8, 2.8, -2.8, 0.0])
    ticks = make_ticks(base + offsets, np.arange(9) * 1.0)

    calibration, flags = fit_axis(ticks, 850.0)  # inlier band 3.4 px

    assert calibration is not None and calibration.n_ticks_rejected == 0
    assert "calibration_residual_high" in codes(flags)
    assert calibration.rms_px > 2.0


def test_low_ocr_confidence_on_used_labels_is_flagged():
    ticks = make_ticks(np.arange(5) * 100.0 + 100.0, np.arange(5) * 1.0)
    ticks[2].label_conf = 40.0
    ticks[3].label_conf = 95.0

    _, flags = fit_axis(ticks, AXIS_LENGTH)

    low = next(f for f in flags if f.code == "tick_label_low_confidence")
    assert low.details["tick_indices"] == [2]


def test_all_emitted_flags_are_declared_and_details_are_json_friendly():
    import json

    cases = [
        (make_ticks(100.0 + 100.0 * np.arange(6), [0.0, 5.0, 10.0, 999.0, 20.0, 25.0]), {}),
        (make_ticks([100.0, 500.0], [1e4, 1e5]), {}),
        (lattice_tick_list(lattice_points(700.0, -320.0, 4, (3, 4)), 1e4), {}),
    ]
    for ticks, kwargs in cases:
        _, flags = fit_axis(ticks, 1200.0, **kwargs)
        assert [f.code for f in flags] == sorted(f.code for f in flags)
        for flag in flags:
            assert flag.code in FLAG_DEFINITIONS
            assert flag.scope == "axis"
            json.dumps(flag.details)


def test_rerunning_resets_tick_state():
    ticks = make_ticks(100.0 + 100.0 * np.arange(5), [0.0, 5.0, 10.0, 999.0, 20.0])
    fit_axis(ticks, AXIS_LENGTH)
    ticks[3].value = 15.0

    calibration, _ = fit_axis(ticks, AXIS_LENGTH)

    assert calibration.n_ticks_rejected == 0
    assert ticks[3].used_in_fit


def test_deterministic_and_independent_of_tick_order():
    points = lattice_points(700.0, -320.0, 4, (3, 4))
    ticks = lattice_tick_list(points, 1e4)
    reversed_ticks = list(reversed(copy.deepcopy(ticks)))

    first, _ = fit_axis(ticks, 1200.0)
    second, _ = fit_axis(reversed_ticks, 1200.0)
    again, _ = fit_axis(copy.deepcopy(ticks), 1200.0)

    assert first == second == again

    linear = make_ticks(100.0 + 80.0 * np.arange(8), [0.0, 5.0, 999.0, 15.0, 20.0, 25.0, 30.0, 35.0])
    a, _ = fit_axis(linear, AXIS_LENGTH)
    b, _ = fit_axis(list(reversed(copy.deepcopy(linear))), AXIS_LENGTH)
    assert a == b


def test_invalid_axis_length_falls_back_to_tolerance_floor():
    ticks = make_ticks(100.0 + 100.0 * np.arange(5), np.arange(5) * 2.0)
    assert fit_axis(ticks, float("nan"))[0].n_ticks_used == 5
    assert fit_axis(make_ticks(100.0 + 100.0 * np.arange(5), np.arange(5) * 2.0), 0.0)[0].n_ticks_used == 5


def test_invalid_alternatives_are_ignored():
    ticks = make_ticks(100.0 + 100.0 * np.arange(4), [1.0, 2.0, 3.0, 4.0])
    calibration, _ = fit_axis(ticks, AXIS_LENGTH, alternatives={1: [float("nan"), float("inf")], 99: [5.0]})
    assert calibration.n_ticks_used == 4


# ----------------------------------------------------------------------------
# Real figures (ink measurements taken from the published embedded images)
#
# Tick positions are darkness-weighted centroids of the tick marks in the
# embedded image at native resolution (values rounded to 0.01 px). The paper's
# own numbers are independent of the calibration, so the agreement checks the
# whole chain from tick pattern to value. Regression fixtures only: they do not
# need the PDFs at test time.
# ----------------------------------------------------------------------------

# [319] c5py00278h.pdf, page 6, Fig. 6, image xref 184, 863 x 578 px. Molar-mass y axis.
# The long tick at row 334.87 is the 10^4 decade but carries no label: "10000" is
# printed beside the axis origin at row 465.05 (the lattice value there is 4000).
ROWS_319 = [8.89, 23.88, 40.21, 59.21, 81.06, 107.06, 138.21, 179.74, 237.06, 334.87, 349.86, 366.2, 385.2, 407.05, 433.05, 465.05]
# Green squares of the same panel, and the h-PS Mn values printed in the paper's Table 4.
MARKER_ROWS_319 = [92.64, 127.84, 226.06, 271.72, 402.21]
TABLE_4_319 = [55300.0, 43100.0, 21600.0, 15600.0, 6200.0]

# [246] Sinha2012.pdf, page 3, Fig. 1, image xref 28, 1267 x 478 px.
ROWS_246A = [7.46, 22.34, 38.53, 58.61, 83.44, 114.48, 158.56, 234.54, 246.45, 259.02, 273.59, 290.59, 310.5, 334.94, 366.56, 410.57]
# Fig. 1a red circles; h-PS Mp values listed in section 2.2 of the paper.
MARKER_ROWS_246A = [17.86, 86.74, 160.59, 232.23, 307.72, 382.12]
MP_HPS_246 = [72450.0, 38640.0, 19640.0, 10210.0, 5120.0, 2590.0]

ROWS_246B = [23.5, 74.43, 81.91, 90.16, 100.13, 111.52, 124.6, 141.17, 161.97, 191.85, 242.56, 250.1, 258.53, 268.49, 279.59, 293.02, 309.46, 330.43, 359.96, 410.88]
# Fig. 1b black squares; d-PS Mp values listed in section 2.2.
MARKER_ROWS_246B = [19.44, 65.5, 125.5, 165.56, 208.44, 282.5, 356.5]
MP_DPS_246 = [211000.0, 112000.0, 49000.0, 28400.0, 15900.0, 5750.0, 2090.0]

# x axes of the same panels: labelled majors with one unlabelled minor between them.
COLS_319_X = [187.63, 241.34, 295.01, 348.97, 402.53, 456.36, 510.06, 563.71, 617.57, 671.46, 725.0, 778.95, 832.61]
VALUES_319_X = [2.0, None, 2.5, None, 3.0, None, 3.5, None, 4.0, None, 4.5, None, 5.0]
COLS_246A_X = [91.53, 131.38, 170.96, 210.57, 250.49, 290.02, 329.87, 369.54, 409.43, 448.64, 488.5, 528.65]
VALUES_246A_X = [2.0, None, 3.0, None, 4.0, None, 5.0, None, 6.0, None, 7.0, None]
COLS_246B_X = [688.96, 735.59, 782.93, 829.5, 876.44, 923.46, 970.46, 1017.43, 1064.49, 1111.41, 1158.17, 1205.43, 1252.13]
VALUES_246B_X = [2.0, None, 2.5, None, 3.0, None, 3.5, None, 4.0, None, 4.5, None, 5.0]


def test_real_319_fig6_misplaced_label_is_exposed_and_table_values_recovered():
    labelled = {8.89: 1e5, 465.05: 1e4}
    ticks = make_ticks(ROWS_319, [labelled.get(r) for r in ROWS_319])

    calibration, flags = fit_axis(ticks, 475.0)

    assert calibration is not None
    assert calibration.method == "log_lattice_single_label"
    assert 1.0 / calibration.slope == pytest.approx(-326.1, abs=0.5)
    assert {"log_calibration_single_label", "tick_label_outliers_rejected"} <= codes(flags)
    rejected = next(t for t in ticks if t.pos == 465.05)
    assert not rejected.used_in_fit and rejected.value == 1e4
    assert float(calibration.px_to_value(334.87)) == pytest.approx(1e4, rel=0.005)
    assert np.max(relative_error(calibration, MARKER_ROWS_319, TABLE_4_319)) < 0.01


def test_real_319_fig6_two_label_fit_alone_would_be_wrong():
    # Documents why the lattice check exists: the two printed labels alone give a
    # calibration that misreads the same markers by up to 2.2x.
    labelled_only = AxisCalibration(scale="log10", slope=(4.0 - 5.0) / (465.05 - 8.89), intercept=5.0 + 8.89 * (1.0 / (465.05 - 8.89)), method="manual")
    assert float(labelled_only.px_to_value(8.89)) == pytest.approx(1e5, rel=1e-9)
    assert np.max(relative_error(labelled_only, MARKER_ROWS_319, TABLE_4_319)) > 1.0


def test_real_246_fig1a_single_label_recovers_standards():
    ticks = make_ticks(ROWS_246A, [1e4 if r == 234.54 else None for r in ROWS_246A])

    calibration, flags = fit_axis(ticks, 420.0)

    assert calibration is not None
    assert calibration.method == "log_lattice_single_label"
    assert calibration.n_ticks_used == 16 and calibration.n_ticks_rejected == 0
    assert 1.0 / calibration.slope == pytest.approx(-251.7, abs=0.5)
    assert "log_calibration_single_label" in codes(flags)
    assert np.max(relative_error(calibration, MARKER_ROWS_246A, MP_HPS_246)) < 0.01


def test_real_246_fig1b_three_labels_recover_standards():
    labelled = {74.43: 1e5, 242.56: 1e4, 410.88: 1e3}
    ticks = make_ticks(ROWS_246B, [labelled.get(r) for r in ROWS_246B])

    calibration, flags = fit_axis(ticks, 420.0)

    assert calibration.scale == "log10"
    assert calibration.method == "tick_labels"
    assert calibration.n_ticks_used == 3
    assert calibration.rms_px < 0.2
    assert 1.0 / calibration.slope == pytest.approx(-168.2, abs=0.5)
    assert "log_scale_from_minor_ticks" in codes(flags)
    assert np.max(relative_error(calibration, MARKER_ROWS_246B, MP_DPS_246)) < 0.02


# [393] Park2008.pdf, page 5, Fig. 5 (G' axis), and [305] Schmid2012.pdf, page 168, Figure 7.4
# (secondary molar-mass axis): rendered at 600 DPI, born-digital 10^n labels. The minor
# ticks fall on 2..9 x 10^k. Frame-line rows (top of Park, top of Schmid) are excluded, as
# axis detection would exclude them. The [393] text layer literally reads the labels as
# "101" ... "108", which is the "104"-for-10^4 case the OCR will also produce.
ROWS_PARK = [
    50.48, 81.5, 125.55, 201.5, 212.58, 225.9, 240.5, 257.03, 277.45, 301.45, 333.19, 377.1, 452.87,
    464.5, 476.87, 491.5, 508.55, 528.45, 553.03, 584.16, 628.5, 703.81, 715.5, 728.5, 743.19, 759.55,
    779.97, 803.97, 835.5, 879.55, 955.5, 966.58, 979.5, 994.13, 1011.03, 1030.9, 1055.45, 1086.81, 1131.06,
    1206.5, 1218.1, 1231.42, 1245.87, 1262.48, 1282.5, 1306.52, 1338.13, 1382.5, 1458.16, 1469.5, 1482.5,
    1496.81, 1513.55, 1533.5, 1557.97, 1589.5, 1633.55, 1709.1, 1721.1, 1733.5, 1748.1, 1765.0, 1784.87,
    1809.45, 1840.58, 1885.03, 1960.5,
]
DECADES_PARK = {201.5: 8, 452.87: 7, 703.81: 6, 955.5: 5, 1206.5: 4, 1458.16: 3, 1709.1: 2, 1960.5: 1}
ROWS_SCHMID = [
    202.0, 221.64, 243.94, 268.91, 297.47, 331.43, 372.91, 426.4, 501.85, 631.12, 650.91, 672.6, 697.53,
    726.12, 760.09, 801.53, 855.06, 931.0, 1059.94, 1079.57, 1101.91, 1126.12, 1155.4, 1189.36, 1230.88,
    1284.36, 1359.82, 1489.09, 1508.88, 1530.5, 1555.47, 1584.09, 1618.06, 1659.47, 1713.03, 1788.94, 1917.98,
]
DECADES_SCHMID = {202.0: 6, 631.12: 5, 1059.94: 4, 1489.09: 3, 1917.98: 2}


def power_label_ticks(rows, decades):
    """Labels read as "1xy" (the exponent digit printed inline), with the power as alternative."""
    ticks = make_ticks(rows, [100.0 + decades[r] if r in decades else None for r in rows])
    alternatives = {i: [10.0 ** decades[r]] for i, r in enumerate(rows) if r in decades}
    return ticks, alternatives


@pytest.mark.parametrize(
    "rows, decades, decade_px",
    [(ROWS_PARK, DECADES_PARK, -251.3), (ROWS_SCHMID, DECADES_SCHMID, -429.0)],
)
def test_real_power_axes_read_as_integers_are_resolved_by_their_lattice(rows, decades, decade_px):
    ticks, alternatives = power_label_ticks(rows, decades)

    calibration, flags = fit_axis(ticks, float(rows[-1] - rows[0]), alternatives=alternatives)

    assert calibration.scale == "log10"
    assert "log_scale_from_minor_ticks" in codes(flags)
    assert "scale_ambiguous" not in codes(flags)
    assert 1.0 / calibration.slope == pytest.approx(decade_px, abs=0.5)
    for row, exponent in decades.items():
        assert float(calibration.px_to_value(row)) == pytest.approx(10.0**exponent, rel=0.01)
    assert all(t.value == 10.0 ** decades[t.pos] for t in ticks if t.pos in decades)


def test_real_power_axis_without_minor_ticks_is_ambiguous():
    decades = DECADES_SCHMID
    rows = sorted(decades)
    ticks, alternatives = power_label_ticks(rows, decades)

    calibration, flags = fit_axis(ticks, float(rows[-1] - rows[0]), alternatives=alternatives)

    assert "scale_ambiguous" in codes(flags)
    assert calibration.alternative_scale in {"linear", "log10"}


@pytest.mark.parametrize("keep", [(5, 3), (7, 2), (6, 5)])
def test_real_park_axis_with_only_two_labels_uses_the_lattice(keep):
    decades = {row: exponent for row, exponent in DECADES_PARK.items() if exponent in keep}
    ticks, alternatives = power_label_ticks(ROWS_PARK, decades)

    calibration, flags = fit_axis(ticks, float(ROWS_PARK[-1] - ROWS_PARK[0]), alternatives=alternatives)

    assert calibration.scale == "log10"
    assert {"log_scale_from_minor_ticks", "calibration_few_ticks"} <= codes(flags)
    assert "scale_ambiguous" not in codes(flags)
    assert 1.0 / calibration.slope == pytest.approx(-251.3, abs=0.8)


def test_real_park_axis_single_label_lattice():
    rows = ROWS_PARK
    ticks = make_ticks(rows, [1e5 if r == 955.5 else None for r in rows])

    calibration, flags = fit_axis(ticks, float(rows[-1] - rows[0]))

    assert calibration.method == "log_lattice_single_label"
    assert 1.0 / calibration.slope == pytest.approx(-251.3, abs=0.5)
    assert float(calibration.px_to_value(201.5)) == pytest.approx(1e8, rel=0.02)
    assert "log_calibration_single_label" in codes(flags)


def test_real_lattices_are_not_evenly_spaced():
    for rows in (ROWS_319, ROWS_246A, ROWS_246B, ROWS_PARK, ROWS_SCHMID):
        assert evenly_spaced_step(np.array(rows)) is None


@pytest.mark.parametrize(
    "columns, values, step",
    [
        (COLS_319_X, VALUES_319_X, 0.5 / 107.5),
        (COLS_246A_X, VALUES_246A_X, 1.0 / 79.0),
        (COLS_246B_X, VALUES_246B_X, 0.5 / 94.0),
    ],
)
def test_real_x_axes_calibrate_linearly(columns, values, step):
    ticks = make_ticks(columns, values)

    calibration, flags = fit_axis(ticks, float(columns[-1] - columns[0]))

    assert calibration.scale == "linear"
    assert calibration.n_ticks_rejected == 0
    assert calibration.slope == pytest.approx(step, rel=0.01)
    assert calibration.rms_px < 0.3
    assert "scale_ambiguous" not in codes(flags)


@pytest.mark.parametrize(
    "columns, label_index, value",
    [(COLS_319_X, 0, 2000.0), (COLS_246A_X, 4, 1e3), (COLS_246B_X, 6, 500.0)],
)
def test_real_linear_axes_never_pass_as_single_label_lattices(columns, label_index, value):
    ticks = make_ticks(columns, [value if i == label_index else None for i in range(len(columns))])

    calibration, flags = fit_axis(ticks, float(columns[-1] - columns[0]))

    assert calibration is None
    assert "calibration_failed" in codes(flags)
    assert evenly_spaced_step(np.array(columns)) is not None


# ----------------------------------------------------------------------------
# Seeded random sweeps comparing recovered parameters with truth
# ----------------------------------------------------------------------------


def _sweep_noise(rng, n):
    return rng.normal(0.0, 0.3, n)


def test_robustness_sweep_linear_axes():
    rng = np.random.default_rng(20240611)
    failures = []
    trials = 1500
    for trial in range(trials):
        length = float(rng.uniform(300.0, 3000.0))
        n_labels = int(rng.integers(5, 16))
        step_px = float(rng.uniform(0.8, 1.0)) * length / n_labels
        start = float(rng.uniform(5.0, 0.05 * length))
        direction = rng.choice([1.0, -1.0])
        value_step = float(10.0 ** rng.uniform(-3.0, 3.0))
        value_origin = float(rng.choice([0.0, 1.0, -5.0, 10.0, 100.0])) * value_step
        positions = start + step_px * np.arange(n_labels)
        if direction < 0.0:
            positions = length - positions
        true_values = value_origin + value_step * np.arange(n_labels)
        noisy = positions + _sweep_noise(rng, n_labels)
        labels = true_values.copy()
        n_wrong = int(rng.integers(0, n_labels // 4 + 1))
        wrong_indices = rng.choice(n_labels, size=n_wrong, replace=False) if n_wrong else []
        for index in wrong_indices:
            labels[index] += value_step * float(rng.integers(6, 60)) * float(rng.choice([-1.0, 1.0]))
        ticks = make_ticks(noisy, labels)
        # Optional unlabelled minor ticks at half steps.
        if rng.random() < 0.5:
            for i in range(n_labels - 1):
                ticks.append(Tick(pos=float((positions[i] + positions[i + 1]) / 2 + _sweep_noise(rng, 1)[0])))

        calibration, flags = fit_axis(ticks, length)
        ends = [0.0, length]
        true_at_ends = [value_origin + value_step * (px - positions[0]) * direction / step_px * 1.0 if direction > 0 else value_origin + value_step * (px - positions[0]) / (positions[1] - positions[0]) for px in ends]
        if calibration is None or calibration.scale != "linear":
            failures.append((trial, "fit", None if calibration is None else calibration.scale, [f.code for f in flags]))
            continue
        pixel_errors = [abs(float(calibration.value_to_px(v)) - px) for v, px in zip(true_at_ends, ends)]
        if max(pixel_errors) > 2.0:
            failures.append((trial, "pixel", pixel_errors))
        if calibration.n_ticks_rejected != n_wrong:
            failures.append((trial, "reject_count", calibration.n_ticks_rejected, n_wrong))

    assert not failures, f"{len(failures)} of {trials} failed, first: {failures[:5]}"


def test_robustness_sweep_log_axes():
    rng = np.random.default_rng(777)
    failures = []
    trials = 1500
    for trial in range(trials):
        length = float(rng.uniform(400.0, 3000.0))
        n_decades = int(rng.integers(2, 6))
        decade_px = float(rng.uniform(0.9, 1.0)) * length / n_decades
        direction = float(rng.choice([1.0, -1.0]))
        base_exponent = int(rng.integers(0, 5))
        scheme = rng.choice(["decades", "one_two_five"])
        values = []
        for k in range(n_decades + 1):
            values.append(10.0 ** (base_exponent + k))
            if scheme == "one_two_five" and k < n_decades:
                values.extend([2.0 * 10.0 ** (base_exponent + k), 5.0 * 10.0 ** (base_exponent + k)])
        values = np.array(values)
        decades = np.log10(values) - base_exponent
        origin = 0.02 * length if direction > 0 else 0.98 * length
        positions = origin + direction * decade_px * decades
        noisy = positions + _sweep_noise(rng, positions.size)
        labels = values.copy()
        n_wrong = 0
        if positions.size >= 5:
            n_wrong = int(rng.integers(0, positions.size // 4 + 1))
            wrong_indices = rng.choice(positions.size, size=n_wrong, replace=False) if n_wrong else []
            for index in wrong_indices:
                labels[index] *= 10.0 ** float(rng.uniform(0.7, 2.0)) * float(rng.choice([1.0, 7.0]))
        ticks = make_ticks(noisy, labels)
        if rng.random() < 0.7:
            for k in range(n_decades):
                for m in range(2, 10):
                    p = origin + direction * decade_px * (k + math.log10(m))
                    if scheme == "one_two_five" and m in (2, 5):
                        continue
                    ticks.append(Tick(pos=float(p + _sweep_noise(rng, 1)[0])))

        calibration, flags = fit_axis(ticks, length)
        if calibration is None or calibration.scale != "log10":
            failures.append((trial, "fit", None if calibration is None else calibration.scale, [f.code for f in flags], values[:4]))
            continue
        pixel_errors = [abs(float(calibration.value_to_px(v)) - p) for v, p in zip(values, positions)]
        if max(pixel_errors) > 2.0:
            failures.append((trial, "pixel", max(pixel_errors)))
        if abs(1.0 / calibration.slope - direction * decade_px) > 0.01 * decade_px:
            failures.append((trial, "decade", 1.0 / calibration.slope, direction * decade_px))
        if calibration.n_ticks_rejected != n_wrong:
            failures.append((trial, "reject_count", calibration.n_ticks_rejected, n_wrong, [f.code for f in flags]))

    assert not failures, f"{len(failures)} of {trials} failed, first: {failures[:5]}"


def test_robustness_sweep_single_label_lattice():
    rng = np.random.default_rng(424242)
    failures = []
    trials = 800
    for trial in range(trials):
        decade_px = float(rng.uniform(110.0, 700.0)) * float(rng.choice([1.0, -1.0]))
        anchor_exponent = int(rng.integers(2, 6))
        n_before, n_after = int(rng.integers(0, 2)), int(rng.integers(1, 3))
        exponents = range(anchor_exponent - n_before, anchor_exponent + n_after)
        points = lattice_points(1000.0, decade_px, anchor_exponent, exponents)
        anchor_value = 10.0**anchor_exponent
        kept = []
        for p, v in points:
            is_anchor = math.isclose(v, anchor_value)
            if is_anchor or rng.random() > 0.1:  # up to about 10 % of ticks missed
                kept.append((p, v, is_anchor))
        positions = np.array([p for p, _, _ in kept]) + _sweep_noise(rng, len(kept))
        for j, (_, _, is_anchor) in enumerate(kept):
            if is_anchor:
                positions[j] = 1000.0  # the anchor position itself is exact here
        ticks = [Tick(pos=float(pos), value=anchor_value if flag else None) for pos, (_, _, flag) in zip(positions, kept)]
        if len(ticks) < 8:
            continue

        calibration, flags = fit_axis(ticks, float(np.ptp(positions)) * 1.1)

        if calibration is None:
            failures.append((trial, "none", decade_px, len(ticks), [f.message for f in flags]))
            continue
        if abs(1.0 / calibration.slope - decade_px) > 0.01 * abs(decade_px):
            failures.append((trial, "decade", 1.0 / calibration.slope, decade_px))
        if abs(float(calibration.px_to_value(1000.0)) / anchor_value - 1.0) > 0.02:
            failures.append((trial, "anchor", float(calibration.px_to_value(1000.0)), anchor_value))
        if "log_calibration_single_label" not in codes(flags):
            failures.append((trial, "flag"))

    assert not failures, f"{len(failures)} of {trials} failed, first: {failures[:5]}"


def test_false_acceptance_sweep_even_axes_never_become_lattices():
    rng = np.random.default_rng(99)
    cfg = CalibConfig()
    accepted = []
    trials = 1500
    for trial in range(trials):
        length = float(rng.uniform(200.0, 3500.0))
        step = float(rng.uniform(1.5, 180.0))
        n_ticks = int(min(rng.integers(6, 80), length / step))
        if n_ticks < 6:
            continue
        positions = float(rng.uniform(0.0, 50.0)) + step * np.arange(n_ticks)
        positions += rng.normal(0.0, float(rng.uniform(0.0, 0.5)), n_ticks)
        if rng.random() < 0.3:  # some ticks missed
            positions = positions[rng.random(n_ticks) > 0.2]
        if positions.size < 5:
            continue
        anchor_index = int(rng.integers(positions.size))
        anchor_value = float(rng.choice([1e3, 1e4, 5e4, 2e3, 3e5, 7e2, 1e5]))
        check = estimate_decade_length(positions, float(positions[anchor_index]), anchor_value, cfg)
        if check is not None and check.accepted:
            accepted.append((trial, step, n_ticks, anchor_value, check.decade_px, check.n_on_lattice))
        ticks = [Tick(pos=float(p), value=anchor_value if i == anchor_index else None) for i, p in enumerate(positions)]
        calibration, _ = fit_axis(ticks, length)
        if calibration is not None:
            accepted.append((trial, "fit_axis", calibration.scale))

    assert not accepted, f"{len(accepted)} of {trials} accepted, first: {accepted[:5]}"


def test_false_acceptance_sweep_irregular_ticks_never_become_lattices():
    rng = np.random.default_rng(31337)
    accepted = []
    trials = 800
    for trial in range(trials):
        n_ticks = int(rng.integers(6, 40))
        length = float(rng.uniform(300.0, 3000.0))
        positions = np.sort(rng.uniform(0.0, length, n_ticks))
        anchor_index = int(rng.integers(n_ticks))
        anchor_value = float(rng.choice([1e3, 1e4, 2e4, 5e5, 9e3]))
        check = estimate_decade_length(positions, float(positions[anchor_index]), anchor_value)
        if check is not None and check.accepted:
            accepted.append((trial, check.decade_px, check.n_on_lattice, check.n_ticks, check.coverage))

    assert not accepted, f"{len(accepted)} of {trials} accepted, first: {accepted[:5]}"


def test_two_label_power_axes_sweep_resolve_scale_from_minor_ticks():
    rng = np.random.default_rng(1234)
    failures = []
    for trial in range(1200):
        decade_px = float(rng.uniform(120.0, 700.0)) * float(rng.choice([1.0, -1.0]))
        origin = 800.0 + float(rng.uniform(-50.0, 50.0))
        exponent = int(rng.integers(2, 6))
        n_decades = 1 + int(rng.integers(0, 2))
        positions = [origin, origin + decade_px * n_decades]
        values = [10.0**exponent, 10.0 ** (exponent + n_decades)]
        lattice_axis = bool(rng.random() < 0.5)
        ticks = make_ticks(positions, values)
        if lattice_axis:
            for k in range(n_decades):
                for m in range(2, 10):
                    p = origin + decade_px * (k + math.log10(m)) + float(_sweep_noise(rng, 1)[0])
                    ticks.append(Tick(pos=p))
        else:
            n_subdivide = int(rng.choice([4, 5, 10]))
            for i in range(1, n_subdivide):
                ticks.append(Tick(pos=origin + decade_px * n_decades * i / n_subdivide + float(_sweep_noise(rng, 1)[0])))

        calibration, flags = fit_axis(ticks, abs(decade_px) * n_decades * 1.1)

        expected = "log10" if lattice_axis else "linear"
        if calibration is None or calibration.scale != expected or "scale_ambiguous" in codes(flags):
            failures.append((trial, expected, None if calibration is None else calibration.scale, [f.code for f in flags]))

    assert not failures, f"{len(failures)} failed, first: {failures[:5]}"


def test_main_reading_is_kept_when_it_fits():
    """A slightly different alternative reading cannot replace a main reading that is on the fit."""
    ticks = make_ticks([100.0, 200.0, 300.0, 400.0], [1000.0, 2000.0, 3000.0, 4000.0])
    calibration, _ = fit_axis(ticks, AXIS_LENGTH, alternatives={1: [2006.0], 2: [3001.0]})
    assert calibration is not None
    assert [t.value for t in ticks] == [1000.0, 2000.0, 3000.0, 4000.0]
    assert calibration.scale == "linear"
    assert float(calibration.px_to_value(250.0)) == pytest.approx(2500.0, abs=2.0)


# --- Doubtful labels (axes repair, round 2) ------------------------------------------------------


def test_low_confidence_glyph_between_two_end_labels_is_left_out():
    """A '%' read as '2' with low confidence must not block the 100/0 calibration that the confident labels give."""
    ticks = make_ticks([24.0, 418.0, 812.0], [100, 2, 0])
    ticks[1].label_conf = 53.0
    ticks[0].label_conf = ticks[2].label_conf = 95.0
    calibration, flags = fit_axis(ticks, 800.0)
    assert calibration is not None
    assert calibration.px_to_value(418.0) == pytest.approx(50.0, abs=0.01)
    assert [t.used_in_fit for t in ticks] == [True, False, True]
    assert {"tick_label_outliers_rejected", "calibration_few_ticks"} <= codes(flags)


def test_low_confidence_retry_refuses_fragment_reads():
    """Repeated values ('0' of 2000 and of 3000) are fragments: the retry does not calibrate from them."""
    ticks = make_ticks([210.0, 239.0, 716.0], [0, 0, 4000])
    ticks[0].label_conf = 44.0
    ticks[1].label_conf = 92.0
    ticks[2].label_conf = 97.0
    calibration, flags = fit_axis(ticks, 660.0)
    assert calibration is None
    assert "calibration_failed" in codes(flags)



# ----------------------------------------------------------------------------
# Repair round 5: equally good readings of the labels (calibration-1)
# ----------------------------------------------------------------------------


def _parsed_ticks(labels, positions):
    """Ticks and alternatives built from printed labels as axes._fit builds them."""
    from chromfig.textparse import parse_tick_label

    ticks = [Tick(pos=float(p), label=text, value=parse_tick_label(text).value) for text, p in zip(labels, positions)]
    alternatives = {
        i: [v for v in parse_tick_label(t.label).alternatives if v != t.value]
        for i, t in enumerate(ticks)
        if len(parse_tick_label(t.label).alternatives) > 1
    }
    return ticks, alternatives


@pytest.mark.parametrize(
    "labels, kept, other",
    [
        # German grouping against three decimals: 10000 or 10 (exported as 10..40 before, 1000x too small)
        (["10.000", "20.000", "30.000", "40.000"], [10.0, 20.0, 30.0, 40.0], [10000.0, 20000.0, 30000.0, 40000.0]),
        # three-place decimal comma against thousands: 1.25 or 1250
        (["1,250", "1,500", "1,750", "2,000"], [1250.0, 1500.0, 1750.0, 2000.0], [1.25, 1.5, 1.75, 2.0]),
        # a tick mark fused into every label as a minus sign, with no axis direction given
        (["- 5", "- 10", "- 15", "- 20"], [-5.0, -10.0, -15.0, -20.0], [5.0, 10.0, 15.0, 20.0]),
    ],
)
def test_equally_good_second_reading_is_flagged_with_both_readings(labels, kept, other):
    ticks, alternatives = _parsed_ticks(labels, [100.0, 200.0, 300.0, 400.0])

    calibration, flags = fit_axis(ticks, 500.0, alternatives=alternatives)

    assert calibration is not None  # one reading is kept: the main one
    assert float(calibration.px_to_value(100.0)) == pytest.approx(kept[0])
    flag = next(f for f in flags if f.code == "tick_label_reading_ambiguous")
    assert flag.severity == "warning"
    assert sorted(flag.details["chosen_values"]) == sorted(kept)
    assert sorted(flag.details["other_values"]) == sorted(other)
    # The other reading's calibration is recorded, so the reader can redo the conversion.
    other_calibration = AxisCalibration("linear", flag.details["other_slope"], flag.details["other_intercept"], "other")
    assert float(other_calibration.px_to_value(100.0)) == pytest.approx(other[0])
    assert "also fit" in calibration.notes


def test_unambiguous_label_on_the_axis_removes_the_second_reading():
    """'500' has one reading, so 500, 1,000, 1,500 can only be thousands."""
    ticks, alternatives = _parsed_ticks(["500", "1,000", "1,500"], [100.0, 300.0, 500.0])

    calibration, flags = fit_axis(ticks, AXIS_LENGTH, alternatives=alternatives)

    assert [t.value for t in ticks] == [500.0, 1000.0, 1500.0]
    assert not codes(flags) & {"tick_label_reading_ambiguous", "tick_label_reading_chosen"}


def test_axis_direction_decides_a_sign_read_from_fused_tick_marks():
    """A y axis (rows grow downward) whose labels all read '- n': only the unsigned reading grows upward."""
    ticks, alternatives = _parsed_ticks(["- 5", "- 10", "- 15", "- 20"], [400.0, 300.0, 200.0, 100.0])

    calibration, flags = fit_axis(ticks, 500.0, alternatives=alternatives, expected_slope_sign=-1)

    assert float(calibration.px_to_value(150.0)) == pytest.approx(17.5, abs=1e-9)
    assert [t.value for t in ticks] == [5.0, 10.0, 15.0, 20.0]
    flag = next(f for f in flags if f.code == "tick_label_reading_chosen")
    assert flag.severity == "info" and flag.details["evidence"] == "axis direction"
    assert "tick_label_reading_ambiguous" not in codes(flags)


def test_axis_direction_keeps_a_genuine_minus_that_grows_upward():
    ticks, alternatives = _parsed_ticks(["- 5", "- 10", "- 15", "- 20"], [100.0, 200.0, 300.0, 400.0])

    calibration, flags = fit_axis(ticks, 500.0, alternatives=alternatives, expected_slope_sign=-1)

    assert [t.value for t in ticks] == [-5.0, -10.0, -15.0, -20.0]
    assert "tick_label_reading_chosen" in codes(flags) and "tick_label_reading_ambiguous" not in codes(flags)


def test_flattened_powers_on_a_log_axis_raise_no_reading_doubt():
    """'103'..'106' read as 10^3..10^6 on a log lattice: the narrow log fit of 103..106 is no rival."""
    decade = 200.0
    minor = [100.0 + decade * (k + math.log10(m)) for k in range(3) for m in range(2, 10)]
    ticks, alternatives = _parsed_ticks(["103", "104", "105", "106"], [100.0, 300.0, 500.0, 700.0])
    ticks += make_ticks(minor)  # appended after the labels, so the alternatives' indices still hold
    calibration, flags = fit_axis(ticks, AXIS_LENGTH, alternatives=alternatives)

    assert calibration.scale == "log10"
    assert [t.value for t in ticks[:4]] == [1e3, 1e4, 1e5, 1e6]
    assert not codes(flags) & {"tick_label_reading_ambiguous", "tick_label_reading_chosen"}


def test_two_labels_on_a_log_axis_raise_scale_ambiguous():
    """calibration-5: labels 2 and 5 of a log axis (150 px per decade) fit both scales; the doubt is flagged."""
    position = lambda v: 100.0 + 150.0 * math.log10(v)
    ticks = make_ticks([position(2.0), position(5.0)], [2.0, 5.0])

    calibration, flags = fit_axis(ticks, 400.0)

    assert calibration.scale == "linear" and calibration.alternative_scale == "log10"
    assert {"calibration_few_ticks", "scale_ambiguous"} <= codes(flags)


def test_single_label_lattice_notes_say_how_the_fit_was_made():
    """calibration-8: a lattice calibration does not claim a fit of labelled ticks."""
    points = lattice_points(100.0, 300.0, 3, [3, 4])
    positions = [p for p, _ in points]
    values = [v if v == 1e4 else None for _, v in points]
    calibration, _ = fit_axis(make_ticks(positions, values), AXIS_LENGTH)

    assert calibration.method == "log_lattice_single_label"
    assert "unlabelled ticks" in calibration.notes and "not from a fit of labelled ticks" in calibration.notes


def test_dash_printed_before_zero_shows_the_dashes_are_tick_marks():
    """'- 0' is no value anyone prints: the dashes are tick marks fused into the labels (no axis direction given)."""
    ticks, alternatives = _parsed_ticks(["- 0", "- 5", "- 10", "- 15"], [100.0, 200.0, 300.0, 400.0])

    calibration, flags = fit_axis(ticks, 500.0, alternatives=alternatives)

    assert [t.value for t in ticks] == [0.0, 5.0, 10.0, 15.0]
    assert float(calibration.px_to_value(150.0)) == pytest.approx(2.5)
    flag = next(f for f in flags if f.code == "tick_label_reading_chosen")
    assert flag.details["evidence"] == "a dash printed before 0"
    assert "tick_label_reading_ambiguous" not in codes(flags)


def test_dash_before_zero_and_axis_direction_disagreeing_leave_the_reading_in_doubt():
    """A y axis whose '- n' labels grow upward only as negatives, but one label is '- 0': the evidence conflicts."""
    ticks, alternatives = _parsed_ticks(["- 0", "- 5", "- 10", "- 15"], [100.0, 200.0, 300.0, 400.0])

    calibration, flags = fit_axis(ticks, 500.0, alternatives=alternatives, expected_slope_sign=-1)

    assert calibration is not None
    flag = next(f for f in flags if f.code == "tick_label_reading_ambiguous")
    assert flag.details["evidence_conflict"] == {"axis direction": "main", "a dash printed before 0": "rival"}
    assert "tick_label_reading_chosen" not in codes(flags)


def test_unspaced_minus_zero_is_not_evidence_of_tick_marks():
    """'-0' without a space is a (rare) printed sign, not a fused tick mark; the doubt stays flagged."""
    ticks, alternatives = _parsed_ticks(["-0", "- 5", "- 10", "- 15"], [100.0, 200.0, 300.0, 400.0])

    _, flags = fit_axis(ticks, 500.0, alternatives=alternatives)

    assert "tick_label_reading_ambiguous" in codes(flags)
