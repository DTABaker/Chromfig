"""Vision-model flags and the comparison of the answers with the pipeline's run."""

from __future__ import annotations

from typing import Any, Optional, Sequence

import pytest

import chromfig.flags
from chromfig.vlm.compare import (
    TICK_REL_TOL,
    TITLE_CLOSE,
    alnum,
    checker_flags,
    compare_reader,
    normalized_title,
    pair_panels,
    title_similarity,
    unpaired_panels,
    values_close,
)
from chromfig.vlm.vlmflags import VLM_FLAG_DEFINITIONS, VlmFlag, make_vlm_flag

from vlm_helpers import reader_answer, reader_panel

CROP = (500, 400)

CODES_AND_SEVERITIES = {
    "vlm_checker_flagged": "warning",
    "vlm_series_count_differs": "warning",
    "vlm_missing_series": "warning",
    "vlm_false_series": "warning",
    "vlm_trace_problem": "warning",
    "vlm_label_problem": "warning",
    "vlm_series_label_unseen": "info",
    "vlm_tick_values_differ": "warning",
    "vlm_scale_differs": "warning",
    "vlm_axis_title_differs": "warning",
    "vlm_panel_count_differs": "warning",
    "vlm_axis_title_seen": "info",
}


def run_axis(orientation: str, role: str = "primary", *, title: Optional[str] = None, scale: Optional[str] = "linear",
             used: Sequence[float] = ()) -> dict[str, Any]:
    """The fields of a run axis that the comparison reads (as in metadata/<figure key>.json)."""
    return {
        "orientation": orientation, "role": role, "title_raw": title, "scale": scale,
        "ticks": [{"label_raw": f"{v:g}", "value": v, "used_in_fit": True} for v in used]
                 + [{"label_raw": "?", "value": None, "used_in_fit": False}],
    }


def run_series(series_id: str, label: Optional[str] = None, series_type: str = "continuous_curve") -> dict[str, Any]:
    return {"series_id": series_id, "series_type": series_type, "label": label}


def run_panel(panel_id: str = "p1", label: Optional[str] = "a", bbox: Sequence[float] = (20, 10, 480, 340), *,
              axes: Sequence[dict] = (), series: Sequence[dict] = (), exported: bool = True) -> dict[str, Any]:
    return {"panel_id": panel_id, "printed_label": label, "bbox_px": list(bbox),
            "outcome": {"exported": exported}, "axes": list(axes), "series": list(series)}


def codes(flags: Sequence[VlmFlag]) -> list[str]:
    return [flag.code for flag in flags]


def test_text_and_number_rules_match_the_census_evaluation():
    from chromfig.benchmark import evaluate as ev
    cfg = ev.EvalConfig()
    assert (TITLE_CLOSE, TICK_REL_TOL) == (cfg.title_agreement, cfg.tick_value_rel_tol)
    titles = [("Retention time (min)", "retention time, min"), ("", "x"), (None, None), ("log M", "Log M"),
              ("Elution volume / mL", "Elution volume (mL)"), ("Mw", "Mn"), ("100 %", "100%"),
              ("Absorbance (a.u.)", "Absorbance at 254 nm")]
    for a, b in titles:
        assert normalized_title(a) == ev._normalized_title(a)
        assert title_similarity(a, b) == ev._title_similarity(a, b)
    for t in ("A", "(b)", "p2", "main", "", None):
        assert alnum(t) == ev._alnum(t)
    for a, b in [(0.0, 0.0), (1e3, 1000.0000001), (1e3, 1000.01), (1e-15, 0.0), (5.0, -5.0),
                 (2.5e-7, 2.5e-7 * (1 + 5e-7)), (-3.0, -3.0000029)]:
        assert values_close(a, b) == (ev._count_matched([[a]], [b], cfg.tick_value_rel_tol) == 1)


def test_flag_registry():
    assert set(VLM_FLAG_DEFINITIONS) == set(CODES_AND_SEVERITIES)
    assert {code: severity for code, (severity, _) in VLM_FLAG_DEFINITIONS.items()} == CODES_AND_SEVERITIES
    assert all(description for _, description in VLM_FLAG_DEFINITIONS.values())
    assert not set(VLM_FLAG_DEFINITIONS) & set(chromfig.flags.FLAG_DEFINITIONS)
    with pytest.raises(KeyError):
        make_vlm_flag("nope", "figure", "figure")
    flag = make_vlm_flag("vlm_scale_differs", "axis", "panel p1, x axis", pipeline="linear", model="log")
    assert flag.severity == "warning" and flag.message == VLM_FLAG_DEFINITIONS["vlm_scale_differs"][1]
    assert list(flag.to_dict()) == ["code", "severity", "scope", "place", "message", "details"]
    assert flag.to_dict()["details"] == {"pipeline": "linear", "model": "log"}
    assert make_vlm_flag("vlm_scale_differs", "axis", "x", "own words").message == "own words"


def test_panels_pair_by_unique_letters():
    reader = [reader_panel("b"), reader_panel("A")]
    run = [run_panel("p1", "a"), run_panel("p2", "B")]
    pairing = pair_panels(reader, run, CROP)
    assert set(pairing.pairs) == {(0, 1, "letter"), (1, 0, "letter")}
    assert pairing.reader_unpaired == [] and pairing.run_unpaired == []


def test_panels_pair_by_overlap_in_crop_pixels():
    reader = [reader_panel("", (0.04, 0.025, 0.96, 0.85)), reader_panel("", (0.0, 0.9, 0.1, 1.0))]
    run = [run_panel("p1", None, (20, 10, 480, 340))]
    pairing = pair_panels(reader, run, CROP)
    assert pairing.pairs == [(0, 0, "overlap")]
    assert pairing.reader_unpaired == [1] and pairing.run_unpaired == []


def test_duplicate_or_missing_letters_fall_back_to_overlap():
    reader = [reader_panel("a", (0.04, 0.025, 0.96, 0.85)), reader_panel("a", (0.0, 0.9, 0.1, 1.0))]
    run = [run_panel("p1", "a", (20, 10, 480, 340))]
    assert pair_panels(reader, run, CROP).pairs == [(0, 0, "overlap")]
    reader = [reader_panel("a")]
    run = [run_panel("p1", None)]  # a letter missing on the run's side
    assert pair_panels(reader, run, CROP).pairs == [(0, 0, "overlap")]


def test_unequal_panel_counts_are_never_forced():
    reader = [reader_panel("a", (0.04, 0.025, 0.96, 0.85)), reader_panel("b", (0.0, 0.9, 0.1, 1.0)),
              reader_panel("", (0.5, 0.5, 0.6, 0.6), plot_kind="table")]
    meta = {"panels": [run_panel("p1", None, (20, 10, 480, 340))]}
    pairing = pair_panels(reader, meta["panels"], CROP)
    assert pairing.pairs == [(0, 0, "overlap")]
    assert pairing.reader_unpaired == [1]  # the table is not a plot panel, so it is not listed
    items, flags = compare_reader(reader_answer(*reader), meta, set(), CROP)
    count_flags = [f for f in flags if f.code == "vlm_panel_count_differs"]
    assert len(count_flags) == 1 and count_flags[0].scope == "figure" and count_flags[0].place == "figure"
    assert count_flags[0].details == {"pipeline": 1, "model": 2}
    unpaired = [item for item in items if item.what == "panel pairing"]
    assert len(unpaired) == 1 and unpaired[0].agree is None
    assert unpaired_panels(items) == ["panel b of the reading: not paired with a panel of the run, nothing compared"]


def test_a_panel_that_cannot_be_paired_is_named():
    # the reader's box overlaps the run's panel by less than IOU_MIN and neither side has a letter
    reader = [reader_panel("", (0.0, 0.0, 0.2, 0.2), x_title="Something else", x_scale="log",
                           series_labels=("a", "b", "c"))]
    meta = {"panels": [run_panel("p1", None, (20, 10, 480, 340), series=[run_series("s1"), run_series("s2")])]}
    items, flags = compare_reader(reader_answer(*reader), meta, {("p1", "s1"), ("p1", "s2")}, CROP)
    assert flags == []  # nothing was compared, so nothing differs ...
    assert unpaired_panels(items) == [  # ... and that is said
        "panel 1 of the reading: not paired with a panel of the run, nothing compared",
        "panel p1: not paired with a panel of the model's reading, nothing compared",
    ]


def paired_meta() -> dict[str, Any]:
    return {"panels": [run_panel(
        "p1", "a",
        axes=[run_axis("x", title="Retention time (min)", scale="linear", used=(0, 5, 10)),
              run_axis("y", title=None, scale="linear")],
        series=[run_series("s1", "PS 10k"), run_series("s2", "PS 20k")],
    )]}


def paired_reading() -> dict[str, Any]:
    panel = reader_panel("a", x_title="Elution volume (mL)", x_scale="log", x_ticks=("0", "5", "20"),
                         y_title="Signal", series_labels=("PS 10k", "PS 30k", None))
    panel["series"][2]["kind"] = "fitted_line"
    return reader_answer(panel)


def test_reader_differences_on_a_paired_panel():
    exported = {("p1", "s1"), ("p1", "s2")}
    items, flags = compare_reader(paired_reading(), paired_meta(), exported, CROP)
    assert set(codes(flags)) == {"vlm_axis_title_differs", "vlm_scale_differs", "vlm_tick_values_differ",
                                 "vlm_axis_title_seen", "vlm_series_label_unseen"}
    assert len(flags) == 5
    by_code = {flag.code: flag for flag in flags}
    assert by_code["vlm_tick_values_differ"].details == {"not_read": [10.0]}
    assert by_code["vlm_tick_values_differ"].place == "panel p1, x axis"
    assert by_code["vlm_axis_title_seen"].place == "panel p1, y axis"
    assert by_code["vlm_series_label_unseen"].place == "panel p1, series s2"
    assert by_code["vlm_series_label_unseen"].scope == "series"
    count = [item for item in items if item.what == "series count"]
    assert len(count) == 1 and (count[0].pipeline, count[0].model, count[0].agree) == (2, 2, True)
    assert all(set(item.to_dict()) == {"place", "what", "pipeline", "model", "agree"} for item in items)
    title = [item for item in items if item.what == "axis title" and item.place == "panel p1, x axis"]
    assert title[0].to_dict() == {"place": "panel p1, x axis", "what": "axis title", "pipeline": "Retention time (min)",
                                  "model": "Elution volume (mL)", "agree": False}


def test_reader_agreeing_with_the_run_raises_nothing():
    exported = {("p1", "s1"), ("p1", "s2")}
    reading = reader_answer(reader_panel("A", x_title="retention time, min", x_ticks=("0", "5", "10", "15"),
                                         y_title=None, series_labels=("PS 10k", "PS 20k")))
    items, flags = compare_reader(reading, paired_meta(), exported, CROP)
    assert flags == []
    assert all(item.agree in (True, None) for item in items)


def test_series_count_needs_an_exported_panel():
    meta = paired_meta()
    reading = reader_answer(reader_panel("a", series_labels=("PS 10k", "PS 20k", "PS 30k")))
    items, flags = compare_reader(reading, meta, None, CROP)
    count = [item for item in items if item.what == "series count"]
    assert len(count) == 1 and count[0].agree is None
    assert "vlm_series_count_differs" not in codes(flags)
    assert "vlm_series_label_unseen" not in codes(flags)  # nothing counts as exported
    meta["panels"][0]["outcome"]["exported"] = False
    _, flags = compare_reader(reading, meta, {("p1", "s1"), ("p1", "s2")}, CROP)
    assert "vlm_series_count_differs" not in codes(flags)
    meta["panels"][0]["outcome"]["exported"] = True
    _, flags = compare_reader(reading, meta, {("p1", "s1"), ("p1", "s2")}, CROP)
    flagged = [f for f in flags if f.code == "vlm_series_count_differs"]
    assert len(flagged) == 1 and flagged[0].place == "panel p1" and flagged[0].scope == "panel"
    assert flagged[0].details == {"pipeline": 2, "model": 3}


def checker_panel(panel_id: str = "A", **fields: Any) -> dict[str, Any]:
    panel = {"panel_id": panel_id, "all_series_captured": "yes", "missing_series": [], "non_data_exported": [],
             "bad_traces": [], "wrong_type": [], "label_problems": [], "axis_problems": [], "panel_problems": [],
             "confidence": "medium"}
    panel.update(fields)
    return panel


def test_checker_answer_maps_to_flags():
    check = {"verdict": "ok", "contains_plot_data": "yes", "problems": [], "confidence": "high",
             "panels": [checker_panel(bad_traces=[{"series_id": "s1", "problem": "leaves_curve"}])]}
    flags, texts = checker_flags(check)
    assert codes(flags) == ["vlm_trace_problem"]
    assert flags[0].place == "panel A, series s1" and flags[0].details == {"series_id": "s1", "problem": "leaves_curve"}
    check = {"verdict": "wrong", "contains_plot_data": "yes", "confidence": "medium",
             "problems": ["the legend was traced"],
             "panels": [checker_panel(
                 missing_series=["blue curve", "red curve"],
                 non_data_exported=[{"series_id": "s3", "sits_on": "legend"}],
                 label_problems=[{"series_id": "s1", "problem": "wrong_label"}],
                 wrong_type=[{"series_id": "s2", "should_be": "markers"}],
                 axis_problems=[{"axis": "x", "problem": "tick_values"}],
                 panel_problems=["panels_merged"])]}
    flags, texts = checker_flags(check)
    assert codes(flags) == ["vlm_checker_flagged", "vlm_missing_series", "vlm_missing_series", "vlm_false_series",
                            "vlm_label_problem"]
    assert flags[0].details == {"verdict": "wrong"} and flags[0].place == "figure"
    assert [f.details for f in flags[1:3]] == [{"series": "blue curve"}, {"series": "red curve"}]
    assert flags[1].place == "panel A" and flags[1].scope == "panel"
    assert flags[3].details == {"series_id": "s3", "sits_on": "legend"} and flags[3].place == "panel A, series s3"
    assert set(texts) == {"problems", "series_captured", "wrong_type", "axis_problems", "panel_problems"}
    assert texts["wrong_type"] == ["panel A: series s2 should be markers"]
    assert texts["problems"] == ["the legend was traced"]
    assert texts["series_captured"] == []
    assert len(texts["axis_problems"]) == 1 and len(texts["panel_problems"]) == 1
    assert codes(checker_flags({"verdict": "needs_review", "panels": []})[0]) == ["vlm_checker_flagged"]
    assert checker_flags({"verdict": "minor_issues", "panels": []}) == (
        [], {"problems": [], "series_captured": [], "wrong_type": [], "axis_problems": [], "panel_problems": []})


def test_checker_statements_raise_their_flags_under_a_lenient_verdict():
    # as in the pilot's scoring: wrong_type "not_data" is a false series; all_series_captured "no" and a panel
    # "unexported" are missing series, also when no series is named
    check = {"verdict": "minor_issues", "contains_plot_data": "yes", "problems": [], "confidence": "high",
             "panels": [checker_panel("p1", wrong_type=[{"series_id": "s2", "should_be": "not_data"},
                                                         {"series_id": "s3", "should_be": "curve"}]),
                        checker_panel("p2", all_series_captured="no"),
                        checker_panel("unexported", all_series_captured="no", missing_series=["green curve"]),
                        checker_panel("p3", all_series_captured="no", missing_series=["red curve"]),
                        checker_panel("p4", all_series_captured="unsure")]}
    flags, texts = checker_flags(check)
    assert codes(flags) == ["vlm_false_series", "vlm_missing_series", "vlm_missing_series", "vlm_missing_series"]
    assert flags[0].place == "panel p1, series s2" and flags[0].details == {"series_id": "s2", "should_be": "not_data"}
    assert flags[1].place == "panel p2" and flags[1].details == {"series": None, "reason": "not all series captured"}
    assert flags[2].place == "a panel the pipeline did not export" and flags[2].details == {"series": "green curve"}
    assert flags[3].place == "panel p3" and flags[3].details == {"series": "red curve"}  # named: one flag per name
    assert texts["wrong_type"] == ["panel p1: series s2 is not data", "panel p1: series s3 should be curve"]
    assert texts["series_captured"] == [
        "panel p2: not all series were captured",
        "a panel the pipeline did not export: the checker sees a plot panel the pipeline did not export",
        "a panel the pipeline did not export: not all series were captured",
        "panel p3: not all series were captured",
        "panel p4: the checker is unsure whether all series were captured",
    ]
    flags, _ = checker_flags({"verdict": "ok", "panels": [checker_panel("unexported")]})
    assert codes(flags) == ["vlm_missing_series"] and flags[0].details == {"series": None, "reason": "panel not exported"}
