"""Comparing the vision-model answers with what the pipeline exported, and the flags this raises.

``compare_reader`` sets the reader's answer (a reading of the crop alone) against the figure's
metadata: panel count and pairing, series count of exported panels, axis titles, scales and
the tick values the calibration used, and the exported series labels. ``checker_flags`` turns
the problems the checker names into flags (whatever its verdict) and readable texts.

Nothing here changes the run; the model's text is only carried into items and flag details.
The text and number rules are those of the census evaluation (``chromfig.benchmark.evaluate``),
restated here so that this module stays light; a test keeps the two equal.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

from chromfig.textparse import parse_tick_label
from chromfig.vlm.vlmflags import VlmFlag, make_vlm_flag

NOT_PLOTS = ("scheme_or_drawing", "table")  # reader plot kinds that are no plot panel
TITLE_CLOSE = 0.8  # = EvalConfig.title_agreement
TICK_REL_TOL = 1e-6  # = EvalConfig.tick_value_rel_tol
TICK_ABS_FLOOR = 1e-12  # the floor of the scale in the census evaluation's tick match
IOU_MIN = 0.3  # boxes overlapping less than this are never paired

# reader axis key, name in place strings, run axis (orientation, role)
_AXES = (
    ("x_axis", "x", ("x", "primary")),
    ("y_axis", "y", ("y", "primary")),
    ("y2_axis", "y2", ("y", "secondary")),
)
_RUN_SCALES = {"linear": "linear", "log10": "log"}
_READER_SCALES = ("linear", "log")
_DATA_SERIES_TYPES = ("continuous_curve", "measured_marker")


def normalized_title(text: Optional[str]) -> str:
    return re.sub(r"[^a-z0-9%]+", "", (text or "").lower())


def title_similarity(a: Optional[str], b: Optional[str]) -> float:
    """Similarity of two titles after normalization; 0.0 when either is empty."""
    a, b = normalized_title(a), normalized_title(b)
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def alnum(text: Optional[str]) -> str:
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


def values_close(a: float, b: float) -> bool:
    return abs(a - b) <= TICK_REL_TOL * max(abs(a), abs(b), TICK_ABS_FLOOR)


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection over union of two boxes [x0, y0, x1, y1]; 0.0 when the union is empty."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Pairing:
    """Pairs (reader panel index, run panel index, method); indices into the sequences given."""

    pairs: list[tuple[int, int, str]] = field(default_factory=list)
    reader_unpaired: list[int] = field(default_factory=list)
    run_unpaired: list[int] = field(default_factory=list)


@dataclass
class Item:
    """One compared quantity: the pipeline's value, the model's value, and whether they agree (None: not compared)."""

    place: str
    what: str
    pipeline: Any
    model: Any
    agree: Optional[bool]

    def to_dict(self) -> dict[str, Any]:
        return {"place": self.place, "what": self.what, "pipeline": self.pipeline, "model": self.model, "agree": self.agree}


def _plot_indices(reader_panels: Sequence[Mapping]) -> list[int]:
    return [i for i, panel in enumerate(reader_panels) if panel.get("plot_kind") not in NOT_PLOTS]


def _box(value: Any) -> Optional[list[float]]:
    if isinstance(value, (list, tuple)) and len(value) == 4 and all(isinstance(v, (int, float)) for v in value):
        return [float(v) for v in value]
    return None


def pair_panels(reader_panels: Sequence[Mapping], run_panels: Sequence[Mapping], crop_size: tuple[int, int]) -> Pairing:
    """Pair the reader's plot panels with the run's panels, by printed letter when that is unambiguous, else by overlap.

    Letters decide when every panel on both sides has one and they are unique on each side.
    Otherwise boxes are compared in crop pixels and paired greedily from the largest overlap,
    never below ``IOU_MIN``. Whatever is left is unpaired; no pair is forced.
    """
    plot = _plot_indices(reader_panels)
    reader_letters = {i: alnum(reader_panels[i].get("panel_letter")) for i in plot}
    run_letters = [alnum(panel.get("printed_label")) for panel in run_panels]
    by_letter = (
        all(reader_letters.values()) and all(run_letters)
        and len(set(reader_letters.values())) == len(reader_letters)
        and len(set(run_letters)) == len(run_letters)
    )
    pairs: list[tuple[int, int, str]] = []
    if by_letter:
        for i in plot:
            if reader_letters[i] in run_letters:
                pairs.append((i, run_letters.index(reader_letters[i]), "letter"))
    else:
        w, h = crop_size
        reader_boxes = [(i, box) for i in plot if (box := _box(reader_panels[i].get("box"))) is not None]
        run_boxes = [(j, box) for j, panel in enumerate(run_panels) if (box := _box(panel.get("bbox_px"))) is not None]
        scores = sorted(
            ((iou([b[0] * w, b[1] * h, b[2] * w, b[3] * h], r), i, j) for i, b in reader_boxes for j, r in run_boxes),
            key=lambda t: (-t[0], t[1], t[2]),
        )
        used_reader: set[int] = set()
        used_run: set[int] = set()
        for score, i, j in scores:
            if score < IOU_MIN:
                break
            if i in used_reader or j in used_run:
                continue
            used_reader.add(i)
            used_run.add(j)
            pairs.append((i, j, "overlap"))
        pairs.sort()
    paired_reader = {i for i, _, _ in pairs}
    paired_run = {j for _, j, _ in pairs}
    return Pairing(
        pairs=pairs,
        reader_unpaired=[i for i in plot if i not in paired_reader],
        run_unpaired=[j for j in range(len(run_panels)) if j not in paired_run],
    )


def _reader_name(panel: Mapping, index: int) -> str:
    letter = panel.get("panel_letter")
    return f"panel {letter}" if letter else f"panel {index + 1} of the reading"


def _run_axis(run_panel: Mapping, orientation: str, role: str) -> Optional[Mapping]:
    for axis in run_panel.get("axes") or []:
        if axis.get("orientation") == orientation and axis.get("role") == role:
            return axis
    return None


def _compare_axis(reader_axis: Mapping, run_axis: Mapping, place: str) -> tuple[list[Item], list[VlmFlag]]:
    items: list[Item] = []
    flags: list[VlmFlag] = []

    run_title, model_title = run_axis.get("title_raw"), reader_axis.get("title")
    has_run, has_model = bool(normalized_title(run_title)), bool(normalized_title(model_title))
    if has_run and has_model:
        similarity = title_similarity(run_title, model_title)
        close = similarity >= TITLE_CLOSE
        items.append(Item(place, "axis title", run_title, model_title, close))
        if not close:
            flags.append(make_vlm_flag("vlm_axis_title_differs", "axis", place, pipeline=run_title, model=model_title,
                                       similarity=round(similarity, 3)))
    elif has_model:
        items.append(Item(place, "axis title", run_title, model_title, None))
        flags.append(make_vlm_flag("vlm_axis_title_seen", "axis", place, model=model_title))
    elif has_run:
        items.append(Item(place, "axis title", run_title, model_title, None))

    run_scale, model_scale = run_axis.get("scale"), reader_axis.get("scale")
    if run_scale in _RUN_SCALES and model_scale in _READER_SCALES:
        same = _RUN_SCALES[run_scale] == model_scale
        items.append(Item(place, "axis scale", run_scale, model_scale, same))
        if not same:
            flags.append(make_vlm_flag("vlm_scale_differs", "axis", place, pipeline=run_scale, model=model_scale))
    else:
        items.append(Item(place, "axis scale", run_scale, model_scale, None))

    run_values = [float(t["value"]) for t in run_axis.get("ticks") or [] if t.get("used_in_fit") and t.get("value") is not None]
    model_values = []
    for label in reader_axis.get("tick_labels") or []:
        parsed = parse_tick_label(label) if isinstance(label, str) else None
        if parsed is not None:
            model_values.append(parsed.value)
    if run_values and model_values:
        not_read = [v for v in run_values if not any(values_close(v, m) for m in model_values)]
        items.append(Item(place, "tick values used in the calibration", run_values, model_values, not not_read))
        if not_read:
            flags.append(make_vlm_flag("vlm_tick_values_differ", "axis", place, not_read=not_read))
    elif run_values or model_values:
        items.append(Item(place, "tick values used in the calibration", run_values, model_values, None))
    return items, flags


def _compare_panel(reader_panel: Mapping, run_panel: Mapping, exported: Optional[set[tuple[str, str]]]) -> tuple[list[Item], list[VlmFlag]]:
    panel_id = run_panel.get("panel_id")
    place = f"panel {panel_id}"
    items: list[Item] = []
    flags: list[VlmFlag] = []
    reader_series = reader_panel.get("series") or []
    run_series = run_panel.get("series") or []

    model_count = sum(1 for s in reader_series if s.get("kind") != "fitted_line")
    if exported is not None and (run_panel.get("outcome") or {}).get("exported") is True:
        run_count = sum(1 for s in run_series
                        if s.get("series_type") in _DATA_SERIES_TYPES and (panel_id, s.get("series_id")) in exported)
        items.append(Item(place, "series count", run_count, model_count, run_count == model_count))
        if run_count != model_count:
            flags.append(make_vlm_flag("vlm_series_count_differs", "panel", place, pipeline=run_count, model=model_count))
    else:
        items.append(Item(place, "series count", None, model_count, None))

    for reader_key, name, (orientation, role) in _AXES:
        reader_axis = reader_panel.get(reader_key)
        run_axis = _run_axis(run_panel, orientation, role)
        if isinstance(reader_axis, Mapping) and run_axis is not None:
            axis_items, axis_flags = _compare_axis(reader_axis, run_axis, f"{place}, {name} axis")
            items += axis_items
            flags += axis_flags

    if exported is not None:
        model_labels = {}
        for s in reader_series:
            key = normalized_title(s.get("legend_label"))
            if key:
                model_labels.setdefault(key, s.get("legend_label"))
        for s in run_series:
            label = s.get("label")
            if (panel_id, s.get("series_id")) not in exported or not normalized_title(label):
                continue
            series_place = f"{place}, series {s.get('series_id')}"
            seen = model_labels.get(normalized_title(label))
            items.append(Item(series_place, "series label", label, seen, seen is not None))
            if seen is None:
                flags.append(make_vlm_flag("vlm_series_label_unseen", "series", series_place, label=label))
    return items, flags


def compare_reader(reading: Mapping, meta: Mapping, exported: Optional[set[tuple[str, str]]],
                   crop_size: tuple[int, int]) -> tuple[list[Item], list[VlmFlag]]:
    """Items and flags from setting the reader's answer against the figure's metadata.

    ``exported`` holds the (panel id, series id) pairs of the figure's data CSV, or None when
    no CSV was written; ``crop_size`` is (width, height) of the crop the reader saw, in pixels.
    """
    reader_panels = list(reading.get("panels") or [])
    run_panels = list(meta.get("panels") or [])
    items: list[Item] = []
    flags: list[VlmFlag] = []

    n_model = len(_plot_indices(reader_panels))
    n_run = len(run_panels)
    items.append(Item("figure", "panel count", n_run, n_model, n_run == n_model))
    if n_run != n_model:
        flags.append(make_vlm_flag("vlm_panel_count_differs", "figure", "figure", pipeline=n_run, model=n_model))

    pairing = pair_panels(reader_panels, run_panels, crop_size)
    for i in pairing.reader_unpaired:
        items.append(Item("figure", PAIRING, None, _reader_name(reader_panels[i], i), None))
    for j in pairing.run_unpaired:
        panel_id = run_panels[j].get("panel_id")
        items.append(Item(f"panel {panel_id}", PAIRING, panel_id, None, None))
    for i, j, method in pairing.pairs:
        items.append(Item(f"panel {run_panels[j].get('panel_id')}", f"paired by {method}",
                          run_panels[j].get("printed_label"), _reader_name(reader_panels[i], i), None))
        panel_items, panel_flags = _compare_panel(reader_panels[i], run_panels[j], exported)
        items += panel_items
        flags += panel_flags
    return items, flags


PAIRING = "panel pairing"  # the ``what`` of the items for panels that could not be paired


def unpaired_panels(items: Sequence[Item]) -> list[str]:
    """One sentence per panel (of the run or of the reading) that could not be paired, so nothing was compared."""
    out = []
    for item in items:
        if item.what != PAIRING:
            continue
        if item.place != "figure":  # a panel of the run (the reading's panels are placed at the figure)
            out.append(f"{item.place}: not paired with a panel of the model's reading, nothing compared")
        else:
            name = str(item.model)
            name = name if name.endswith("of the reading") else f"{name} of the reading"
            out.append(f"{name}: not paired with a panel of the run, nothing compared")
    return out


def _words(code: Any) -> str:
    return str(code).replace("_", " ")


UNEXPORTED_PANEL = "unexported"  # the checker's panel id for a plot panel the pipeline did not export


def checker_flags(check: Mapping) -> tuple[list[VlmFlag], dict[str, list[str]]]:
    """Flags for the problems the checker names (whatever its verdict) and its other findings as texts.

    As in the pilot's scoring: a series the checker calls ``not_data`` (``wrong_type``) is a false
    series, and a panel with ``all_series_captured`` "no" or the panel id "unexported" is a missing
    series even when no series is named.
    """
    flags: list[VlmFlag] = []
    texts: dict[str, list[str]] = {
        "problems": [str(p) for p in check.get("problems") or []],
        "series_captured": [],
        "wrong_type": [],
        "axis_problems": [],
        "panel_problems": [],
    }
    verdict = check.get("verdict")
    if verdict in ("needs_review", "wrong"):
        flags.append(make_vlm_flag("vlm_checker_flagged", "figure", "figure", verdict=verdict))
    for panel in check.get("panels") or []:
        panel_id = panel.get("panel_id")
        unexported = panel_id == UNEXPORTED_PANEL
        place = "a panel the pipeline did not export" if unexported else f"panel {panel_id}"

        def series_place(entry: Mapping) -> str:
            return f"{place}, series {entry.get('series_id')}"

        named_missing = list(panel.get("missing_series") or [])
        for text in named_missing:
            flags.append(make_vlm_flag("vlm_missing_series", "panel", place, series=text))
        captured = panel.get("all_series_captured")
        if not named_missing and (unexported or captured == "no"):
            flags.append(make_vlm_flag("vlm_missing_series", "panel", place, series=None,
                                       reason="panel not exported" if unexported else "not all series captured"))
        if unexported:
            texts["series_captured"].append(f"{place}: the checker sees a plot panel the pipeline did not export")
        if captured == "no":
            texts["series_captured"].append(f"{place}: not all series were captured")
        elif captured == "unsure":
            texts["series_captured"].append(f"{place}: the checker is unsure whether all series were captured")
        for entry in panel.get("non_data_exported") or []:
            flags.append(make_vlm_flag("vlm_false_series", "series", series_place(entry),
                                       series_id=entry.get("series_id"), sits_on=entry.get("sits_on")))
        for entry in panel.get("wrong_type") or []:
            if entry.get("should_be") == "not_data":
                flags.append(make_vlm_flag("vlm_false_series", "series", series_place(entry),
                                           series_id=entry.get("series_id"), should_be="not_data"))
        for entry in panel.get("bad_traces") or []:
            flags.append(make_vlm_flag("vlm_trace_problem", "series", series_place(entry),
                                       series_id=entry.get("series_id"), problem=entry.get("problem")))
        for entry in panel.get("label_problems") or []:
            flags.append(make_vlm_flag("vlm_label_problem", "series", series_place(entry),
                                       series_id=entry.get("series_id"), problem=entry.get("problem")))
        for entry in panel.get("wrong_type") or []:
            should_be = entry.get("should_be")
            verb = "is not data" if should_be == "not_data" else f"should be {_words(should_be)}"
            texts["wrong_type"].append(f"{place}: series {entry.get('series_id')} {verb}")
        for entry in panel.get("axis_problems") or []:
            texts["axis_problems"].append(f"{place}: {entry.get('axis')} axis: {_words(entry.get('problem'))}")
        for problem in panel.get("panel_problems") or []:
            texts["panel_problems"].append(f"{place}: {_words(problem)}")
    return flags, texts
