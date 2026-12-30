"""Registry of the vision-model flag codes.

These flags are raised by ``chromfig vlm apply`` and live only in the ``vlm_cross_check``
block of a figure's metadata and in the ``vlm/`` records. They are never mixed into the
pipeline's own flag lists (``chromfig.flags.FLAG_DEFINITIONS``), and no code is shared
with that registry. Severities mean what they mean there: ``info`` is context, ``warning``
asks for a human look.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

VLM_FLAG_DEFINITIONS: dict[str, tuple[str, str]] = {
    "vlm_checker_flagged": ("warning", "The vision-model checker judged the figure as needing review or wrong."),
    "vlm_series_count_differs": ("warning", "The vision-model reader counts a different number of data series in this panel."),
    "vlm_missing_series": ("warning", "The vision-model checker names a data series that was not exported."),
    "vlm_false_series": ("warning", "The vision-model checker says an exported series is not data."),
    "vlm_trace_problem": ("warning", "The vision-model checker reports a bad trace for an exported series."),
    "vlm_label_problem": ("warning", "The vision-model checker reports a wrong or missing label for an exported series."),
    "vlm_series_label_unseen": ("info", "An exported series label is not among the labels the vision-model reader gives its series (not measured in the pilot)."),
    "vlm_tick_values_differ": ("warning", "A tick value used in the calibration is not among the values the vision-model reader read."),
    "vlm_scale_differs": ("warning", "The vision-model reader reads a different axis scale (linear against log)."),
    "vlm_axis_title_differs": ("warning", "The pipeline and the vision-model reader both read an axis title and the texts are not close."),
    "vlm_panel_count_differs": ("warning", "The vision-model reader sees a different number of panels."),
    "vlm_axis_title_seen": ("info", "The pipeline read no axis title; the vision-model reader read one (shown in the cross-check block only)."),
}


@dataclass
class VlmFlag:
    """One vision-model flag: where it applies (``scope``: figure, panel, axis or series; ``place`` in words)."""

    code: str
    severity: str
    scope: str
    place: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "scope": self.scope,
            "place": self.place,
            "message": self.message,
            "details": dict(self.details),
        }


def make_vlm_flag(code: str, scope: str, place: str, message: str = "", **details: Any) -> VlmFlag:
    """A flag of a registered code (``KeyError`` otherwise); the message defaults to the code's description."""
    severity, description = VLM_FLAG_DEFINITIONS[code]
    return VlmFlag(code=code, severity=severity, scope=scope, place=place, message=message or description, details=details)
