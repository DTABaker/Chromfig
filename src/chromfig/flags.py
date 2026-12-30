"""Registry of quality-flag codes.

Every flag a module emits must be declared here so that the vocabulary stays
documented and machine-checkable. Severity meanings:

- ``info``: context the user should know; no direct effect on trust in the values.
- ``warning``: values exist but need human review.
- ``error``: the affected component could not be recovered.
"""

from __future__ import annotations

from .models import QualityFlag

FLAG_DEFINITIONS: dict[str, tuple[str, str]] = {
    # Figure location and provenance
    "no_caption_found": ("info", "No caption could be associated with this figure region."),
    "caption_match_uncertain": ("warning", "More than one caption or figure region could be paired; the match is a best guess."),
    "scanned_source": ("info", "The figure comes from a scanned page image."),
    "low_resolution_source": ("warning", "The embedded image resolution is low (below the configured DPI floor)."),
    "rotated_figure": ("warning", "The figure is rotated on the page."),
    "deskew_applied": ("info", "The figure raster was rotated to correct scan skew; see deskew_deg."),
    "page_ocr_used": ("info", "The page has no usable text layer, so captions came from OCR."),
    "ocr_unavailable": ("error", "No usable OCR engine was found (Tesseract, or the engine the run was configured for); only text embedded in the PDF could be read."),
    "no_axes_detected": ("info", "No plot axes were found in this figure."),
    "multi_panel": ("info", "The figure contains more than one plot panel."),
    "inset_present": ("info", "A panel contains an inset with its own axes."),
    "unsupported_plot_type": ("info", "The figure is a plot type this pipeline does not digitize (for example a 2D contour plot or bar chart)."),
    # Axes and calibration
    "axis_x_missing": ("warning", "No x axis line could be identified."),
    "axis_y_missing": ("warning", "No y axis line could be identified."),
    "x_axis_uncalibrated": ("error", "The x axis has no usable numeric calibration."),
    "y_axis_uncalibrated": ("warning", "The y axis has no usable numeric calibration."),
    "y_relative_only": ("warning", "Y values are fractions of the plot height because the y axis has no numeric scale."),
    "tick_labels_unreadable": ("warning", "Tick labels are present but could not be read reliably."),
    "tick_label_low_confidence": ("warning", "One or more tick labels used for calibration had low OCR confidence."),
    "tick_label_outliers_rejected": ("warning", "Some tick labels disagreed with the axis fit and were excluded."),
    "calibration_few_ticks": ("warning", "Calibration rests on only two labelled ticks, so its residual cannot show errors."),
    "calibration_residual_high": ("warning", "Calibration residuals exceed the configured tolerance."),
    "scale_ambiguous": ("warning", "Linear and logarithmic scales fit the tick labels about equally well."),
    "log_scale_from_minor_ticks": ("info", "The logarithmic scale was supported by the minor-tick spacing pattern."),
    "log_calibration_single_label": ("warning", "A logarithmic axis was calibrated from one label plus the minor-tick lattice."),
    "label_center_calibration": ("warning", "No tick marks were found, so label centres were used as calibration positions."),
    "axis_title_unreadable": ("warning", "The axis title could not be read."),
    "axis_unit_missing": ("info", "No unit could be parsed from the axis title."),
    "axis_multiplier_not_applied": ("warning", "The axis title or a nearby label has a scale multiplier. Values are reported as printed on the ticks and were not rescaled."),
    "secondary_y_present": ("info", "A secondary y axis with its own scale was detected."),
    "secondary_assignment_uncertain": ("warning", "It could not be determined which y axis a series belongs to."),
    "shared_axis_calibration": ("info", "This axis has no labels of its own and uses the calibration of an aligned axis in another panel."),
    "broken_axis": ("warning", "Tick values restart or jump along one axis line (a broken or repeated axis)."),
    "cropped_axis": ("warning", "The axis or its labels appear cut off by the figure boundary."),
    "shared_axes_unverified": ("warning", "Panels appear to share an axis, but the alignment could not be confirmed."),
    # Series
    "no_series_found": ("warning", "Axes were found but no data series could be recovered."),
    "overlapping_curves": ("warning", "Curves touch or overlap in places; affected points are flagged."),
    "occlusion_gap": ("warning", "Part of a curve is hidden by another element; no values are reported for those columns."),
    "ambiguous_region": ("warning", "A region could not be assigned to one series and was left out or flagged."),
    "curve_clipped_at_plot_limit": ("warning", "A curve reaches the plot boundary and may be cut off."),
    "dashed_line_gaps": ("info", "The line is dashed or dotted, so values exist only where ink is present."),
    "stacked_offset_traces": ("warning", "Traces look vertically offset for display, so y values are not comparable across traces."),
    "legend_not_found": ("info", "No legend was found for the series."),
    "legend_label_unmatched": ("warning", "A legend entry could not be matched to a recovered series."),
    "series_label_missing": ("info", "A recovered series has no label."),
    "marker_shape_uncertain": ("info", "The marker shape could not be classified reliably."),
    "markers_merged": ("warning", "Touching markers could not be separated."),
    "fit_vs_connect_uncertain": ("warning", "It is unclear whether a line is a fit, a guide to the eye or a connection between markers."),
    "text_overlap_masked": ("info", "Ink under text inside the plot area was masked out."),
    "error_bars_unresolved": ("warning", "Error-bar-like marks were seen but could not be measured."),
    # Classification
    "classification_conflict": ("warning", "Axis labels and caption or text point to different figure types."),
    "classification_low_evidence": ("warning", "Too little readable evidence for a firm classification."),
    "calibration_failed": ("warning", "The tick labels did not support a valid monotonic calibration; see the message for the reason."),
    # Axes (added with axes.py)
    "tick_label_decimal_inferred": ("warning", "OCR lost decimal points in some tick labels; the value was inferred from the format of the other labels of the axis."),
    "tick_labels_rounded": ("warning", "Printed tick labels repeat because they are rounded; only the tick of each repeated value on the regular lattice was used."),
    "labels_off_ticks": ("warning", "Some printed tick labels do not line up with any tick mark; check the axis before trusting its calibration."),
    "axis_out_of_true": ("info", "The axis line is drawn slightly out of true with the raster; see the details for its tilt."),
    "tick_label_power_of_ten_suspected": ("warning", "The printed labels of this axis may be misread by a power of ten (a lost decimal separator or superscript); the values were not changed. Check the axis."),
    "axis_title_inherited": ("info", "The axis has no title of its own; the title was inherited from an aligned panel that shares this axis."),
    "tick_label_alternative_used": ("warning", "A tick value comes from another reading of its label than the text kept in the label, because that reading fits the axis; see the details."),
    # Series (added with the marker repair in raster_series.py)
    "marker_cut_by_frame": ("warning", "A marker is cut by the plot frame; its centre was estimated from the visible part and the size of complete markers."),
    # Pipeline stage (added with the pipeline repair)
    "panel_not_digitized": ("info", "This panel was not digitized; the message states why (out of scope, or a real failure)."),
    "ocr_reads_failed": ("warning", "One or more OCR reads (Tesseract or RapidOCR) of this figure timed out or failed, so some text may be missing."),
    "processing_timed_out": ("error", "Processing this figure exceeded the per-figure time limit; the worker was stopped and the figure was not digitized."),
    "processing_aborted": ("error", "The worker process ended unexpectedly while processing this figure."),
    # Added in repair round 2 (raster)
    "legend_text_unread": ("warning", "Legend keys were found beside text that could not be read; the series of this panel stay unlabelled."),
    "series_identity_doubtful": ("warning", "This series may mix points of different printed series (symbols, line styles or curves); check its identity before use."),
    "label_ambiguous": ("info", "Several legend entries share this colour and style and the series shape could not tell them apart, so no label was given."),
    # Added in repair round 2 (axes)
    "calibration_labels_off_ticks": ("warning", "Fewer than three numeric labels were usable on this axis line and at least one does not sit at a tick mark, so they may be annotations rather than tick labels; no calibration was reported."),
    "printed_scale_unrecovered": ("warning", "Numbers are printed along this axis, but no calibration could be recovered from them; the axis has a printed scale that was not read."),
    # Added in repair round 2 (integ)
    "plot_axes_unresolved": ("warning", "Lines that could be plot axes were seen, but no plot panel could be assembled from them; the figure may be a plot that was not read."),
    "drawn_shapes_removed": ("info", "Traced lines that were the rules of a table, the edges of a box or a closed outline (an ellipse drawn round a feature) inside the plot were removed; they are not data."),
    "sibling_plot_type_conflict": ("warning", "Another panel of this figure with the same printed x and y scales was judged a plot type outside scope; this panel may be the same kind of plot and its series may not be x-y data."),
    # Independent audit of the exported series against the ink (audit.py). The audit is a warning
    # layer: its flags can only add doubt. A panel without audit flags is not validated by it.
    "audit_trace_missed": ("warning", "Curve-like ink in the plot area is not explained by any exported series; a trace may be missing."),
    "audit_trace_stretch_missed": ("warning", "Curve-like ink continues this series where no points were exported; part of the trace may be missing."),
    "audit_markers_missed": ("warning", "Symbols of a repeated size in the plot area are not explained by any exported series; a marker series may be missing."),
    "audit_marker_count_low": ("warning", "More symbols like this series' markers are in the plot than were exported."),
    "audit_points_off_ink": ("warning", "No ink above the audit's contrast threshold (of the series colour, when it has one) was found near some exported points; the values may be invented or displaced, or the ink may be fainter than the threshold."),
    "audit_points_on_legend_key": ("error", "Exported points lie on a legend key; legend symbols are not data."),
    "audit_points_in_legend": ("warning", "Exported points lie inside the legend box."),
    "audit_points_legend_like": ("warning", "Exported markers sit in a column of symbols with labels right of them, the layout of a legend."),
    "audit_points_on_text": ("warning", "Exported points sit on text or glyph-like ink."),
    "audit_series_on_frame": ("error", "The series is a straight line on the plot frame or an axis line, not data."),
    "audit_series_rule_like": ("warning", "The series is a straight line across the plot at one value, like a grid line or rule."),
    "audit_series_loops": ("warning", "The series turns back along x many times, as when a trace runs around marker outlines."),
    # Informational note only (review of the audit): it also fires on genuinely straight data such as a
    # light-scattering log M line, so it does not make a panel doubtful and does not trigger review.
    "audit_series_straight": ("info", "Note: a continuous curve is a ruler-straight segment at an angle. This can be an arrow, box edge or pointer, or genuinely straight data such as a fit or log M line."),
    "audit_series_zigzag": ("warning", "The series jumps up and down between neighbouring points many times, as when a trace hugs marker outlines or letters."),
    "audit_series_split": ("warning", "Two series of the same colour meet end to end; one trace may be split, or a trace changed curves."),
    "audit_series_duplicate": ("warning", "The series lies on the same ink as another series."),
    "audit_legend_count_mismatch": ("warning", "Fewer data series were exported than the legend has entries."),
    "audit_error_bar_no_stroke": ("warning", "Exported error bars have no drawn stroke along them."),
    "audit_ink_mass_unexplained": ("warning", "A large mass of dense ink in the plot area (overlapping traces, a main peak) is not explained by any exported series."),
    # Added at integration: the audit stage itself raised an error. Informational, because the audit is a
    # warning layer: a panel it could not check is neither better nor worse than one it found nothing on.
    "audit_failed": ("warning", "The ink audit of this panel raised an error and did not run; its series were not checked by it, so look at the overlay before using them."),
    # Added in repair round 5 (calibration, axes, textparse)
    "tick_label_reading_ambiguous": ("warning", "The tick labels can be read in two ways that fit the axis equally well (a decimal comma or a thousands separator, or a tick mark read as a minus sign); one reading was kept and both are given in the details. Check the axis."),
    "tick_label_reading_chosen": ("info", "The tick labels can be read in two ways that fit the axis equally well; the reading was chosen from other evidence in the figure, given in the details."),
    "axis_multiplier_suspected": ("warning", "A power of ten (or, at the axis end, an offset such as '+1e3') is printed in the axis title or at the end of the axis but could not be read as a scale multiplier; the printed values may be scaled or shifted by it. Values were not rescaled."),
    "axis_title_partly_unread": ("warning", "Ink continues the axis title on its line but could not be read as a unit or multiplier, so the title may be incomplete; a scale factor printed there (such as x10^3) would be missing. The title is kept as read; the details give what was read of the rest."),
    "secondary_y_promoted": ("warning", "The only numbered y axis of this panel is the line on the side opposite the usual y axis; it serves as the y axis of every series. A series drawn against an unnumbered scale (such as a detector trace in an overlay) would get values of this axis; check."),
    # Added in repair round 5 (vector)
    "vector_markers_overlap": ("info", "Some markers of this vector series overlap other markers in the figure; their centres come from the PDF drawing, but the overlapping ones (point flag marker_overlap) may be hard to tell apart in the figure."),
    # Added in repair round 5 (foundation: figure location, PDF reading)
    "pdf_damaged": ("warning", "MuPDF had to repair this PDF or could not load part of its page content (for example a truncated file); figures, text or curves may be missing. See the details for the MuPDF messages."),
    "possible_missing_panel": ("warning", "The caption names several panels, and a plot-sized graphic on the same page was not included in any figure; a panel of this figure may be missing."),
    "render_resolution_reduced": ("info", "The figure was rendered below its usual resolution so that the raster stays under the pixel cap; see the details for the resolutions."),
    # Added in repair round 6 (pipeline and export)
    "values_beyond_labelled_range": ("info", "Some values of this series lie beyond the smallest or largest labelled tick used in the calibration, so they are extrapolations of it; the points carry x_beyond_labelled_range or y_beyond_labelled_range, and the details say how far."),
    "values_far_beyond_labelled_range": ("warning", "Values of this series extend beyond the labelled ticks by more than half the labelled span; they rest more on the extrapolated calibration than on printed labels. Check the axis."),
    "ocr_disabled": ("info", "OCR was not used (switched off with --no-ocr or use_ocr false, or no OCR reader was passed by the calling code); only text embedded in the PDF was read."),
    # Added in repair round 5 (raster)
    "marker_evidence_weak": ("warning", "Fewer than three complete, well-fitted symbols support this measured_marker series, and no legend symbol key of its colour and shape was found; its points may be curve ink (peak tops, crossings, dots of a dotted line) rather than plotted symbols. All its points are flagged low_confidence."),
    # Added in repair round 7 (raster)
    "marker_outline_incomplete": ("warning", "On some symbols of this marker series, ink of the series' colour that is wider than the module accepts for an error bar continues past the fitted symbol outline for more than the symbol's radius. Either the outline covers only part of the symbol (for example a symbol split by a bar drawn across it) or an unusually thick error bar crosses a small symbol; the two are not told apart. No error bar is exported for those symbols (all four arms are left out), their centres may be off, and the points are flagged low_confidence."),
}


def make_flag(code: str, message: str = "", scope: str = "figure", **details) -> QualityFlag:
    """Create a QualityFlag for a declared code; raises KeyError for undeclared codes."""
    severity, description = FLAG_DEFINITIONS[code]
    return QualityFlag(code=code, severity=severity, message=message or description, scope=scope, details=details or {})
