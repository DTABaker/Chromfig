"""Pixel series from a raster plot area.

The module turns the pixels inside a panel's ``plot_rect`` into curves and
markers, in figure pixels only. Order of work: mask everything that cannot be
data (axes, ticks, frames, gridlines, guides, legends, text, boxes), separate
ink by colour, find markers per colour, recognise the straight lines joining
markers (by geometry, not by tracking), then track what is left column by column.

Symbols are measured on rays from their centre: lines leaving a symbol, blur and
a partly hidden rim do not disturb the template fit that gives shape, size and centre.
Symbols cut by the plot frame are positioned from their visible edge and the size of
complete symbols, and are flagged. Ink explained by lines joining symbols is never data.

Every coordinate returned is measured from ink. Columns with no ink are left
out, never filled, and every doubtful point carries a point flag:
``overlap``, ``occluded``, ``apex_corrected``, ``dense_marker``, ``low_confidence``.

Pixel convention: integer coordinates are pixel centres (see :mod:`chromfig.models`).
Internally everything is measured relative to the region of interest (ROI).
"""

from __future__ import annotations

import functools
import logging
import math
from dataclasses import dataclass, field
from typing import Any, Callable, NamedTuple, Optional, Sequence

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from .flags import make_flag
from .models import Axis, AxisCalibration, BBox, FigureRaster, Panel, Series, TextToken

logger = logging.getLogger(__name__)

_EIGHT = np.ones((3, 3), dtype=bool)
_INFEASIBLE = 1e6
_SERIES_ORDER = {"continuous_curve": 0, "measured_marker": 1, "fitted_line": 2, "connecting_line": 3, "other_line": 4}
_AMBIGUOUS_TOKEN_CHARS = set("oO0DAVvxX+*.,")
_LABEL_JUNK = " \ufffd-_~'`.,:;"


@dataclass
class RasterSeriesConfig:
    """Thresholds for raster series extraction.

    Strengths are fractions of the local background (0 = paper, 1 = black). Unless
    the name says otherwise, lengths are relative to the measured stroke width.
    """

    # Ink model
    ink_weak: float = 0.16  # lowest strength counted as ink
    ink_strong: float = 0.35  # a connected piece of ink needs at least this strength
    ink_noise_factor: float = 5.0  # weak threshold is at least this multiple of the background noise
    bg_block_frac: float = 0.08  # background grid cell, fraction of the shorter ROI side
    bg_block_min_px: int = 12
    bg_percentile: float = 90.0
    bg_max_drop: float = 0.25  # a block may lie at most this far below the global background

    # Static masks
    min_roi_px: int = 16
    axis_margin_px: float = 1.0
    tick_default_len_frac: float = 0.02  # used when a tick has no measured length, fraction of axis length
    frame_edge_px: int = 3
    frame_edge_frac: float = 0.006
    frame_min_cover: float = 0.9

    # Gridlines and guides
    line_band_max_stroke: float = 2.5  # widest straight line band, in strokes
    line_band_min_px: int = 4
    band_body_factor: float = 0.6  # a solid body is thicker than this share of the widest line band
    band_wide_reach: float = 1.0  # ink within this many band widths of a solid body along the band stays
    guide_min_cover: float = 0.25  # least ink coverage along a line to be considered at all
    grid_min_cover: float = 0.45
    grid_min_cover_light: float = 0.85  # a light flat line must run almost across the plot to be a gridline; a pale trace has only flat baselines
    grid_tick_tol_px: float = 2.0
    grid_min_lines: int = 2  # tick-aligned lines count as gridlines only when several exist
    grid_min_tick_share: float = 0.5  # of the ticks on that axis
    grid_light_ratio: float = 0.55  # lines lighter than this share of the darkest ink are gridlines
    grid_faint: float = 0.07  # strength counted when looking for faint gridlines
    guide_min_span_frac: float = 0.4  # a dashed guide spans at least this share of the plot
    guide_max_gap_ratio: float = 3.0  # largest gap in a dashed guide over its median gap
    guide_min_gaps: int = 6
    guide_max_cover: float = 0.9
    guide_max_gap_frac: float = 0.03  # of the plot extent
    vline_max_slope: float = 0.02
    vline_max_rms_px: float = 0.6
    vline_width_ratio: float = 1.5  # p90/p10 of the line width along a straight guide

    # Text and boxes
    token_min_conf: float = 40.0
    token_pad_frac: float = 0.2  # of the token height
    token_max_area_frac: float = 0.06  # of the ROI; larger boxes are OCR accidents
    token_duplicate_iou: float = 0.7  # tokens overlapping this much are copies of one word
    token_word_chars: int = 3  # a confident OCR word has at least this many characters ...
    token_word_conf: float = 85.0  # ... and this confidence; only then may it remove symbol-like glyphs
    symbol_solidity: float = 0.85  # ink over orthogonal hull above which a component is a solid symbol
    symbol_ring_fill: float = 0.9  # the filled outline of a ring covers this share of its hull
    symbol_hole: float = 0.3  # enclosed hole share of a ring
    box_min_side_frac: float = 0.05  # of the shorter ROI side
    box_min_side_stroke: float = 12.0
    box_min_vside_frac: float = 0.02
    box_min_vside_stroke: float = 6.0
    box_corner_tol_frac: float = 0.015  # rounded corners, as a fraction of the shorter ROI side
    box_side_cover: float = 0.7  # share of a box side that must be drawn
    box_max_line_stroke: float = 3.0
    box_corner_tol_stroke: float = 3.0
    # Text found from ink alone (OCR misses words): rows of glyph-sized components on a common baseline
    glyph_min_pt: float = 2.5  # least height of a glyph body, in points
    glyph_max_pt: float = 9.0  # largest height of a glyph body, in points (capitals and digits of up to about 12 pt type)
    glyph_max_aspect: float = 2.6  # widest glyph body (ligatures, touching letters), in body heights
    glyph_gap: float = 0.6  # largest gap between neighbouring glyphs of a word or line, in row heights
    glyph_overlap: float = 0.5  # vertical overlap of a glyph with the row, as a share of the smaller height
    glyph_row_min: int = 3  # least glyph bodies in a text row
    glyph_baseline_tol: float = 0.25  # glyph bottoms (or tops) lie this close to the row's, in row heights ...
    glyph_baseline_share: float = 0.6  # ... for at least this share of the bodies
    glyph_unit_width: float = 0.75  # touching letters count as one glyph per this many row heights of width
    glyph_key_gap: float = 0.3  # a leading symbol this far (row heights) from the next glyph, and twice the letter gaps, is a key, not a letter
    glyph_width_spread: float = 0.3  # (widest - narrowest) / median body width that marks letters, not alike symbols
    glyph_height_spread: float = 0.2  # the same for body heights (lower case beside capitals and digits)
    glyph_alike_iou: float = 0.6  # neighbours of like size overlapping this much when scaled to one box are repeated symbols
    glyph_blob_share: float = 0.6  # rows where more than this share of bodies are symbol-like blobs are symbols, not text
    glyph_pad: float = 0.35  # small marks (dots, hyphens, sub- and superscripts) within this many row heights of a row belong to it
    # Legend keys found beside text rows, without OCR
    key_side_gap: float = 2.5  # largest gap between a key and its text row, in row heights
    key_max_height: float = 2.2  # tallest key, in row heights
    key_centre_tol: float = 0.6  # the key centre lies this close to the row centre, in row heights
    key_column_tol: float = 1.0  # keys of stacked entries share a column within this, in row heights
    key_stack_spacing: float = 3.5  # largest spacing between stacked entries, in row heights
    # Legend columns whose labels are short (repair round 5, [306] Fig. 7 p4: keys beside '48', '77', '193'). Three
    # entries are the fewest that show a column layout (two points always lie on a line); a printed legend spaces its
    # entries evenly (ratio 1.3 leaves room for a sub- or superscript in one label) and draws its keys at one size
    # (ratio 1.6 leaves room for a triangle against a circle of the same nominal size).
    key_short_min_rows: int = 3
    # A key beside an ink text row is judged as a word only when wider than tall (a word is wide); a compact symbol
    # key is left to the symbol logic (_key_is_glyphs).
    # A line sample is a stroke drawn through the middle of its text row and much thinner than the text: a column of
    # it holds ink over at most key_line_thin ROW heights (a stroke of a third of the row height is already bold text),
    # centred within key_line_centre_tol row heights of the row centre (a key's line is drawn at the middle of its
    # label; 0.3 allows for labels with descenders or capitals). Unbroken over key_line_min_run row heights it is a
    # line: wider than the cross-bar or arch of any letter (H, A, m), and shorter than any drawn line sample. These
    # serve only to keep a key (_key_is_glyphs): a letter taken for line ink leaves the old behaviour (repair round 6).
    key_line_thin: float = 0.35
    key_line_centre_tol: float = 0.3
    key_line_min_run: float = 1.0
    key_line_stub: float = 0.25  # a line stub at a piece's end at least this long (row heights) is a line through a symbol; an 'r' arm is shorter
    key_symbol_min: float = 0.3  # a symbol-like blob at least this tall and wide (row heights) is a plot symbol, not a letter
    key_text_min_aspect: float = 1.5
    key_short_spacing_ratio: float = 1.3
    key_short_size_ratio: float = 1.6
    key_line_cover: float = 0.5  # a line-sample key (solid, dashed or dotted) has ink across this share of its width on its densest rows
    key_height_ratio: float = 1.6  # stacked entries have text rows of like height (largest over smallest)

    # Colour separation
    colour_blur_px: float = 1.0
    colour_sharp_strength: float = 0.5  # pixels this strong keep their own chromaticity, unblurred
    colour_wide_blur_px: float = 3.0  # thin JPEG lines lose chroma in whole blocks; low-chroma pixels vote over this radius
    colour_wide_factor: float = 1.2  # that wider vote must clearly exceed the chroma threshold
    colour_wide_min_light: float = 0.2  # only pixels at least this light can be coloured by neighbours (true black cannot)
    colour_seed_strength: float = 0.3
    chroma_min: float = 0.075  # least chromaticity distance from neutral for a colour
    colour_min_mass: float = 0.015  # least share of chromatic ink for a colour cluster
    colour_min_px: int = 30
    hue_separation_deg: float = 22.0  # hue peaks closer than this are one colour
    hue_assign_deg: float = 40.0  # a pixel must lie within this hue of its cluster
    chroma_split_ratio: float = 1.8  # same-hue colours differ by at least this chroma ratio
    colour_spread_px: float = 3.0  # weak ink takes the colour of a seed within this distance

    # Markers
    marker_min_pt: float = 1.7  # smallest credible symbol, in points
    marker_max_frac: float = 0.12  # largest credible symbol, fraction of the shorter ROI side
    marker_hole_frac: float = 0.06  # enclosed holes up to this size (fraction of shorter side) are filled
    marker_hole_min_fill: float = 0.45  # ... when they are compact (area over bounding box)
    marker_hole_max_aspect: float = 1.7
    marker_bridge_px: float = 3.0  # ink of other colours this close to a symbol may belong to it (lines drawn across)
    marker_occluded_share: float = 0.05  # symbols with this share of their area under other ink are flagged occluded
    marker_min_fill: float = 0.35
    marker_min_roundness: float = 0.55
    marker_max_aspect: float = 1.8
    marker_min_stroke: float = 2.2  # a symbol is at least this many strokes across
    marker_min_stroke_fit: float = 2.6  # ... and a symbol on a line, measured on its outline, at least this many,
    marker_confident_cost: float = 0.07  # ... unless its outline matches a template this well
    marker_thin_share: float = 0.5  # or at least this share of such thin symbols, of one size, match that well
    marker_size_low: float = 0.55  # accepted symbol diameter, relative to the consensus
    marker_size_high: float = 1.7
    marker_min_count: int = 3
    marker_merged_max_area: float = 5.0  # blobs up to this many symbol areas may be split
    marker_strip_factor: float = 0.28  # opening radius for trimming bars from a blob, as a share of its smaller side
    marker_strip_keep: float = 0.65  # the trimmed core must keep this share of the blob
    marker_strip_min_aspect: float = 1.18  # only elongated blobs carry attachments worth trimming
    marker_apex_check_stroke: float = 3.2  # blobs narrower than this many strokes may be peak tops
    marker_apex_angle_deg: float = 100.0
    marker_untrusted_min: int = 12  # at least this many symbols are accepted whatever their shape
    marker_consensus_share: float = 0.6  # share of symbols with one shape when fewer than that
    marker_agree_share: float = 0.8  # smaller sets are credible when this share of them agrees on one shape
    marker_consensus_min: int = 6  # from this many symbols, a shared shape is enough; below it three must be trusted
    marker_consensus_iou: float = 0.55  # mean template fit a set of symbols must reach
    marker_size_cv: float = 0.12  # blobs this uniform in size are symbols even when their shapes are unclear
    marker_min_darkness: float = 0.55  # mean darkness of a neutral symbol
    merged_split_min_dist: float = 0.6  # peak spacing for splitting merged symbols, in diameters
    merged_split_peak: float = 0.7  # least peak height, in consensus radii
    text_row_overlap: float = 0.3  # vertical overlap of neighbouring glyph-like blobs in a row
    text_row_cv: float = 0.12  # relative spread of width or height that marks a row as glyphs, not symbols
    text_row_shape_share: float = 0.6  # a tight row of symbols must mostly share one trusted shape
    text_row_gap: float = 1.3  # gap between glyphs, in heights
    text_row_min: int = 3
    shape_conf_min: float = 0.72  # template IoU needed to trust a shape
    shape_margin_min: float = 0.04  # lead over the next shape needed to trust it
    hollow_inner_ratio: float = 0.55  # interior darkness over rim darkness below which a symbol is hollow
    # Symbol outlines measured on rays from the centre
    symbol_rays: int = 72  # angular samples of an outline
    symbol_window: float = 3.0  # half size of the measuring window, in symbol radii
    symbol_band_low: float = 0.5  # outline at half the darkness of the symbol (blur does not move it)
    symbol_band_high: float = 1.6  # pixels much darker than the symbol belong to something else, relative to its plateau
    symbol_band_add: float = 0.1  # ... plus this much
    symbol_gap_frac: float = 0.12  # a ray ends at a gap larger than this share of the radius ...
    symbol_gap_min_px: float = 1.5  # ... but at least this many pixels
    symbol_hole_frac: float = 0.75  # gaps nearer the centre than this share of the radius are ignored (hollow symbols)
    symbol_stub_reach: float = 1.85  # a ray this many median radii long runs along a line leaving the symbol
    symbol_stub_stroke: float = 1.3  # rays within this many line widths of such a ray are the flanks of that line
    symbol_ray_max: float = 4.0  # rays stop at this many symbol radii
    symbol_whisker_cost: float = 0.2  # rays beyond the template cost at most this share of the mean radius
    symbol_blurs: tuple[float, ...] = (0.0, 0.07, 0.14, 0.22, 0.32)  # template blur steps, in half extents; the blur of each symbol edge is measured
    symbol_refit_size: float = 1.25  # symbols larger than this share of the consensus are fitted again with the known size
    symbol_refit_max_cost: float = 0.2  # least fit, relative to the mean radius, for such a refit to be used
    symbol_centre_steps: int = 3  # refinements of the symbol centre
    symbol_shift_max: float = 0.35  # a refinement moves the centre at most this share of the radius
    shape_sig_max: float = 0.09  # largest RMS outline distance for a trusted shape, as a fraction of the mean radius
    shape_sig_margin: float = 0.02  # lead over the next shape needed to trust it
    shape_sig_loose: float = 0.125  # a poorer outline fit is still trusted with a clear lead (small symbols are blocky)
    shape_sig_lead: float = 0.035
    shape_sig_scale: float = 0.3  # outline distance at which the fit score reaches zero
    marker_stroke_cap: float = 0.3  # a line in a plot with whole symbols is at most this share of their size
    marker_open_margin_stroke: float = 0.15  # the opening radius exceeds half a line width by this share of it ...
    marker_open_margin_px: float = 1.0  # ... but by at least this many pixels
    marker_open_retry_px: tuple[float, ...] = (0.0, 2.0, 4.0)  # strokes tried for that opening, added to the measured one (ridge widths come in steps of 2 px)
    marker_open_retry_sizes: float = 0.7  # a wider opening stands only if its blobs are alike: 20th percentile of their diameter over the median
    marker_open_symbol_share: float = 0.5  # the measured stroke stands if at least this share of the opened blobs is symbol sized
    marker_pale_level: float = 0.25  # a symbol lighter than this is never accepted
    marker_lost_colour_share: float = 0.15  # pale neutral symbols with this share of chromatic ink around them are colour lost to JPEG
    level_gap: float = 0.14  # filled symbols of one shape whose darkness differs by this much are separate series
    dedup_diameter: float = 0.5  # symbols of different layers closer than this (in diameters) are one symbol
    marker_group_min: int = 2  # a trusted shape held by this many symbols is a series of its own
    marker_size_split: float = 0.18  # doubtful symbols this much smaller or larger than a shape's series form a series of their own
    chain_confident_cost: float = 0.06  # outline fit below which a shape is sure enough to keep two symbols in different series
    chain_shape_share: float = 0.5  # the majority shape of a joined chain, among all its symbols, must reach this share
    chain_shape_max_cost: float = 0.2  # ... and a symbol may take it only if its outline does not contradict it
    # Symbols cut by the plot frame
    frame_zone_frac: float = 0.02  # the frame search reaches this far from the plot edge
    frame_zone_px: float = 4.0
    frame_block_cover: float = 0.5  # a row or column this blocked belongs to the frame
    frame_touch_px: float = 2.5  # a symbol this close to the frame touches it
    truncated_deficit: float = 0.82  # extent below this share of the consensus means the symbol is cut
    truncated_min_visible: float = 0.33  # least share of the template area that must be visible
    truncated_min_iou: float = 0.62  # least fit between the visible part and a clipped template
    # Lines joining symbols
    connector_neighbours: int = 8  # nearest symbols examined per symbol
    connector_max_frac: float = 0.8  # longest chord, as a fraction of the larger plot side
    connector_tol_stroke: float = 0.6  # the ink centre lies this close to the chord, in strokes
    connector_tol_px: float = 1.5  # ... or this many pixels, whichever is larger
    connector_search_stroke: float = 2.0  # half width of the corridor examined, in strokes
    connector_bow_px: float = 0.8  # ink bowing from the chord by this much halfway along it ...
    connector_bow_stroke: float = 0.2  # ... or this many strokes means a curved line, not a straight join
    connector_bow_share: float = 0.7  # the bow must keep its sign along this share of the chain
    connector_kink_deg: float = 6.0  # a chain turning by at least this many degrees at its symbols is a polyline
    connector_triangle_tol: float = 0.3  # extra lateral tolerance at a triangle, in half extents of the triangle
    connector_margin_px: float = 1.5  # chord samples start this far outside the symbol outline
    connector_end_samples: int = 12  # the line must reach the symbol centre: samples read at each chord end
    connector_end_tol_px: float = 1.5  # ... the ink there may miss the centre by this many pixels
    connector_end_tol_stroke: float = 0.45  # ... or this many strokes
    connector_min_visible_px: float = 3.0  # chords with less visible length than this cannot be judged
    connector_min_cover: float = 0.88  # share of the visible chord that must carry ink (solid line)
    connector_dash_cover: float = 0.3  # broken lines reach at least this
    connector_dash_min_runs: int = 2
    connector_dash_max_gap: float = 6.0  # longest gap of a broken line, in strokes
    connector_max_hidden: float = 0.6  # chords hidden more than this cannot be judged
    connector_extend_diam: float = 2.5  # a chain end "continues" if ink runs on for this many diameters
    connector_extend_cover: float = 0.8
    connector_erase_stroke: float = 0.9  # ink within this many strokes of an accepted chord is the connecting line
    connector_erase_px: float = 2.0
    connector_min_chain_cross: int = 3  # a chord in another layer's ink must belong to a chain of at least this many symbols
    connector_group_share: float = 0.5  # share of a group's symbols that must be joined for the group to count as joined
    dense_spacing: float = 1.15  # neighbours closer than this (in diameters) touch: they form a dense run
    dense_dot_stroke: float = 3.4  # blobs no wider than this many strokes may be the dots of a dotted line (blurred, merged dots look wider than their stroke),
    dense_dot_spacing: float = 2.8  # ... which are spaced this close (in diameters)
    dense_dot_round_stroke: float = 2.0  # a round blob up to this many strokes wide can be a dot however well its outline fits;
    dense_dot_symbol_share: float = 0.5  # any other confidently fitted outline is a symbol, and a chain with this share of symbols is a series, not a line
    dense_min_count: int = 8
    dense_stroke_pt: float = 3.0  # lines at least this thick (points) are treated as dense marker bands

    # Error bars
    bar_min_len_stroke: float = 0.25  # shortest bar past the marker edge, in marker radii
    bar_cap_stroke: float = 2.0  # cap at least this many bar widths wide
    bar_max_len_frac: float = 0.4  # of the plot extent
    bar_gap_px: int = 1  # allowed break in a bar
    bar_symmetry: float = 0.3  # uncapped bars above and below differ in length by at most this share of the longer one
    bar_min_repeat: int = 2  # error bars are exported only when at least this many symbols of a series carry them

    # Tracking
    track_history: int = 6
    track_max_gap_stroke: float = 8.0  # longest bridged gap, in strokes
    track_max_gap_frac: float = 0.02  # or this fraction of the plot width
    run_join_stroke: float = 8.0  # runs split by hidden pixels over at most this length are one run
    run_join_share: float = 0.75  # share of a gap that must be hidden for the runs to be joined
    run_close_stroke: float = 0.35  # vertical gaps smaller than this, in strokes, do not split a run
    dash_min_pieces: int = 6  # broken-line handling needs at least this many short pieces
    dash_min_chain: int = 4  # least pieces in one linked chain
    dash_max_stroke: float = 14.0  # longest piece considered a dash, in strokes
    dash_link_stroke: float = 4.0  # longest link between pieces, in strokes
    dash_min_elongation: float = 1.6  # pieces less elongated than this are dots
    dash_min_alignment: float = 0.5  # cosine between a dash axis and the link leaving it
    match_connected_scale: float = 0.5
    match_centroid_scale: float = 0.2
    match_cap: float = 16.0
    match_kink_scale: float = 0.2  # penalty per pixel of abrupt slope change, relative to the current slope
    match_kink_cap: float = 40.0
    match_disconnected: float = 5.0
    match_young: float = 1.5  # extra cost for very short tracks, so that established tracks keep their runs
    match_unmatched: float = 12.0
    allow_base_stroke: float = 1.0
    allow_gap_stroke: float = 0.25
    allow_slope: float = 0.5
    allow_reach_stroke: float = 5.0  # a run this close to the prediction is reachable, whatever the slope
    share_margin_stroke: float = 0.5
    share_min_height: float = 1.3  # a run must be this many strokes tall to hold two tracks
    share_min_points: int = 8  # a track needs this many points before it may share a run
    sliver_height: float = 0.6  # runs no taller than this, in strokes, cannot start a track beside a claimed run
    sliver_gap: float = 1.5  # within this distance, in strokes
    young_gap_stroke: float = 2.0  # a new track survives a gap of this many strokes,
    young_gap_points: float = 3.0  # plus this many columns per point it already holds
    stitch_gap_frac: float = 0.1  # occlusions up to this share of the plot width may be bridged
    stitch_tol_stroke: float = 2.5
    stitch_explained: float = 0.5  # share of gap columns that must be hidden by something
    stitch_overlap_px: int = 6  # track pieces may overlap by this many columns before being joined
    stitch_free_gap_stroke: float = 3.0  # gaps this small (in strokes) need no occluder to be bridged

    # Track acceptance
    track_min_points_frac: float = 0.02  # of the plot width
    track_min_points_px: int = 8
    track_min_span_frac: float = 0.05  # of the plot width
    track_min_vspan_frac: float = 0.2  # of the plot height
    track_min_fill: float = 0.3  # columns with ink over columns spanned
    text_jag_stroke: float = 1.2  # median column-to-column change that marks glyph-like jitter
    text_zigzag: float = 0.3  # share of direction changes that marks glyph-like jitter
    text_scatter_stroke: float = 0.4  # scatter around the local trend, in strokes, that marks a track through glyphs
    text_scatter_zigzag: float = 0.15  # ...together with at least this share of direction changes
    text_low_fill: float = 0.85  # a short track with gaps this large and ...
    text_gappy_zigzag: float = 0.3  # ... this much direction change, or ...
    text_tall_run_stroke: float = 2.5  # column runs this tall (in strokes) on a short, flat track are glyph stems
    text_tall_max_slope: float = 1.5  # ... unless the track is simply steep
    text_height_cv_low: float = 0.6  # ... very uneven run heights is strung through glyphs
    text_high_zigzag: float = 0.45  # a short track this jittery is strung through glyphs
    text_high_zigzag_span_frac: float = 0.35  # of the plot width
    text_scatter_span_frac: float = 0.5  # the scatter test only applies to tracks shorter than this share of the width
    text_height_cv: float = 0.5
    flat_max_rms_px: float = 0.5
    flat_max_slope: float = 0.01
    flat_short_span_frac: float = 0.3  # flat segments shorter than this are brackets or leaders
    flat_long_span_frac: float = 0.7  # exactly flat lines longer than this are reference lines
    frame_track_frac: float = 0.06  # a long straight track this close to the top or bottom of the plot is a frame line
    frame_track_slope: float = 0.04
    straight_max_rms_px: float = 0.6
    straight_short_span_frac: float = 0.2  # straight marks shorter than this are arrows or leaders

    # Rules along text (underlines, table rules)
    rule_flat_px: float = 2.0  # a rule varies by at most this many pixels plus its stroke width over its length
    rule_text_overlap: float = 0.5  # it runs under or over at least this share of a text line's width
    rule_text_reach: float = 1.5  # and lies within this many text heights of the line

    frame_run_zone: float = 0.015  # trace points this close to the top plot edge (share of plot height) ...
    frame_run_span: float = 0.2  # ... in a straight run this long (share of plot width) follow the frame, not data
    frame_run_rms_px: float = 1.5  # largest deviation from a straight line for such a run, plus the stroke width
    frame_run_gap_px: int = 8  # columns a frame run may skip
    spike_stroke: float = 3.0  # a one-column excursion beyond both neighbours by this many strokes ...
    spike_min_px: float = 4.0  # ... and at least this many pixels is something touching the line
    spike_apex_stroke: float = 6.0  # the same test for an apex-corrected point, in strokes
    spike_min_stroke: float = 1.5  # only on lines at least this wide (px); a hairline may turn within one column
    loop_span_share: float = 0.85  # two traces sharing this share of their column span ...
    loop_close_stroke: float = 3.0  # ... whose ends meet within this many strokes (plus 2 px) at both sides are one closed outline

    # Short pieces absorbed into the gaps of a longer curve
    absorb_max_share: float = 0.3
    absorb_max_overlap: float = 0.1
    absorb_end_reach: float = 6.0  # a piece may extend a curve end by this many strokes
    absorb_tol_stroke: float = 2.5
    absorb_min_match: float = 0.8

    # Point classification
    apex_height_factor: float = 1.3  # run height over stroke needed for apex correction
    stroke_min_columns: int = 8  # least flat columns for a stroke measurement of its own
    apex_window: int = 2  # columns to each side when testing a local extremum
    apex_flat_tol_px: float = 1.0
    overlap_height_factor: float = 1.8
    overlap_min_stroke: float = 2.0
    touch_stroke: float = 1.5  # curves of one layer closer than this, in strokes, are flagged as overlapping
    ambiguous_share: float = 0.25  # a curve with this share of overlap points is flagged as ambiguous
    # Identity at contacts between curves of one colour (repair round 5). Another run of the layer whose centre is
    # within rival_reach_stroke strokes of a point (edges about two line widths apart or less) is a curve the column
    # tracker could as well have followed: the point is in a contact zone and is flagged overlap. Contact stretches
    # closer than junction_join_stroke strokes are one zone. Leaving a zone, the track's branch must turn from the
    # direction before the zone by identity_angle_deg degrees less than any other branch (a smooth curve does not kink
    # at a contact); otherwise every later point is flagged identity_uncertain.
    rival_reach_stroke: float = 3.0
    junction_join_stroke: float = 4.0
    identity_angle_deg: float = 15.0
    # A track whose own branch turns by more than this across a contact is in doubt whatever the other branches do: a
    # smooth trace turns that sharply only at a narrow apex, and there a jump onto the other curve looks the same.
    identity_kink_deg: float = 90.0
    # For a broken line style (repeated gaps near the contact) the directions are measured over this many track
    # windows of columns (6 x 6 = 36 columns): long enough to take in several dashes or dots of common patterns, short
    # enough to stay on one flank of a peak (repair round 6).
    identity_broken_span: float = 6.0
    weak_run_weight: float = 0.35
    clip_zone_frac: float = 0.03  # of the plot height, measured from the top and bottom edge

    # Line against markers
    line_on_marker_radius: float = 0.5  # within this fraction of the marker radius (plus one stroke)
    line_tol_px: float = 1.0
    line_tol_stroke: float = 0.35
    line_end_margin: float = 1.2  # a connecting line ends within this many marker diameters of its last marker
    line_piece_max_frac: float = 0.25  # short line pieces, as a fraction of the plot width, may be connecting pieces
    line_piece_reach: float = 2.5  # ends this close to symbols (in diameters) mark a connecting piece
    line_explained_reach: float = 2.5  # symbols this close to a curve, in diameters, count when judging whether it follows them
    line_explained_share: float = 0.6  # a curve passing at least this share of the symbols in its span follows them
    line_short_trace_frac: float = 0.15  # a line shorter than this share of the plot width is no dense trace in a plot of symbols
    line_exact_px: float = 2.0  # marker centres within this RMS of a line mean the line runs through them
    line_exact_radius: float = 0.18  # ... or this share of a marker radius, whichever is larger
    line_kink_slope: float = 0.08  # slope change that marks a join at a marker
    line_kink_ratio: float = 3.0  # the change across a marker must exceed the change beside it by this factor
    line_kink_fraction: float = 0.4  # share of tested markers with a kink for a clear polyline
    export_connecting_lines: bool = False

    # Legend
    legend_key_reach: float = 7.0  # search distance for a key, in text heights
    legend_key_clear: float = 0.5  # blank strip required beyond the far end of a key, in text heights
    legend_text_margin: float = 0.3  # glyphs within this margin of a word box (in text heights) belong to the text
    legend_frame_height: float = 3.0  # ink taller than this many text heights in that strip is a frame, not clutter
    legend_frame_width: float = 6.0  # ink wider than this many text heights in that strip is a frame, not clutter
    legend_key_inside: float = 0.5  # keys may lie this far into the text box (garbled OCR tokens swallow keys)
    legend_key_min_width: float = 1.2  # a line sample is at least this wide, in text heights
    legend_key_max_height: float = 0.6  # and at most this high
    legend_key_gap: float = 2.5  # largest gap between key and text, in text heights
    legend_row_tol: float = 1.0  # key alignment tolerance, in text heights
    legend_max_spacing: float = 3.0  # largest vertical spacing between entries, in text heights
    legend_spacing_ratio: float = 1.6  # largest over smallest gap between consecutive entries
    legend_row_multiple_tol: float = 0.15  # gaps within this of a whole multiple of the smallest gap mean a row was not read
    legend_lone_key_width: float = 2.0  # a single entry needs a key sample this wide, in text heights
    legend_min_conf: float = 30.0
    legend_min_chars: int = 3  # an OCR line needs at least this many characters to be legend text
    legend_real_conf: float = 60.0
    legend_fragment_cost: float = 0.5  # extra matching cost of a series that is short beside the longest series of the key's colour
    legend_colour_tol: float = 0.2  # absorption-chromaticity tolerance when matching series
    # Hue limit for a legend key to name a series when both are coloured (repair round 5). Mixing with black or white
    # (antialiasing, thin strokes, JPEG) scales absorption and keeps the hue, so one printed colour reads within about
    # 10 degrees; red and purple differ by 60, blue and cyan by 20 to 60. The chroma-distance cost alone let a red key
    # name a purple series ([359] Fig. 5).
    legend_hue_max_deg: float = 30.0
    secondary_colour_tol: float = 0.2
    # Error bars (repair round 7). An error bar is drawn as a line no wider than the symbol's edge and much narrower
    # than the symbol; ink touching the fitted outline on a bar's line that is wider than this share of the symbol's
    # equal-area diameter is more symbol (or a cap lying on the outline), not a bar, and is never measured as one.
    bar_max_width_share: float = 0.4


class _Run(NamedTuple):
    top: int
    bot: int
    centroid: float
    mass: float
    peak: float
    joined: bool = False  # the run was assembled across pixels hidden from view


@dataclass
class _Roi:
    u0: int
    v0: int
    rgb: np.ndarray
    absorb: np.ndarray  # per-channel ink absorption, 0..1
    strength: np.ndarray
    ink: np.ndarray  # shrinks as non-data ink is removed
    blocked: np.ndarray  # pixels where a curve cannot be observed
    frame: tuple[int, int, int, int] = (0, 0, 0, 0)  # first usable row, last usable row, first usable column, last usable column
    guides: Optional[np.ndarray] = None  # ink of long straight lines removed as guides; near-vertical joins of symbols may be among them
    text_rows: list = field(default_factory=list)  # (left, top, right, bottom, height) of text lines found from ink, ROI pixels

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.ink.shape[0]), int(self.ink.shape[1]))

    def block(self, mask: np.ndarray) -> None:
        """Remove ink under ``mask`` and record those pixels as unobservable."""
        self.ink[mask] = False
        self.blocked |= mask


@dataclass
class _Layer:
    key: str
    mask: np.ndarray
    weight: np.ndarray  # coverage of this ink colour, 0..1
    rgb: tuple[int, int, int]
    achromatic: bool


@dataclass
class _Marker:
    u: float
    v: float
    diameter: float
    bbox: tuple[int, int, int, int]  # top, bottom, left, right (half open)
    mask: np.ndarray  # filled symbol inside bbox
    layer: str
    shape: str = "other"
    shape_trusted: bool = False
    shape_iou: float = 0.0
    filled: bool = True
    merged: bool = False
    occluded: bool = False
    err_v_low: float = math.nan
    err_v_high: float = math.nan
    err_u_low: float = math.nan
    err_u_high: float = math.nan
    bar_unresolved: bool = False
    scale: float = 0.0  # half extent of the symbol (fitted template), in pixels
    level: float = 1.0  # darkness of the symbol, 0..1
    outline: Optional[np.ndarray] = None  # cleaned distance from the symbol centre to its outline, per ray
    scores: Optional[dict[str, float]] = None  # outline distance to every template
    truncated: str = ""  # frame side cutting the symbol: top | bottom | left | right
    window: Optional[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = None  # measuring window: top, left, ink, occluder, usable rays
    blur: float = 0.0  # template blur used, in half extents
    links: list[tuple[int, float, float]] = field(default_factory=list)  # connecting chords: partner index, direction angle, covered share
    outline_short: bool = False  # ink of the symbol's colour, wider than a bar, continues past the fitted outline for more than its radius


@dataclass
class _MarkerGroup:
    markers: list[_Marker]
    layer: _Layer
    joined_by: Optional[str] = None  # line style of the connecting line, when one was found
    fit_uncertain: bool = False


@dataclass
class _LayerMarkers:
    markers: list[_Marker]
    footprint: np.ndarray  # pixels hidden from curve tracing
    dense: np.ndarray  # pixels of dense marker runs
    diameter: float = 0.0
    connector: Optional[np.ndarray] = None  # ink explained by lines joining the symbols
    stroke: float = 0.0  # line width of the layer, measured on its ridges
    frame_lost: int = 0  # symbols cut by the frame that could not be recovered


@dataclass
class _Track:
    u: list[int] = field(default_factory=list)
    v: list[float] = field(default_factory=list)
    runs: list[_Run] = field(default_factory=list)
    shared: list[bool] = field(default_factory=list)

    @property
    def last_u(self) -> int:
        return self.u[-1]

    def slope(self, history: int) -> float:
        """Least-squares slope over the recent points not shared with another track."""
        xs: list[float] = []
        ys: list[float] = []
        for i in range(len(self.u) - 1, -1, -1):
            if not self.shared[i]:
                xs.append(float(self.u[i]))
                ys.append(self.v[i])
                if len(xs) == history:
                    break
        if len(xs) < 2:
            return 0.0
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        den = sum((x - mx) ** 2 for x in xs)
        if den == 0.0:
            return 0.0
        return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den

    def predict(self, u: int, history: int) -> tuple[float, float]:
        """Predicted row at column ``u`` and the local slope."""
        slope = self.slope(history)
        return self.v[-1] + slope * (u - self.u[-1]), slope


@dataclass
class _Curve:
    u: np.ndarray
    v: np.ndarray
    top: np.ndarray
    bot: np.ndarray
    flags: list[list[str]]
    layer: _Layer
    stroke_mask: float  # width measured on the mask, in pixels
    stroke_true: float  # width from integrated darkness, in pixels
    rgb: tuple[int, int, int]
    n_gap_dash: int = 0
    n_gap_occluded: int = 0
    line_style: str = "solid"
    clipped: int = 0
    clip_side: str = ""


@dataclass
class _LegendEntry:
    label: str
    text_bbox: BBox
    key_bbox: BBox
    rgb: tuple[int, int, int]
    line_style: Optional[str] = None
    marker_shape: Optional[str] = None
    marker_filled: Optional[bool] = None
    series_id: Optional[str] = None


# --- Small array helpers -----------------------------------------------------------


def _bands(flags: np.ndarray) -> list[tuple[int, int]]:
    """Start and stop indices of the True stretches of a 1-D boolean array."""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], flags.astype(np.int8), [0]))))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def _run_lengths(mask: np.ndarray, axis: int) -> np.ndarray:
    """Length of the ink run through each pixel along ``axis``; 0 where there is no ink."""
    m = mask if axis == 0 else mask.T
    rows, cols = m.shape
    fwd = np.zeros((rows, cols), dtype=np.int32)
    back = np.zeros((rows, cols), dtype=np.int32)
    run = np.zeros(cols, dtype=np.int32)
    for i in range(rows):
        run = (run + 1) * m[i]
        fwd[i] = run
    run = np.zeros(cols, dtype=np.int32)
    for i in range(rows - 1, -1, -1):
        run = (run + 1) * m[i]
        back[i] = run
    out = np.where(m, fwd + back - 1, 0)
    return out if axis == 0 else out.T


def _stroke_width(mask: np.ndarray) -> float:
    """Thinnest prominent local ink thickness (shorter of the vertical and horizontal run)."""
    if not mask.any():
        return 1.0
    thick = np.minimum(_run_lengths(mask, 0), _run_lengths(mask, 1))[mask]
    hist = np.bincount(thick, weights=1.0 / thick)  # each ink run counts once, so that large filled symbols do not dominate
    if hist.size > 2 and hist[2:].sum() >= 0.2 * hist.sum():
        hist[:2] = 0.0  # one-pixel runs are speckle or slivers unless nothing thicker exists
    smooth = np.convolve(hist, [1.0, 2.0, 1.0], mode="same")
    prominent = smooth >= 0.25 * smooth.max()
    maxima = [
        t for t in range(1, smooth.size)
        if prominent[t] and smooth[t] >= smooth[t - 1] and (t + 1 == smooth.size or smooth[t] >= smooth[t + 1])
    ]
    mode = maxima[0] if maxima else int(np.argmax(smooth))
    lo, hi = max(mode - 1, 1), min(mode + 1, hist.size - 1)
    weights = hist[lo : hi + 1]
    return float(np.average(np.arange(lo, hi + 1), weights=weights)) if weights.sum() else float(max(mode, 1))


def _hysteresis(strength: np.ndarray, weak: float, strong: float) -> np.ndarray:
    """Pixels above ``weak`` that are connected to a pixel above ``strong``."""
    labels, count = ndi.label(strength >= weak, structure=_EIGHT)
    if count == 0:
        return np.zeros(strength.shape, dtype=bool)
    peaks = ndi.maximum(strength, labels, index=np.arange(1, count + 1))
    return np.concatenate(([False], peaks >= strong))[labels]


def _fill_small_holes(mask: np.ndarray, max_area: float, min_fill: float = 0.0, max_aspect: float = math.inf) -> np.ndarray:
    """Fill enclosed background regions no larger than ``max_area`` pixels.

    ``min_fill`` and ``max_aspect`` limit filling to compact holes, so that the polygon between two
    crossing lines is not mistaken for the inside of a hollow symbol.
    """
    labels, count = ndi.label(~mask)
    if count == 0:
        return mask.copy()
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    small = sizes <= max_area
    small[0] = False
    edge = np.unique(np.concatenate((labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1])))
    small[edge] = False
    if min_fill > 0.0 or math.isfinite(max_aspect):
        for index, obj in enumerate(ndi.find_objects(labels), start=1):
            if not small[index]:
                continue
            h = obj[0].stop - obj[0].start
            w = obj[1].stop - obj[1].start
            if sizes[index] < min_fill * h * w or max(h, w) > max_aspect * min(h, w):
                small[index] = False
    return mask | small[labels]


def _open_disc(mask: np.ndarray, radius: float) -> np.ndarray:
    """Binary opening with a disc, through distance transforms."""
    core = ndi.distance_transform_edt(mask) > radius
    if not core.any():
        return np.zeros(mask.shape, dtype=bool)
    return (ndi.distance_transform_edt(~core) <= radius) & mask


def _clip_band(a: float, b: float, n: int) -> tuple[int, int]:
    return max(int(math.floor(a)), 0), min(int(math.ceil(b)) + 1, n)


# --- Region of interest and masks ---------------------------------------------------


def _background(rgb: np.ndarray, cfg: RasterSeriesConfig) -> np.ndarray:
    """Local background colour from a grid of bright percentiles, bilinearly interpolated."""
    h, w = rgb.shape[:2]
    block = max(int(cfg.bg_block_frac * min(h, w)), cfg.bg_block_min_px)
    ny, nx = max(h // block, 1), max(w // block, 1)
    ey = np.linspace(0, h, ny + 1).astype(int)
    ex = np.linspace(0, w, nx + 1).astype(int)
    grid = np.empty((ny, nx, 3))
    for i in range(ny):
        for j in range(nx):
            patch = rgb[ey[i] : ey[i + 1], ex[j] : ex[j + 1]].reshape(-1, 3)
            grid[i, j] = np.percentile(patch, cfg.bg_percentile, axis=0)
    floor = np.percentile(rgb.reshape(-1, 3), 75, axis=0) * (1.0 - cfg.bg_max_drop)
    grid = np.maximum(grid, floor)
    if ny == 1 and nx == 1:
        return np.broadcast_to(grid[0, 0], rgb.shape).copy()
    vv, uu = np.mgrid[0:h, 0:w]
    coords = np.stack(((vv + 0.5) * ny / h - 0.5, (uu + 0.5) * nx / w - 0.5))
    out = np.empty(rgb.shape)
    for c in range(3):
        out[..., c] = ndi.map_coordinates(grid[..., c], coords, order=1, mode="nearest")
    return out


def _make_roi(raster: FigureRaster, panel: Panel, cfg: RasterSeriesConfig) -> Optional[_Roi]:
    """Crop the plot area and compute its ink model."""
    x0, y0, x1, y1 = panel.plot_rect
    height, width = raster.rgb.shape[:2]
    u0, u1 = _clip_band(x0, x1, width)
    v0, v1 = _clip_band(y0, y1, height)
    if u1 - u0 < cfg.min_roi_px or v1 - v0 < cfg.min_roi_px:
        return None
    rgb = raster.rgb[v0:v1, u0:u1].astype(np.float64)
    background = _background(rgb, cfg)
    absorb = np.clip(background - rgb, 0.0, None) / np.maximum(background, 1.0)
    strength = absorb.max(axis=2)
    paper = strength[strength < 0.1]
    noise = 1.4826 * float(np.median(np.abs(paper - np.median(paper)))) if paper.size else 0.0
    ink = _hysteresis(strength, max(cfg.ink_weak, cfg.ink_noise_factor * noise), cfg.ink_strong)
    return _Roi(u0, v0, rgb, absorb, strength, ink, np.zeros(ink.shape, dtype=bool))


def _mask_ticks(roi: _Roi, axis: Axis, cfg: RasterSeriesConfig) -> None:
    """Hide tick marks that point into the plot."""
    height, width = roi.shape
    half = max(axis.thickness, 1.0) / 2.0 + cfg.axis_margin_px
    default_length = cfg.tick_default_len_frac * abs(axis.line_end - axis.line_start)
    inward = -1 if axis.side in ("bottom", "right") else 1
    is_x = axis.orientation == "x"
    line = axis.line_pos - (roi.v0 if is_x else roi.u0)
    for tick in axis.ticks:
        if tick.side == "out":
            continue
        length = (tick.length_px if tick.length_px > 0 else default_length) + cfg.axis_margin_px
        along = tick.pos - (roi.u0 if is_x else roi.v0)
        a, b = sorted((line, line + inward * length))
        if is_x:
            r0, r1 = _clip_band(a, b, height)
            c0, c1 = _clip_band(along - half, along + half, width)
        else:
            r0, r1 = _clip_band(along - half, along + half, height)
            c0, c1 = _clip_band(a, b, width)
        patch = np.zeros(roi.shape, dtype=bool)
        patch[r0:r1, c0:c1] = True
        roi.block(patch)


def _mask_axes(roi: _Roi, panel: Panel, cfg: RasterSeriesConfig) -> None:
    """Hide axis lines, inward ticks, the ROI border and frame lines not listed as axes."""
    height, width = roi.shape
    mask = np.zeros(roi.shape, dtype=bool)
    mask[0, :] = mask[-1, :] = True
    mask[:, 0] = mask[:, -1] = True
    for axis in panel.axes:
        half = axis.thickness / 2.0 + cfg.axis_margin_px
        if axis.orientation == "x":
            a, b = _clip_band(axis.line_pos - roi.v0 - half, axis.line_pos - roi.v0 + half, height)
            mask[a:b, :] = True
        else:
            a, b = _clip_band(axis.line_pos - roi.u0 - half, axis.line_pos - roi.u0 + half, width)
            mask[:, a:b] = True
    roi.block(mask)
    for axis in panel.axes:
        _mask_ticks(roi, axis, cfg)
    roi.block(_slanted_edge_lines(roi.ink, cfg))


def _frame_limits(roi: _Roi, cfg: RasterSeriesConfig) -> tuple[int, int, int, int]:
    """First and last usable row and column inside the frame, measured on the pixels blocked at the plot edges."""
    height, width = roi.shape
    reach_v = int(max(cfg.frame_zone_frac * height, cfg.frame_zone_px))
    reach_h = int(max(cfg.frame_zone_frac * width, cfg.frame_zone_px))
    rows = roi.blocked.mean(axis=1)
    cols = roi.blocked.mean(axis=0)
    first_row, last_row, first_col, last_col = 0, height - 1, 0, width - 1
    for r in range(0, min(reach_v + 1, height)):
        if rows[r] >= cfg.frame_block_cover:
            first_row = r + 1
    for r in range(height - 1, max(height - 2 - reach_v, -1), -1):
        if rows[r] >= cfg.frame_block_cover:
            last_row = r - 1
    for c in range(0, min(reach_h + 1, width)):
        if cols[c] >= cfg.frame_block_cover:
            first_col = c + 1
    for c in range(width - 1, max(width - 2 - reach_h, -1), -1):
        if cols[c] >= cfg.frame_block_cover:
            last_col = c - 1
    return first_row, last_row, first_col, last_col


def _slanted_edge_lines(ink: np.ndarray, cfg: RasterSeriesConfig) -> np.ndarray:
    """Frame lines near the ROI edges not listed as axes, allowing a slight slant."""
    height, width = ink.shape
    out = np.zeros(ink.shape, dtype=bool)
    rows = max(cfg.frame_edge_px, int(cfg.frame_edge_frac * height))
    columns = max(cfg.frame_edge_px, int(cfg.frame_edge_frac * width))
    for band in (slice(0, rows + 1), slice(height - rows - 1, height)):
        if ink[band, :].any(axis=0).mean() >= cfg.frame_min_cover:
            out[band, :] |= ink[band, :]
    for band in (slice(0, columns + 1), slice(width - columns - 1, width)):
        if ink[:, band].any(axis=1).mean() >= cfg.frame_min_cover:
            out[:, band] |= ink[:, band]
    return out


def _is_dashed_guide(line: np.ndarray, cfg: RasterSeriesConfig) -> bool:
    """Whether a 1-D on/off pattern spans the plot with regular gaps."""
    on = np.flatnonzero(line)
    if on.size < 2 or (on[-1] - on[0] + 1) < cfg.guide_min_span_frac * line.size:
        return False
    inner = line[on[0] : on[-1] + 1]
    gaps = [b - a for a, b in _bands(~inner)]
    if len(gaps) < cfg.guide_min_gaps or float(np.mean(inner)) > cfg.guide_max_cover:
        return False
    median = float(np.median(gaps))
    return median <= cfg.guide_max_gap_frac * line.size and max(gaps) <= cfg.guide_max_gap_ratio * median


def _is_straight_vertical(ink: np.ndarray, start: int, stop: int, cfg: RasterSeriesConfig) -> bool:
    """Whether a column band holds one straight, uniform, nearly vertical stroke."""
    band = ink[:, start:stop]
    rows = np.flatnonzero(band.any(axis=1))
    hrun = _run_lengths(ink, 1)[:, start:stop]
    narrow = band & (hrun <= (stop - start) + 2)
    keep = np.flatnonzero(narrow.any(axis=1))
    if keep.size < 3 or keep.size < 0.7 * rows.size:
        return False
    cols = np.arange(stop - start, dtype=float)
    widths = narrow[keep].sum(axis=1)
    centres = (narrow[keep] * cols).sum(axis=1) / widths
    slope, intercept = np.polyfit(keep, centres, 1)
    rms = float(np.sqrt(np.mean((centres - slope * keep - intercept) ** 2)))
    p10, p90 = np.percentile(widths, [10, 90])
    return abs(slope) <= cfg.vline_max_slope and rms <= cfg.vline_max_rms_px and p90 <= cfg.vline_width_ratio * max(p10, 1.0) + 1.0


def _band_cover(mask: np.ndarray, start: int, stop: int, along_axis: int) -> float:
    """Fraction of the plot extent covered inside one line band."""
    band = mask[start:stop, :] if along_axis == 1 else mask[:, start:stop]
    return float(band.any(axis=1 - along_axis).mean())


def _remove_line_bands(roi: _Roi, panel: Panel, cfg: RasterSeriesConfig) -> None:
    """Remove gridlines, tick-aligned lines and long straight guides; keep ink where a curve crosses them."""
    if not roi.ink.any():
        return
    max_width = max(cfg.line_band_max_stroke * _stroke_width(roi.ink), cfg.line_band_min_px)
    reference = float(np.percentile(roi.strength[roi.ink], 90))
    # Solid bodies thicker than any line (symbols) keep the guide ink beside them: tips of triangles on a straight guide belong to the symbol.
    bodies = _open_disc(roi.ink, cfg.band_body_factor * max_width + 1.0)
    near_body = ndi.distance_transform_edt(~bodies) <= cfg.band_wide_reach * max_width if bodies.any() else bodies
    for along_axis, offset, orientation in ((1, roi.v0, "y"), (0, roi.u0, "x")):
        ink = roi.ink
        faint = (roi.strength >= cfg.grid_faint) | ink
        faint[roi.blocked] = False
        length = ink.shape[along_axis]
        profile = faint.sum(axis=along_axis)
        cross_run = _run_lengths(ink, 1 - along_axis)
        ticks = [t.pos - offset for ax in panel.axes if ax.orientation == orientation for t in ax.ticks]
        candidates = [(a, b) for a, b in _bands(profile >= cfg.guide_min_cover * length) if b - a <= max_width]
        is_aligned = {
            (a, b): any(abs((a + b - 1) / 2.0 - t) <= cfg.grid_tick_tol_px for t in ticks)
            and _band_cover(faint, a, b, along_axis) >= cfg.grid_min_cover
            for a, b in candidates
        }
        grid_like = sum(is_aligned.values()) >= max(cfg.grid_min_lines, int(cfg.grid_min_tick_share * len(ticks)))
        removal = np.zeros(roi.shape, dtype=bool)
        for start, stop in candidates:
            width = stop - start
            band = (slice(start, stop), slice(None)) if along_axis == 1 else (slice(None), slice(start, stop))
            sub = ink[band]
            line = sub.any(axis=1 - along_axis)
            faint_sub = faint[band]
            faint_line = faint_sub.any(axis=1 - along_axis)
            peak_shade = np.max(roi.strength[band] * faint_sub, axis=1 - along_axis)
            shade = float(np.median(peak_shade[faint_line]))
            light = shade <= cfg.grid_light_ratio * reference and float(faint_line.mean()) >= cfg.grid_min_cover_light and not _band_runs_branch(ink, band, along_axis, roi.blocked, max_width)
            is_line = (
                (grid_like and is_aligned[(start, stop)])
                or light
                or _is_dashed_guide(line, cfg)
                or (along_axis == 0 and _is_straight_vertical(ink, start, stop, cfg))
            )
            if is_line:
                # Keep ink next to a wide body: the tip of a triangle or diamond sitting on a straight guide belongs to the symbol.
                removal[band] = sub & (cross_run[band] <= width) & ~near_body[band]
        roi.block(removal)
        roi.guides = removal if roi.guides is None else (roi.guides | removal)


def _band_runs_branch(ink: np.ndarray, band: tuple[slice, slice], along_axis: int, blocked: np.ndarray, max_width: float) -> bool:
    """Whether ink inside a straight band leaves the band at the end of one of its runs: a trace with a flat piece, not a gridline.

    A gridline crossed by a curve carries on on both sides of the crossing; a flat baseline ends where the trace turns away.
    """
    line = ink[band].any(axis=1 - along_axis)
    if along_axis == 1:
        rows, cols_slice = band
        low, high = rows.start, rows.stop
    else:
        cols_slice, rows = band
        low, high = rows.start, rows.stop
    reach = int(2.0 * max_width + 1.0)
    length = line.size
    for start, stop in _bands(line):
        for end, step in ((start, -1), (stop - 1, 1)):
            probe = end + step
            if probe < 0 or probe >= length or end in (0, length - 1):
                continue  # the run reaches the plot edge
            if along_axis == 1:
                outside = ink[max(low - reach, 0) : low, max(probe - 2, 0) : probe + 3].any() or ink[high : high + reach, max(probe - 2, 0) : probe + 3].any()
                hidden = bool(blocked[low:high, max(probe - 2, 0) : probe + 3].any())
            else:
                outside = ink[max(probe - 2, 0) : probe + 3, max(low - reach, 0) : low].any() or ink[max(probe - 2, 0) : probe + 3, high : high + reach].any()
                hidden = bool(blocked[max(probe - 2, 0) : probe + 3, low:high].any())
            if outside and not hidden:
                return True
    return False


def _usable_token(token: TextToken, roi_area: float, cfg: RasterSeriesConfig) -> bool:
    """Whether a text token can be trusted to mask ink."""
    text = token.text.strip()
    if token.conf < cfg.token_min_conf or not any(ch.isalnum() for ch in text):
        return False
    if len(text) == 1 and text in _AMBIGUOUS_TOKEN_CHARS:
        return False
    x0, y0, x1, y1 = token.bbox
    return (x1 - x0) * (y1 - y0) <= cfg.token_max_area_frac * roi_area


def _orthogonal_fill(crop: np.ndarray) -> np.ndarray:
    """Fill row and column spans (orthogonal convex hull of a binary blob)."""
    rows = np.maximum.accumulate(crop, axis=1) & np.maximum.accumulate(crop[:, ::-1], axis=1)[:, ::-1]
    cols = np.maximum.accumulate(crop, axis=0) & np.maximum.accumulate(crop[::-1, :], axis=0)[::-1, :]
    return rows | cols


def _blob_like(crop: np.ndarray, min_side: float, cfg: RasterSeriesConfig) -> bool:
    """Whether a component looks like a plot symbol rather than a letter: solid and convex, or a ring."""
    h, w = crop.shape
    if min(h, w) < min_side or max(h, w) > cfg.marker_max_aspect * min(h, w):
        return False
    area = float(crop.sum())
    hull = float(_orthogonal_fill(crop).sum())
    if area >= cfg.symbol_solidity * hull:
        return True
    filled = float(ndi.binary_fill_holes(crop).sum())
    return filled >= cfg.symbol_ring_fill * hull and (filled - area) >= cfg.symbol_hole * filled


def _remove_text(roi: _Roi, tokens: Sequence[TextToken], dpi: float, cfg: RasterSeriesConfig) -> int:
    """Remove glyph components that lie inside token boxes; a curve crossing a box survives.

    OCR readily reads a marker as a letter, so an OCR token removes a symbol-like component only
    when it is a confident multi-character word.
    """
    height, width = roi.shape
    labels, count = ndi.label(roi.ink, structure=_EIGHT)
    if count == 0:
        return 0
    objects = ndi.find_objects(labels)
    tops = np.array([o[0].start for o in objects])
    bottoms = np.array([o[0].stop for o in objects])
    lefts = np.array([o[1].start for o in objects])
    rights = np.array([o[1].stop for o in objects])
    drop = np.zeros(count + 1, dtype=bool)
    used = 0
    for token in tokens:
        if not _usable_token(token, float(height * width), cfg):
            continue
        x0, y0, x1, y1 = token.bbox
        pad = cfg.token_pad_frac * (y1 - y0 if token.rotation == 0 else x1 - x0) + 1.0
        left, right = x0 - roi.u0 - pad, x1 - roi.u0 + pad
        top, bottom = y0 - roi.v0 - pad, y1 - roi.v0 + pad
        inside = (lefts >= left) & (rights <= right + 1) & (tops >= top) & (bottoms <= bottom + 1)
        hits = np.flatnonzero(inside) + 1
        confident_word = sum(ch.isalnum() for ch in token.text) >= cfg.token_word_chars and token.conf >= cfg.token_word_conf
        if token.source != "pdf_text" and hits.size and not confident_word:
            min_side = cfg.marker_min_pt * dpi / 72.0
            crops = [labels[objects[k - 1]] == k for k in hits]
            hits = hits[~np.array([_blob_like(c, min_side, cfg) for c in crops], dtype=bool)]
        if hits.size:
            drop[hits] = True
            used += 1
    if used:
        roi.block(drop[labels])
    return used


@dataclass
class _GlyphRow:
    """A line of text found from ink alone: glyph components on a common baseline (ROI pixels)."""

    members: list[int]  # component labels (1-based) of the glyph bodies and small marks
    box: tuple[float, float, float, float]  # left, top, right, bottom (exclusive), ROI pixels
    height: float  # median glyph body height, px
    centre: float = 0.0  # middle of the typical glyph band (sub- and superscripts left out), ROI rows
    weak: bool = False  # two bodies only (touching letters); trusted only as an entry of a keyed stack
    key: Optional[tuple[float, float, float, float]] = None  # legend key beside the row, ROI pixels
    key_is_line: bool = False  # the key carries a line sample across its width (with or without a symbol on it)
    key_members: list[int] = field(default_factory=list)
    key_side: str = ""
    short: bool = False  # two glyphs that alone do not make a text row ("48", "77"); used only inside a keyed legend column
    word_members: list[int] = field(default_factory=list)  # letters of a word found beside the row where a key was sought


def _component_table(labels: np.ndarray, count: int) -> np.ndarray:
    """Per component: top, bottom, left, right (exclusive) and pixel count; row k is label k+1."""
    objects = ndi.find_objects(labels)
    table = np.zeros((count, 5), dtype=float)
    areas = np.bincount(labels.ravel(), minlength=count + 1)[1:]
    for k, obj in enumerate(objects):
        if obj is None:
            continue
        table[k] = (obj[0].start, obj[0].stop, obj[1].start, obj[1].stop, areas[k])
    return table


def row_h_limit(row: dict[str, Any], cfg: RasterSeriesConfig) -> float:
    """Widest small mark that may extend a glyph row (a hyphen or dash), px."""
    return 1.2 * float(np.median(row["h"]))


def _glyph_rows(labels: np.ndarray, table: np.ndarray, dpi: float, cfg: RasterSeriesConfig) -> list[_GlyphRow]:
    """Rows of glyph-sized components with letter-like spacing on a common baseline.

    Found from ink alone, so text that OCR did not return is still recognised. A row of plot
    symbols is not text: its members are alike in size and mostly solid or ring-shaped blobs.
    """
    if table.shape[0] == 0:
        return []
    px = dpi / 72.0
    hmin, hmax = cfg.glyph_min_pt * px, cfg.glyph_max_pt * px
    heights = table[:, 1] - table[:, 0]
    widths = table[:, 3] - table[:, 2]
    body = (heights >= hmin) & (heights <= hmax) & (widths <= cfg.glyph_max_aspect * heights)
    small = (heights < hmin) & (widths <= hmax) & (table[:, 4] > 0)
    order = np.argsort(table[:, 2], kind="stable")
    rows: list[dict[str, Any]] = []
    for k in order:
        if not body[k] and not small[k]:
            continue
        top, bottom, left, right = table[k, :4]
        best, best_gap = None, math.inf
        for row in rows:
            row_h = float(np.median(row["h"]))
            gap = left - row["right"]
            if gap > cfg.glyph_gap * row_h or gap < -0.5 * row_h:
                continue
            overlap = min(bottom, row["bottom"]) - max(top, row["top"])
            if overlap < cfg.glyph_overlap * min(bottom - top, row_h):
                continue
            if gap < best_gap:
                best, best_gap = row, gap
        if not body[k]:
            # a hyphen or dot carries the row on to the next glyph, but neither starts nor counts as one
            if best is not None and bottom - top >= 1 and right - left <= row_h_limit(best, cfg):
                best["right"] = max(best["right"], right)
                best["smalls"].append(k)
            continue
        if best is None:
            rows.append({"bodies": [k], "smalls": [], "h": [bottom - top], "top": top, "bottom": bottom, "left": left, "right": right})
        else:
            best["bodies"].append(k)
            best["h"].append(bottom - top)
            # the row band follows its typical glyphs, not one tall bracket
            best["top"] = float(np.median([table[i, 0] for i in best["bodies"]]))
            best["bottom"] = float(np.median([table[i, 1] for i in best["bodies"]]))
            best["right"] = max(best["right"], right)
    found: list[_GlyphRow] = []
    small_idx = np.flatnonzero(small)
    min_side = cfg.marker_min_pt * px
    for row in rows:
        bodies = sorted(row["bodies"], key=lambda i: table[i, 2])
        if len(bodies) >= cfg.glyph_row_min + 1:
            # a key symbol set close to its text leads the row with a wider gap than any between letters
            # gap after each body to the next mark of the row, hyphens and '=' included
            marks = np.sort(table[bodies + row["smalls"], 2])
            gaps = np.array([float(marks[marks >= table[b, 3] - 1].min(initial=table[n, 2])) - table[b, 3] for b, n in zip(bodies[:-1], bodies[1:])])
            h0 = float(np.median([table[i, 1] - table[i, 0] for i in bodies]))
            for j in (1, 2):  # the key may follow a stray mark such as a broken legend frame
                if len(bodies) - j < cfg.glyph_row_min:
                    break
                lead = bodies[j - 1]
                crop = labels[int(table[lead, 0]) : int(table[lead, 1]), int(table[lead, 2]) : int(table[lead, 3])] == lead + 1
                if gaps[j - 1] >= max(cfg.glyph_key_gap * h0, 2.0 * float(np.median(gaps[j:]))) and _blob_like(crop, min_side, cfg):
                    bodies = bodies[j:]
                    break
        if len(bodies) < 2:
            continue
        h = np.array([table[i, 1] - table[i, 0] for i in bodies])
        w = np.array([table[i, 3] - table[i, 2] for i in bodies])
        row_h = float(np.median(h))
        weak = len(bodies) < cfg.glyph_row_min
        # touching letters count by their width; two letter-sized blobs are no row on their own, but may be a short
        # legend label ("48") when they stand in a keyed column with real rows (see _keyed_stacks)
        short = weak and float(np.sum(np.maximum(1.0, np.rint(w / (cfg.glyph_unit_width * h.max()))))) < cfg.glyph_row_min
        bottoms = np.array([table[i, 1] for i in bodies])
        tops = np.array([table[i, 0] for i in bodies])
        on_base = max(
            float(np.mean(np.abs(bottoms - np.median(bottoms)) <= cfg.glyph_baseline_tol * row_h)),
            float(np.mean(np.abs(tops - np.median(tops)) <= cfg.glyph_baseline_tol * row_h)),
        )
        if on_base < cfg.glyph_baseline_share:
            continue
        spread = lambda a: float(a.max() - a.min()) / max(float(np.median(a)), 1.0)
        crops = [labels[int(table[i, 0]) : int(table[i, 1]), int(table[i, 2]) : int(table[i, 3])] == i + 1 for i in bodies]
        uneven = spread(w) >= cfg.glyph_width_spread or spread(h) >= cfg.glyph_height_spread
        if not uneven and _alike_glyphs(crops) >= cfg.glyph_alike_iou:
            if not short:
                continue  # alike in size and form: repeated symbols or dashes, not letters
            # two alike glyphs ("77") are kept as a short candidate: only a keyed legend column can confirm them
        blobs = sum(_blob_like(c, min_side, cfg) for c in crops)
        if blobs > cfg.glyph_blob_share * len(bodies):
            continue
        top = float(min(table[i, 0] for i in bodies))
        bottom = float(max(table[i, 1] for i in bodies))
        left = float(min(table[i, 2] for i in bodies))
        right = float(max(table[i, 3] for i in bodies))
        pad = cfg.glyph_pad * row_h
        members = [int(i) + 1 for i in bodies]
        if small_idx.size:
            s = table[small_idx]
            inside = (s[:, 0] >= top - pad) & (s[:, 1] <= bottom + pad) & (s[:, 2] >= left - pad) & (s[:, 3] <= right + pad)
            members.extend(int(i) + 1 for i in small_idx[inside])
        found.append(_GlyphRow(members, (left, top, right, bottom), row_h, float(np.median(tops) + np.median(bottoms)) / 2.0, weak, short=short))
    return found


def _row_key(row: _GlyphRow, side: str, labels: np.ndarray, table: np.ndarray, taken: np.ndarray, cfg: RasterSeriesConfig) -> None:
    """Find the key sample (symbol, line sample or both) just beside a text row, on its centre line."""
    left, top, right, bottom = row.box
    h = row.height
    centre = row.centre
    tops, bottoms, lefts, rights = table[:, 0], table[:, 1], table[:, 2], table[:, 3]
    mid = (tops + bottoms) / 2.0
    tall = bottoms - tops
    near_line = (np.abs(mid - centre) <= cfg.key_centre_tol * h) & (tall <= cfg.key_max_height * h) & (table[:, 4] > 0) & ~taken
    reach = cfg.key_side_gap * h
    if side == "left":
        gap = left - rights
    else:
        gap = lefts - right
    cand = np.flatnonzero(near_line & (gap >= 0) & (gap <= reach))
    if cand.size == 0:
        return
    first = int(cand[np.argmin(gap[cand])])
    chain = [first]
    edge = lefts[first] if side == "left" else rights[first]
    # a key may be a symbol with line stubs drawn as separate pieces: take pieces that continue it outward
    for _ in range(4):
        if side == "left":
            nxt = np.flatnonzero(near_line & (rights <= edge) & (edge - rights <= 0.6 * h))
        else:
            nxt = np.flatnonzero(near_line & (lefts >= edge) & (lefts - edge <= 0.6 * h))
        nxt = [int(i) for i in nxt if int(i) not in chain]
        if not nxt:
            break
        chain.extend(nxt)
        edge = min(lefts[nxt]) if side == "left" else max(rights[nxt])
    box = (float(lefts[chain].min()), float(tops[chain].min()), float(rights[chain].max()), float(bottoms[chain].max()))
    if box[2] - box[0] > cfg.legend_key_reach * h or box[3] - box[1] > cfg.key_max_height * h or box[2] - box[0] < 0.4 * h:
        return
    if _key_is_glyphs(chain, box, h, centre, labels, table, cfg):
        # letters of a word beside the row, not a key sample: they are text and are masked with a confirmed row, as the
        # key would have been (a word left in the ink was traced into a curve and cost [28] Fig. 9 a whole series)
        row.word_members = [i + 1 for i in chain]
        return
    row.key, row.key_members, row.key_side = box, [i + 1 for i in chain], side
    r0, r1 = int(box[1]), int(box[3])
    c0, c1 = int(box[0]), int(box[2])
    piece = np.isin(labels[r0:r1, c0:c1], row.key_members)
    if piece.size and c1 - c0 >= cfg.legend_lone_key_width * h:
        rows_ink = piece.mean(axis=1)
        mid = int(np.argmax(rows_ink))
        band = piece[max(mid - 1, 0) : mid + 2].any(axis=0)
        row.key_is_line = float(band.mean()) >= cfg.key_line_cover


def _key_is_glyphs(
    chain: Sequence[int], box: tuple[float, float, float, float], h: float, centre: float, labels: np.ndarray, table: np.ndarray, cfg: RasterSeriesConfig
) -> bool:
    """Whether the pieces taken as a key beside a text row are surely letters ([28] Fig. 9: the word "Chemigram" read
    as the key of "710 - 690 cm-1").

    A key taken for a word loses its legend entry, its symbol example and, once masked as text, its ink, so the rule
    claims a word only where nothing in the pieces could belong to a key (repair round 6; the first-round version lost
    the keys '3 % TEA' and '5 % TEA' of [359] Fig. 5). A compact key (box at most ``key_text_min_aspect`` times as
    wide as tall) is a symbol. Any trace of a line sample keeps the key: a piece that is a dash or dot on the row's
    centre line, a centre-line stroke ``key_line_min_run`` row heights long, or a centre-line stub at least
    ``key_line_stub`` row heights long at a piece's end (a line drawn through a symbol). Thin and centred are measured
    against the TEXT row (``key_line_thin``, ``key_line_centre_tol`` row heights), because a short dash is as tall
    as it is thin. Any symbol-like blob (solid and convex, or a ring) keeps the key as well. Only then do pieces at
    least half the row height tall count as letters, touching letters by width as in _glyph_rows; two or more make
    the key a word.
    """
    if box[2] - box[0] < cfg.key_text_min_aspect * (box[3] - box[1]):
        return False
    thin = max(cfg.key_line_thin * h, 2.0)
    letters = 0.0
    for i in chain:
        top, bottom, left, right = (int(x) for x in table[i, :4])
        tall, wide = bottom - top, right - left
        crop = labels[top:bottom, left:right] == i + 1
        cols = crop.any(axis=0)
        first = np.argmax(crop, axis=0)
        last = crop.shape[0] - 1 - np.argmax(crop[::-1], axis=0)
        middle = top + (first + last) / 2.0 + 0.5
        line = cols & (last - first + 1 <= thin) & (np.abs(middle - centre) <= cfg.key_line_centre_tol * h)
        if line.any():
            if tall <= thin:
                return False  # a dash or dot of a line sample
            for a, b in _bands(line):
                if b - a >= cfg.key_line_min_run * h or ((a == 0 or b == line.size) and b - a >= cfg.key_line_stub * h):
                    return False  # a line sample, or the stub of a line drawn through a symbol
        if _blob_like(crop, cfg.key_symbol_min * h, cfg):
            return False  # a plot symbol
        if tall >= 0.5 * h:
            letters += max(1.0, float(np.rint(wide / (cfg.glyph_unit_width * tall))))
    return letters >= 2.0


def _alike_glyphs(crops: list[np.ndarray], size: int = 16) -> float:
    """Median overlap (IoU) of neighbouring components scaled to one box: near 1 for repeated symbols, low for letters."""
    def norm(c: np.ndarray) -> np.ndarray:
        rows = (np.arange(size) * c.shape[0] / size).astype(int)
        cols = (np.arange(size) * c.shape[1] / size).astype(int)
        return c[np.ix_(rows, cols)]
    scaled = [norm(c) for c in crops]
    ious = [float((a & b).sum()) / max(float((a | b).sum()), 1.0) for a, b in zip(scaled[:-1], scaled[1:])]
    return float(np.median(ious)) if ious else 1.0


def _assign_row_keys(
    rows: list[_GlyphRow], labels: np.ndarray, table: np.ndarray, cfg: RasterSeriesConfig, taken: Optional[np.ndarray] = None
) -> np.ndarray:
    """Give each text row the key beside it; a key is claimed by the row it leads before a row it would trail.

    ``taken`` marks components already claimed (members and keys of rows handled before); the updated mask is returned.
    """
    taken = np.zeros(table.shape[0], dtype=bool) if taken is None else taken
    for row in rows:
        taken[np.array(row.members) - 1] = True
    for side in ("left", "right"):
        for row in rows:
            if row.key is None:
                _row_key(row, side, labels, table, taken, cfg)
        for row in rows:
            if row.key is not None:
                taken[np.array(row.key_members) - 1] = True
            if row.word_members:
                taken[np.array(row.word_members) - 1] = True
    return taken


def _keyed_stacks(rows: list[_GlyphRow], cfg: RasterSeriesConfig) -> list[list[_GlyphRow]]:
    """Text rows whose keys stand in one column, one entry under the next: a legend."""
    out = []
    for stack in _stack_rows(rows, cfg):
        if len(stack) >= 2:
            if sum(not r.weak for r in stack) >= 2:
                out.append(stack)
        elif not stack[0].weak:
            if stack[0].key_is_line:
                out.append(stack)  # a lone entry needs a clear line sample
    return out


def _legend_stacks(rows: list[_GlyphRow], labels: np.ndarray, table: np.ndarray, cfg: RasterSeriesConfig) -> list[list[_GlyphRow]]:
    """Key every text row and return the legends among them.

    Full rows are keyed and stacked first, exactly as if no short row existed. Short rows then get keys only from the
    ink the full rows left, and count only in a short-label column (_short_label_stacks).
    """
    full = [r for r in rows if not r.short]
    short = [r for r in rows if r.short]
    taken = _assign_row_keys(full, labels, table, cfg)
    stacks = _keyed_stacks(full, cfg)
    if short:
        _assign_row_keys(short, labels, table, cfg, taken)
        in_stack = {id(r) for stack in stacks for r in stack}
        stacks += _short_label_stacks(short, [r for r in full if r.key is not None and id(r) not in in_stack], cfg)
    return stacks


def _short_label_stacks(short: list[_GlyphRow], free: list[_GlyphRow], cfg: RasterSeriesConfig) -> list[list[_GlyphRow]]:
    """Legend columns whose labels are mostly short ("48", "77", "193"), from short rows and keyed full rows that are
    in no other legend.

    Short rows are looked at only here, after every full row has had its key and its legend: they never claim a key
    a full row could take and never join or break a legend of full rows (repair round 6: mixed in with the full rows,
    a short row changed which keys and legends were found and so cost [306] Fig. 7 panel a its correct label).
    """
    if not short:
        return []
    return [stack for stack in _stack_rows(short + free, cfg) if any(r.short for r in stack) and _short_label_column(stack, cfg)]


def _stack_rows(rows: list[_GlyphRow], cfg: RasterSeriesConfig) -> list[list[_GlyphRow]]:
    """Keyed rows grouped into columns of entries, one under the next (not yet judged as legends)."""
    keyed = sorted((r for r in rows if r.key is not None), key=lambda r: (r.key_side, r.box[1]))
    stacks: list[list[_GlyphRow]] = []
    for row in keyed:
        kc = (row.key[0] + row.key[2]) / 2.0
        placed = False
        for stack in stacks:
            last = stack[-1]
            if last.key_side != row.key_side:
                continue
            h = max(last.height, row.height)
            lc = (last.key[0] + last.key[2]) / 2.0
            spacing = row.box[1] - last.box[1]
            if abs(kc - lc) <= cfg.key_column_tol * h and 0.8 * h <= spacing <= cfg.key_stack_spacing * h and max(last.height, row.height) <= cfg.key_height_ratio * min(last.height, row.height):
                stack.append(row)
                placed = True
                break
        if not placed:
            stacks.append([row])
    return stacks


def _short_label_column(stack: list[_GlyphRow], cfg: RasterSeriesConfig) -> bool:
    """A column of keys whose labels are mostly short ("48", "77", "193") is a legend when its layout is that of one.

    Two-glyph labels are no text rows on their own, so such a legend has fewer than two full rows. It is accepted when
    at least ``key_short_min_rows`` entries stand under each other at one spacing (within ``key_short_spacing_ratio``),
    their keys are drawn at one size (heights within ``key_short_size_ratio``), and at least one entry is a full text
    row. A pair of digits beside one stray mark meets none of this; plot symbols in a row are not text at all.
    """
    if len(stack) < cfg.key_short_min_rows or all(r.weak for r in stack):
        return False
    spacings = np.diff([(r.box[1] + r.box[3]) / 2.0 for r in stack])
    if spacings.min() <= 0 or spacings.max() > cfg.key_short_spacing_ratio * spacings.min():
        return False
    key_h = np.array([r.key[3] - r.key[1] for r in stack])
    return float(key_h.max()) <= cfg.key_short_size_ratio * max(float(key_h.min()), 1.0)


def _find_ink_text(
    raster: FigureRaster, roi: _Roi, panel: Panel, tokens: Sequence[TextToken], legend: list[_LegendEntry], cfg: RasterSeriesConfig
) -> tuple[int, list[_LegendEntry], Optional[BBox], np.ndarray]:
    """Mask text rows found from ink alone, and the legend keys beside stacked rows.

    Returns the number of rows masked, legend entries with readable text, the box of all keyed stacks (figure
    pixels) and the mask of the key symbols (ROI pixels). The keys are left in the ink: they are examples of the
    plotted symbols and help symbol detection; symbols found on them are removed afterwards (:func:`_drop_key_symbols`).
    """
    no_keys = np.zeros(roi.shape, dtype=bool)
    labels, count = ndi.label(roi.ink, structure=_EIGHT)
    if count == 0:
        return 0, [], None, no_keys
    table = _component_table(labels, count)
    rows = _glyph_rows(labels, table, raster.dpi, cfg)
    if not rows:
        return 0, [], None, no_keys
    stacks = _legend_stacks(rows, labels, table, cfg)
    known = [(e.key_bbox[0] - roi.u0, e.key_bbox[1] - roi.v0, e.key_bbox[2] - roi.u0, e.key_bbox[3] - roi.v0) for e in legend]
    drop = np.zeros(count + 1, dtype=bool)
    for row in rows:
        if not row.weak:
            drop[row.members] = True
            drop[row.word_members] = True  # a word found beside a text row is text as well
    entries: list[_LegendEntry] = []
    stack_box: Optional[BBox] = None
    keys = np.zeros(count + 1, dtype=bool)
    for stack in stacks:
        for row in stack:
            drop[row.members] = True
            keys[row.key_members] = True
            for b in (row.box, row.key):
                fb = (b[0] + roi.u0, b[1] + roi.v0, b[2] + roi.u0, b[3] + roi.v0)
                stack_box = fb if stack_box is None else (min(stack_box[0], fb[0]), min(stack_box[1], fb[1]), max(stack_box[2], fb[2]), max(stack_box[3], fb[3]))
            key = row.key
            if any(min(key[2], k[2]) > max(key[0], k[0]) and min(key[3], k[3]) > max(key[1], k[1]) for k in known):
                continue  # already read from OCR
            fig_key = (key[0] + roi.u0, key[1] + roi.v0, key[2] + roi.u0, key[3] + roi.v0)
            box = (row.box[0] + roi.u0, row.box[1] + roi.v0, row.box[2] + roi.u0, row.box[3] + roi.v0)
            pad = 0.3 * row.height
            words = [
                t for t in sorted(tokens, key=lambda t: t.bbox[0])
                if t.rotation == 0
                and box[0] - pad <= (t.bbox[0] + t.bbox[2]) / 2.0 <= box[2] + pad
                and box[1] - pad <= (t.bbox[1] + t.bbox[3]) / 2.0 <= box[3] + pad
                and not (fig_key[0] - pad <= (t.bbox[0] + t.bbox[2]) / 2.0 <= fig_key[2] + pad)
            ]
            text = " ".join(t.text for t in words).strip(_LABEL_JUNK)
            if sum(ch.isalnum() for ch in text) < 2:
                continue  # the key is masked, but an entry without readable text labels nothing
            rgb, style, shape, filled = _describe_key(raster, fig_key, raster.dpi, cfg)
            if key[2] - key[0] <= 1.5 * (key[3] - key[1]):
                # a compact key is a symbol with no line sample, however small it is drawn: classify its own outline
                style = None
                mains = [m for m in row.key_members if (table[m - 1, 3] - table[m - 1, 2]) * (table[m - 1, 1] - table[m - 1, 0]) >= 0.5 * (key[2] - key[0]) * (key[3] - key[1])]
                if len(mains) == 1:
                    m = mains[0]
                    crop = labels[int(table[m - 1, 0]) : int(table[m - 1, 1]), int(table[m - 1, 2]) : int(table[m - 1, 3])] == m
                    solid = ndi.binary_fill_holes(crop)
                    name, trusted, _ = _classify_shape(solid, cfg)
                    shape = name if trusted else "other"
                    filled = float(crop.sum()) >= 0.8 * float(solid.sum())
                else:
                    shape = "other"
            entries.append(_LegendEntry(text, box, fig_key, rgb, style, shape, filled))
    # a component that reaches well beyond its row is a curve passing by, not a glyph
    for k in np.flatnonzero(drop[1:]) + 1:
        t, b = table[k - 1, 0], table[k - 1, 1]
        if b - t > cfg.key_max_height * cfg.glyph_max_pt * raster.dpi / 72.0:
            drop[k] = False
    drop &= ~keys
    roi.text_rows = [(r.box[0], r.box[1], r.box[2], r.box[3], r.height) for r in rows if not r.weak]
    roi.block(drop[labels])
    return len(rows), entries, stack_box, keys[labels]


def _drop_key_symbols(found: dict[str, _LayerMarkers], layers: Sequence[_LayerMarkers], keys: np.ndarray, roi: _Roi) -> int:
    """Remove symbols that sit on legend keys, then remove the key ink itself; return the symbols removed."""
    if not keys.any():
        return 0
    removed = 0
    solid = ndi.binary_fill_holes(keys)  # the centre of a hollow key symbol is inside it
    for lm in found.values():
        kept = []
        for m in lm.markers:
            r, c = int(round(m.v)), int(round(m.u))
            if 0 <= r < keys.shape[0] and 0 <= c < keys.shape[1] and solid[max(r - 1, 0) : r + 2, max(c - 1, 0) : c + 2].any():
                removed += 1
            else:
                kept.append(m)
        lm.markers = kept
    for layer in layers:
        layer.mask &= ~keys
    roi.block(keys)
    return removed


def _segments(flags: np.ndarray, axis: int, stroke: float, cfg: RasterSeriesConfig) -> list[tuple[float, int, int]]:
    """Thin straight segments as (cross position, start, stop)."""
    labels, count = ndi.label(flags, structure=_EIGHT)
    out: list[tuple[float, int, int]] = []
    limit = cfg.box_max_line_stroke * stroke + 1
    for obj in ndi.find_objects(labels):
        cross, along = (obj[0], obj[1]) if axis == 1 else (obj[1], obj[0])
        if cross.stop - cross.start <= limit:
            out.append(((cross.start + cross.stop - 1) / 2.0, along.start, along.stop))
    return out


def _side_covered(
    segments: list[tuple[float, int, int]], x: float, y_top: float, y_bot: float, tol: float, cfg: RasterSeriesConfig
) -> bool:
    """Whether vertical pieces near column ``x`` cover enough of a box side."""
    covered = np.zeros(max(int(y_bot - y_top) + 1, 1), dtype=bool)
    for position, start, stop in segments:
        if abs(position - x) <= tol:
            covered[max(int(start - y_top), 0) : max(int(stop - y_top), 0)] = True
    return float(covered.mean()) >= cfg.box_side_cover


def _remove_boxes(roi: _Roi, cfg: RasterSeriesConfig) -> int:
    """Remove closed rectangles that frame text or nothing (callouts, boxed legends, tables)."""
    ink = roi.ink
    height, width = roi.shape
    if not ink.any():
        return 0
    stroke = _stroke_width(ink)
    side = int(max(cfg.box_min_side_frac * min(height, width), cfg.box_min_side_stroke * stroke))
    side_v = int(max(cfg.box_min_vside_frac * min(height, width), cfg.box_min_vside_stroke * stroke))
    horizontal = _segments(_run_lengths(ink, 1) >= side, 1, stroke, cfg)
    vertical = _segments(_run_lengths(ink, 0) >= side_v, 0, stroke, cfg)
    tol = cfg.box_corner_tol_stroke * stroke + cfg.box_corner_tol_frac * min(height, width) + 1
    found = 0
    labels, _ = ndi.label(ink, structure=_EIGHT)
    for i, (y_top, a0, a1) in enumerate(horizontal):
        for y_bot, b0, b1 in horizontal[i + 1:]:
            if y_bot - y_top < side_v or abs(a0 - b0) > tol or abs(a1 - b1) > tol:
                continue
            x_left = min(a0, b0)
            x_right = max(a1, b1) - 1
            if not (_side_covered(vertical, x_left, y_top, y_bot, tol, cfg) and _side_covered(vertical, x_right, y_top, y_bot, tol, cfg)):
                continue
            r0, r1 = _clip_band(y_top - tol, y_bot + tol, height)
            c0, c1 = _clip_band(x_left - tol, x_right + tol, width)
            inner = labels[r0:r1, c0:c1]
            ids = np.unique(inner[inner > 0])
            touches_outside = np.zeros(1 + int(labels.max()), dtype=bool)
            outside = labels.copy()
            outside[r0:r1, c0:c1] = 0
            touches_outside[np.unique(outside)] = True
            drop = np.zeros(touches_outside.shape, dtype=bool)
            drop[ids] = ~touches_outside[ids]
            mask = drop[labels]
            frame = np.zeros(roi.shape, dtype=bool)
            frame[int(round(y_top - tol)) : int(round(y_top + tol)) + 1, c0:c1] = True
            frame[int(round(y_bot - tol)) : int(round(y_bot + tol)) + 1, c0:c1] = True
            frame[r0:r1, int(round(x_left - tol)) : int(round(x_left + tol)) + 1] = True
            frame[r0:r1, int(round(x_right - tol)) : int(round(x_right + tol)) + 1] = True
            roi.block(mask | (frame & ink))
            found += 1
    return found


# --- Colour separation --------------------------------------------------------------


def _chromaticity(absorb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Chroma radius and hue (radians) of absorption vectors, around the neutral point."""
    total = absorb.sum(axis=-1)
    total = np.where(total > 1e-6, total, 1.0)
    c = absorb / total[..., None]
    q1 = (c[..., 0] - c[..., 1]) / math.sqrt(2.0)
    q2 = (2.0 * c[..., 2] - c[..., 0] - c[..., 1]) / math.sqrt(6.0)
    return np.hypot(q1, q2), np.arctan2(q2, q1)


def _hue_clusters(rho: np.ndarray, theta: np.ndarray, weight: np.ndarray, cfg: RasterSeriesConfig) -> list[tuple[float, float]]:
    """Dominant (rho, theta) colours, peak by peak on a circular hue histogram."""
    bins = 72
    hist, _ = np.histogram(theta, bins=bins, range=(-math.pi, math.pi), weights=weight)
    smooth = ndi.uniform_filter1d(hist, size=3, mode="wrap")
    total = float(smooth.sum())
    centres = (np.arange(bins) + 0.5) * (2.0 * math.pi / bins) - math.pi
    sep_bins = max(int(round(cfg.hue_separation_deg / 5.0)), 1)
    peaks: list[int] = []
    for i in np.argsort(-smooth, kind="stable"):
        if smooth[i] < cfg.colour_min_mass * total / 3.0:
            break
        if all(min((i - p) % bins, (p - i) % bins) > sep_bins for p in peaks):
            peaks.append(int(i))
    clusters: list[tuple[float, float]] = []
    for p in peaks:
        delta = np.abs(np.angle(np.exp(1j * (theta - centres[p]))))
        near = delta <= math.radians(cfg.hue_separation_deg)
        if weight[near].sum() < cfg.colour_min_mass * weight.sum():
            continue
        hue = float(np.angle(np.average(np.exp(1j * theta[near]), weights=weight[near])))
        clusters.extend((r, hue) for r in _chroma_modes(rho[near], weight[near], cfg))
    return clusters


def _chroma_modes(rho: np.ndarray, weight: np.ndarray, cfg: RasterSeriesConfig) -> list[float]:
    """One chroma level, or two when a hue holds clearly different saturations."""
    hist, edges = np.histogram(rho, bins=np.arange(0.0, 1.0001, 0.03), weights=weight)
    if hist.sum() <= 0:
        return [float(np.median(rho))]
    smooth = ndi.uniform_filter1d(hist, size=3, mode="nearest")
    centres = (edges[:-1] + edges[1:]) / 2.0
    main = int(np.argmax(smooth))
    level = float(np.average(rho, weights=weight))
    candidates = [i for i in range(len(smooth)) if smooth[i] >= 0.35 * smooth[main] and i != main]
    for i in sorted(candidates, key=lambda k: -smooth[k]):
        low, high = min(i, main), max(i, main)
        distinct = centres[high] / max(centres[low], 1e-3) >= cfg.chroma_split_ratio
        if distinct and smooth[low : high + 1].min() <= 0.6 * min(smooth[i], smooth[main]):
            return [float(centres[low]), float(centres[high])]
    return [level]


def _separate_colours(roi: _Roi, cfg: RasterSeriesConfig) -> list[_Layer]:
    """Assign ink pixels to colour layers; layer 0 is black and grey."""
    mask = roi.ink
    if not mask.any():
        return []
    blur = (cfg.colour_blur_px, cfg.colour_blur_px, 0)
    smooth = ndi.gaussian_filter(roi.absorb * mask[..., None], sigma=blur)
    rho, theta = _chromaticity(smooth)
    pixel_rho, pixel_theta = _chromaticity(roi.absorb)
    sharp = (roi.strength >= cfg.colour_sharp_strength) & (pixel_rho >= cfg.chroma_min)
    rho = np.where(sharp, pixel_rho, rho)
    theta = np.where(sharp, pixel_theta, theta)
    wide = ndi.gaussian_filter(roi.absorb * mask[..., None], sigma=(cfg.colour_wide_blur_px, cfg.colour_wide_blur_px, 0))
    wide_rho, wide_theta = _chromaticity(wide)
    lightness = roi.rgb.max(axis=2) / 255.0
    desaturated = (rho < cfg.chroma_min) & (wide_rho >= cfg.colour_wide_factor * cfg.chroma_min) & (lightness >= cfg.colour_wide_min_light)
    rho = np.where(desaturated, wide_rho, rho)
    theta = np.where(desaturated, wide_theta, theta)
    seed = mask & (roi.strength >= cfg.colour_seed_strength)
    chromatic = seed & (rho >= cfg.chroma_min)
    clusters: list[tuple[float, float]] = []
    if int(chromatic.sum()) >= cfg.colour_min_px:
        clusters = _hue_clusters(rho[chromatic], theta[chromatic], roi.strength[chromatic] ** 2, cfg)
    labels = np.full(roi.shape, -1, dtype=np.int32)
    labels[seed] = 0
    if clusters:
        rho_k = np.array([c[0] for c in clusters])[:, None]
        theta_k = np.array([c[1] for c in clusters])[:, None]
        sr, st = rho[chromatic], theta[chromatic]
        dtheta = np.degrees(np.abs(np.angle(np.exp(1j * (st[None, :] - theta_k)))))
        dist = (dtheta / cfg.hue_separation_deg) ** 2 + (np.log(np.maximum(sr, 1e-3)[None, :] / rho_k) / math.log(2.0)) ** 2
        best = np.argmin(dist, axis=0)
        ok = dtheta[best, np.arange(best.size)] <= cfg.hue_assign_deg
        chosen = np.where(ok, best + 1, 0)
        labels[chromatic] = chosen
    known = labels >= 0
    if known.any():
        distance, (iv, iu) = ndi.distance_transform_edt(~known, return_indices=True)
        reach = mask & ~known & (distance <= cfg.colour_spread_px)
        labels[reach] = labels[iv[reach], iu[reach]]
    labels[mask & (labels < 0)] = 0
    labels[~mask] = -1
    layers: list[_Layer] = []
    for k in range(len(clusters) + 1):
        pixels = labels == k
        if int(pixels.sum()) < cfg.colour_min_px:
            continue
        layers.append(_make_layer(k, pixels, roi, seed))
    return layers


def _make_layer(k: int, pixels: np.ndarray, roi: _Roi, seed: np.ndarray) -> _Layer:
    """Build one colour layer with its coverage map and representative colour."""
    if k == 0:
        weight = np.clip(roi.absorb.mean(axis=2), 0.0, 1.0)
    else:
        strong = pixels & seed
        order = np.argsort(-roi.strength[strong], kind="stable")
        best = roi.absorb[strong][order[: max(order.size // 3, 1)]]
        ink = np.median(best, axis=0)
        ink = ink / max(float(ink.max()), 1e-3)
        weight = np.clip((roi.absorb @ ink) / float(ink @ ink), 0.0, 1.0)
    weight = np.where(pixels, weight, 0.0)
    core = roi.rgb[pixels & seed] if (pixels & seed).any() else roi.rgb[pixels]
    strengths = roi.strength[pixels & seed] if (pixels & seed).any() else roi.strength[pixels]
    darkest = core[strengths >= np.percentile(strengths, 70)]
    rgb = tuple(int(round(x)) for x in np.median(darkest, axis=0))
    return _Layer("neutral" if k == 0 else f"colour{k}", pixels, weight, rgb, k == 0)


# --- Markers ------------------------------------------------------------------------


def _star_mask(xx: np.ndarray, yy: np.ndarray) -> np.ndarray:
    """Five-pointed star, point up, on normalised coordinates."""
    angles = np.mod(np.arctan2(yy, xx) + math.pi / 2.0, 2.0 * math.pi)
    step = math.pi / 5.0
    index = (angles // step).astype(int)
    outer = np.mod(index, 2) == 0
    r0 = np.where(outer, 1.0, 0.4)
    r1 = np.where(outer, 0.4, 1.0)
    a0 = index * step - math.pi / 2.0
    a1 = a0 + step
    x0, y0 = r0 * np.cos(a0), r0 * np.sin(a0)
    x1, y1 = r1 * np.cos(a1), r1 * np.sin(a1)
    return ((x1 - x0) * (yy - y0) - (y1 - y0) * (xx - x0)) >= 0


def _shape_templates(h: int, w: int) -> dict[str, np.ndarray]:
    """Boolean templates of the known symbols, sized to a bounding box."""
    vv, uu = np.mgrid[0:h, 0:w]
    yy = 2.0 * (vv + 0.5) / h - 1.0
    xx = 2.0 * (uu + 0.5) / w - 1.0
    return {
        "circle": xx**2 + yy**2 <= 1.0,
        "square": np.ones((h, w), dtype=bool),
        "triangle_up": np.abs(xx) <= (yy + 1.0) / 2.0,
        "triangle_down": np.abs(xx) <= (1.0 - yy) / 2.0,
        "diamond": np.abs(xx) + np.abs(yy) <= 1.0,
        "plus": (np.abs(xx) <= 0.28) | (np.abs(yy) <= 0.28),
        "cross": np.abs(np.abs(xx) - np.abs(yy)) <= 0.38,
        "star": _star_mask(xx, yy),
    }


def _classify_shape(mask: np.ndarray, cfg: RasterSeriesConfig) -> tuple[str, bool, float]:
    """Best symbol template by intersection over union, whether it can be trusted, and the IoU."""
    h, w = mask.shape
    scores = []
    for name, template in _shape_templates(h, w).items():
        union = np.logical_or(template, mask).sum()
        scores.append((float(np.logical_and(template, mask).sum()) / max(int(union), 1), name))
    scores.sort(key=lambda s: (-s[0], s[1]))
    best, name = scores[0]
    trusted = best >= cfg.shape_conf_min and best - scores[1][0] >= cfg.shape_margin_min
    return name, trusted, best


def _marker_from_mask(mask: np.ndarray, top: int, left: int, layer: _Layer, cfg: RasterSeriesConfig) -> _Marker:
    """Measure one filled symbol given its crop."""
    rows, cols = np.nonzero(mask)
    v = float(rows.mean()) + top
    u = float(cols.mean()) + left
    h, w = mask.shape
    bbox = (top, top + h, left, left + w)
    area = float(mask.sum())
    shape, trusted, iou = _classify_shape(mask, cfg)
    if shape == "triangle_up":
        v -= h / 6.0
    elif shape == "triangle_down":
        v += h / 6.0
    edt = ndi.distance_transform_edt(mask)
    inner = edt > 0.45 * float(edt.max())
    weight = layer.weight[top : top + h, left : left + w]
    rim = float(np.percentile(weight[mask], 90)) if mask.any() else 0.0
    interior = float(np.mean(weight[inner])) if inner.any() else rim
    filled = interior >= cfg.hollow_inner_ratio * max(rim, 1e-3)
    return _Marker(
        u=u, v=v, diameter=math.sqrt(4.0 * area / math.pi), bbox=bbox, mask=mask, layer=layer.key,
        shape=shape, shape_trusted=trusted, shape_iou=iou, filled=filled,
    )


# --- Symbol outlines --------------------------------------------------------------------
#
# A symbol is measured along rays from its centre. A line leaving the symbol shows up as a few
# rays that run on far beyond the rest, and an opening over the ray angle removes exactly those,
# while the corners of triangles and diamonds, which span many rays, survive. Templates pass
# through the same opening, so the comparison stays fair whatever the symbol size and line width.
# The outline is taken at half the darkness of the symbol, which blur leaves in place.


_SYMBOL_POLYGONS: dict[str, tuple[tuple[float, float], ...]] = {
    "square": ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)),
    "diamond": ((0.0, -1.0), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)),
    "triangle_up": ((0.0, -1.0), (1.0, 1.0), (-1.0, 1.0)),
    "triangle_down": ((0.0, 1.0), (-1.0, -1.0), (1.0, -1.0)),
    "plus": (
        (-0.28, -1.0), (0.28, -1.0), (0.28, -0.28), (1.0, -0.28), (1.0, 0.28), (0.28, 0.28),
        (0.28, 1.0), (-0.28, 1.0), (-0.28, 0.28), (-1.0, 0.28), (-1.0, -0.28), (-0.28, -0.28),
    ),
    "star": tuple(
        (
            (1.0 if i % 2 == 0 else 0.4) * math.cos(math.radians(-90.0 + 36.0 * i)),
            (1.0 if i % 2 == 0 else 0.4) * math.sin(math.radians(-90.0 + 36.0 * i)),
        )
        for i in range(10)
    ),
}
_SYMBOL_POLYGONS["cross"] = tuple(
    ((x - y) / (2.0 * 0.86), (x + y) / (2.0 * 0.86)) for x, y in _SYMBOL_POLYGONS["plus"]
)
_LINE_SYMBOLS = ("circle", "square", "diamond", "triangle_up", "triangle_down")
_ALL_SYMBOLS = (*_LINE_SYMBOLS, "plus", "cross", "star")


def _polygon_centroid(vertices: np.ndarray) -> np.ndarray:
    """Area centroid of a simple polygon."""
    x, y = vertices[:, 0], vertices[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y1 - x1 * y
    area = float(cross.sum()) / 2.0
    return np.array([float(((x + x1) * cross).sum()) / (6.0 * area), float(((y + y1) * cross).sum()) / (6.0 * area)])


def _polygon_signature(vertices: np.ndarray, rays: int) -> np.ndarray:
    """Distance from the origin to the outline of a polygon, per ray angle (v increases downward)."""
    angles = np.arange(rays) * 2.0 * math.pi / rays
    dirs = np.column_stack((np.cos(angles), np.sin(angles)))
    n = vertices.shape[0]
    out = np.zeros(rays)
    for ray in range(rays):
        dx, dy = float(dirs[ray, 0]), float(dirs[ray, 1])
        best = 0.0
        for i in range(n):
            ax, ay = vertices[i]
            bx, by = vertices[(i + 1) % n]
            ex, ey = bx - ax, by - ay
            den = dx * ey - dy * ex
            if abs(den) < 1e-12:
                continue
            t = (ax * ey - ay * ex) / den
            s = (ax * dy - ay * dx) / den
            if t >= 0.0 and -1e-9 <= s <= 1.0 + 1e-9:
                best = max(best, float(t))
        out[ray] = best
    return out


@functools.lru_cache(maxsize=None)
def _template_signature(name: str, rays: int) -> np.ndarray:
    """Outline of a unit template (half extent 1) as seen from its centroid; a cached, read-only array."""
    if name == "circle":
        out = np.ones(rays)
    else:
        vertices = np.array(_SYMBOL_POLYGONS[name], dtype=float)
        out = _polygon_signature(vertices - _polygon_centroid(vertices), rays)
    out.setflags(write=False)
    return out


@functools.lru_cache(maxsize=None)
def _blurred_signature(name: str, rays: int, blur: float) -> np.ndarray:
    """Outline, at half height, of a unit template blurred by a Gaussian of ``blur`` half extents; a cached, read-only array.

    Blur rounds the corners of a symbol, so that a small triangle starts to look like a circle.
    Comparing against equally rounded templates keeps the shapes apart.
    """
    if blur <= 0.0:
        return _template_signature(name, rays)
    grid = 512
    span = 2.2
    step = 2.0 * span / grid
    vv, uu = np.mgrid[0:grid, 0:grid]
    x = (uu + 0.5) * step - span
    y = (vv + 0.5) * step - span
    if name == "circle":
        mask = x**2 + y**2 <= 1.0
        centre = np.zeros(2)
    else:
        vertices = np.array(_SYMBOL_POLYGONS[name], dtype=float)
        centre = _polygon_centroid(vertices)
        vertices = vertices - centre
        mask = _polygon_mask(vertices, x, y)
    smooth = ndi.gaussian_filter(mask.astype(float), blur / step)
    outline, _ = _ray_outline(smooth >= 0.5, (grid - 1) / 2.0, (grid - 1) / 2.0, 4.0 * grid / (2.0 * span), 1.5, 0.0, rays)
    out = outline * step
    out.setflags(write=False)
    return out


def _polygon_mask(vertices: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Pixels inside a simple polygon, by the crossing number."""
    inside = np.zeros(x.shape, dtype=bool)
    n = vertices.shape[0]
    for i in range(n):
        xa, ya = vertices[i]
        xb, yb = vertices[(i + 1) % n]
        if ya == yb:
            continue
        crosses = ((y >= min(ya, yb)) & (y < max(ya, yb))) & (x < xa + (y - ya) * (xb - xa) / (yb - ya))
        inside ^= crosses
    return inside


def _circular_close(signal: np.ndarray, window: int) -> np.ndarray:
    return signal if window <= 1 else ndi.grey_closing(signal, size=window, mode="wrap")


def _ray_outline(
    mask: np.ndarray, cu: float, cv: float, rmax: float, gap_px: float, hole_px: float, rays: int, occluder: Optional[np.ndarray] = None
) -> tuple[np.ndarray, np.ndarray]:
    """Distance from a centre to the outer edge of the ink along each ray, and which rays end against an occluder.

    Gaps nearer than ``hole_px`` are ignored (the inside of a hollow symbol). A ray that ends where
    ink of another colour begins has not seen the symbol's edge.
    """
    step = 0.5
    radii = np.arange(0.0, rmax + step, step)
    angles = np.arange(rays) * 2.0 * math.pi / rays
    cols = np.rint(cu + np.outer(np.cos(angles), radii)).astype(int)
    rows = np.rint(cv + np.outer(np.sin(angles), radii)).astype(int)
    height, width = mask.shape
    inside = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
    on = np.zeros(rows.shape, dtype=bool)
    on[inside] = mask[rows[inside], cols[inside]]
    gap = max(int(round(gap_px / step)), 1)
    hole = int(hole_px / step)
    out = np.zeros(rays)
    ends = np.zeros(rays, dtype=int)
    for ray in range(rays):
        hits = np.flatnonzero(on[ray])
        if hits.size == 0:
            ends[ray] = -1
            continue
        last = int(hits[0])
        for k in hits[1:]:
            k = int(k)
            if k - last > gap and last >= hole:
                break
            last = k
        out[ray] = radii[last]
        ends[ray] = last
    occluded = np.zeros(rays, dtype=bool)
    if occluder is not None:
        probe = max(int(round(3.0 / step)), 1)
        for ray in range(rays):
            start = ends[ray] + 1 if ends[ray] >= 0 else 0
            stop = min(start + probe, radii.size)
            if start >= stop:
                continue
            r, c = rows[ray, start:stop], cols[ray, start:stop]
            good = (r >= 0) & (r < height) & (c >= 0) & (c < width)
            occluded[ray] = bool(occluder[r[good], c[good]].any())
    return out, occluded


def _outline_centroid(rho: np.ndarray, cu: float, cv: float) -> tuple[float, float]:
    """Centroid of the star-shaped polygon given by a ray outline around (cu, cv)."""
    angles = np.arange(rho.size) * 2.0 * math.pi / rho.size
    x, y = rho * np.cos(angles), rho * np.sin(angles)
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y1 - x1 * y
    area = float(cross.sum()) / 2.0
    if abs(area) < 1e-9:
        return cu, cv
    return cu + float(((x + x1) * cross).sum()) / (6.0 * area), cv + float(((y + y1) * cross).sum()) / (6.0 * area)


def _outline_area(rho: np.ndarray) -> float:
    """Area of a star-shaped polygon given by a ray outline."""
    return float(0.5 * np.sum(rho**2) * (2.0 * math.pi / rho.size))


def _stub_rays(rho: np.ndarray, stroke: float, cfg: RasterSeriesConfig) -> np.ndarray:
    """Rays that run along a line leaving the symbol, with the narrow tent of their flanks.

    Such a ray runs on far past the symbol. Corners of squares, diamonds and triangles are much
    lower and wider, so they stay in the comparison.
    """
    radius = max(float(np.median(rho)), 1.0)
    spikes = rho >= cfg.symbol_stub_reach * radius
    if not spikes.any():
        return spikes
    flank_deg = math.degrees(math.atan(cfg.symbol_stub_stroke * stroke / (2.0 * radius)))
    width = max(int(math.ceil(flank_deg * rho.size / 360.0)), 1)
    return ndi.maximum_filter1d(spikes.astype(np.uint8), size=2 * width + 1, mode="wrap").astype(bool)


def _fit_template(
    rho: np.ndarray, valid: np.ndarray, name: str, rays: int, cos_t: np.ndarray, sin_t: np.ndarray, clip_share: float, blurs: Sequence[float] = (0.0,)
) -> tuple[float, float, float, float, float]:
    """Scale and centre shift of a template fitted to an outline: distance, scale, du, dv.

    To first order, moving the template centre by (du, dv) adds du*cos + dv*sin to the outline,
    so the fit is linear; rays along lines are left out of it. Rays reaching further than the
    template count only up to a fixed cost, so that a short whisker (an error bar, a cap) does
    not distort the fit but still costs a wrong template more than a right one.
    """
    observed = rho[valid]
    if int(valid.sum()) < 12:
        return 1.0, float(rho.mean() / max(float(_template_signature(name, rays).mean()), 1e-6)), 0.0, 0.0, 0.0
    mean_rho = max(float(np.mean(observed)), 1e-6)
    limit = clip_share * mean_rho
    best = (math.inf, 1.0, 0.0, 0.0, 0.0)
    for blur in blurs:
        template = _blurred_signature(name, rays, blur)
        design = np.column_stack((template[valid], cos_t[valid], sin_t[valid]))
        inliers = np.ones(observed.size, dtype=bool)
        coef = np.zeros(3)
        for _ in range(4):
            coef, _, _, _ = np.linalg.lstsq(design[inliers], observed[inliers], rcond=None)
            residual = observed - design @ coef
            new_inliers = residual <= limit
            if int(new_inliers.sum()) < 12 or np.array_equal(new_inliers, inliers):
                break
            inliers = new_inliers
        residual = observed - design @ coef
        cost = float(np.sqrt(np.mean(np.minimum(residual, limit) ** 2))) / mean_rho
        if cost < best[0]:
            best = (cost, float(coef[0]), float(coef[1]), float(coef[2]), blur)
    return best


def _outline_mask(rho: np.ndarray, cu: float, cv: float, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pixels inside a ray outline, their distance from the centre, and the outline radius interpolated at every pixel."""
    vv, uu = np.mgrid[0 : shape[0], 0 : shape[1]]
    du, dv = uu - cu, vv - cv
    radius = np.hypot(du, dv)
    angle = np.mod(np.arctan2(dv, du), 2.0 * math.pi) * rho.size / (2.0 * math.pi)
    low = np.floor(angle).astype(int) % rho.size
    high = (low + 1) % rho.size
    frac = angle - np.floor(angle)
    boundary = rho[low] * (1.0 - frac) + rho[high] * frac
    return radius <= boundary + 0.5, radius, boundary


def _edge_blur(weight: np.ndarray, cu: float, cv: float, rho: np.ndarray, valid: np.ndarray, plateau: float, rays: int) -> float:
    """Gaussian blur of the symbol edge in pixels, from the width of the darkness step along clean rays."""
    usable = np.flatnonzero(valid & (rho >= 2.0))
    if usable.size == 0:
        return 0.0
    angles = usable * 2.0 * math.pi / rays
    offsets = np.arange(-3.0, 3.01, 0.25)
    radii = rho[usable][:, None] + offsets[None, :]
    rows = cv + radii * np.sin(angles)[:, None]
    cols = cu + radii * np.cos(angles)[:, None]
    values = ndi.map_coordinates(weight, [rows.ravel(), cols.ravel()], order=1, mode="nearest").reshape(rows.shape) / max(plateau, 1e-6)
    widths: list[float] = []
    for profile in values:
        hi = int(np.argmax(profile < 0.75))
        lo = int(np.argmax(profile < 0.25))
        if profile[0] > 0.75 and profile[-1] < 0.25 and lo > hi:
            widths.append((offsets[lo] - offsets[hi]) / 1.35)  # the 75-25 % width of a blurred step is 1.35 sigma
    if not widths:
        return 0.0
    return max(float(np.median(widths)) - 0.5, 0.0)  # a sharp raster edge is still one pixel wide


def _fit_symbol(layer: _Layer, others: np.ndarray, item: tuple[int, int, np.ndarray], stroke: float, attached: bool, cfg: RasterSeriesConfig) -> Optional[_Marker]:
    """Measure one candidate symbol: outline, shape, centre, size, fill and darkness."""
    top, left, crop = item
    rows, cols = np.nonzero(crop)
    if rows.size == 0:
        return None
    cv = float(rows.mean()) + top
    cu = float(cols.mean()) + left
    r0 = math.sqrt(float(crop.sum()) / math.pi)
    height, width = layer.mask.shape
    half = int(math.ceil(cfg.symbol_window * r0 + 3.0))
    t0, t1 = max(int(cv) - half, 0), min(int(cv) + half + 1, height)
    l0, l1 = max(int(cu) - half, 0), min(int(cu) + half + 1, width)
    weight = layer.weight[t0:t1, l0:l1]
    crop_weight = layer.weight[top : top + crop.shape[0], left : left + crop.shape[1]]
    values = crop_weight[crop & (crop_weight > 0.0)]
    if values.size == 0:
        return None
    plateau = float(np.percentile(values, 80.0))
    band = (weight >= cfg.symbol_band_low * plateau) & (weight <= cfg.symbol_band_high * plateau + cfg.symbol_band_add)
    occluder = others[t0:t1, l0:l1]
    gap = max(cfg.symbol_gap_frac * r0, cfg.symbol_gap_min_px)
    hole = cfg.symbol_hole_frac * r0
    rmax = cfg.symbol_ray_max * r0 + 3.0
    cu_local, cv_local = cu - l0, cv - t0
    rays = cfg.symbol_rays
    angles = np.arange(rays) * 2.0 * math.pi / rays
    cos_t, sin_t = np.cos(angles), np.sin(angles)
    names = _LINE_SYMBOLS if attached else _ALL_SYMBOLS
    distances: dict[str, float] = {}
    scales: dict[str, float] = {}
    shifts: dict[str, tuple[float, float]] = {}
    blurred: dict[str, float] = {}
    rho = np.zeros(rays)
    valid = np.ones(rays, dtype=bool)
    best = names[0]
    for step in range(max(cfg.symbol_centre_steps, 1)):
        rho, hit_occluder = _ray_outline(band, cu_local, cv_local, rmax, gap, hole, rays, occluder)
        rho = _circular_close(rho, 3)
        valid = ~_stub_rays(rho, stroke, cfg) & ~hit_occluder
        sigma = _edge_blur(weight, cu_local, cv_local, rho, valid, plateau, rays)
        blur_share = sigma / max(float(np.median(rho)), 1.0)
        snapped = min(cfg.symbol_blurs, key=lambda b: abs(b - blur_share))
        for name in names:
            distances[name], scales[name], du, dv, blurred[name] = _fit_template(rho, valid, name, rays, cos_t, sin_t, cfg.symbol_whisker_cost, (snapped,))
            shifts[name] = (du, dv)
        best = min(names, key=lambda n: (distances[n], n))
        du, dv = shifts[best]
        if step + 1 < max(cfg.symbol_centre_steps, 1) and math.hypot(du, dv) >= 0.3:
            # A fit that moves the centre far is a poor fit; move only part of the way.
            limit = cfg.symbol_shift_max * max(float(np.median(rho)), 1.0)
            factor = min(limit / math.hypot(du, dv), 1.0)
            cu_local += factor * du
            cv_local += factor * dv
        else:
            cu_local += du
            cv_local += dv
            break
    ranked = sorted(names, key=lambda n: (distances[n], n))
    best = ranked[0]
    if scales[best] <= 0.5:
        return None
    lead = distances[ranked[1]] - distances[best]
    trusted = (distances[best] <= cfg.shape_sig_max and lead >= cfg.shape_sig_margin) or (distances[best] <= cfg.shape_sig_loose and lead >= cfg.shape_sig_lead)
    fitted = _blurred_signature(best, rays, blurred[best]) * scales[best]
    clean = fitted if trusted else np.where(valid, rho, fitted)
    poly, radius, boundary = _outline_mask(clean, cu_local, cv_local, weight.shape)
    if not poly.any():
        return None
    p_rows, p_cols = np.nonzero(poly)
    r0_i, r1_i, c0_i, c1_i = int(p_rows.min()), int(p_rows.max()) + 1, int(p_cols.min()), int(p_cols.max()) + 1
    inner = radius <= 0.45 * boundary
    rim = float(np.percentile(weight[poly], 90.0))
    interior = float(np.median(weight[inner])) if inner.any() else rim
    filled = interior >= cfg.hollow_inner_ratio * max(rim, 1e-3)
    u = cu_local + l0
    v = cv_local + t0
    if best == "triangle_up":
        v -= scales[best] / 3.0  # the template centroid lies a third of the half height below the centre of its box
    elif best == "triangle_down":
        v += scales[best] / 3.0
    return _Marker(
        u=u, v=v, diameter=math.sqrt(4.0 * _outline_area(clean) / math.pi),
        bbox=(t0 + r0_i, t0 + r1_i, l0 + c0_i, l0 + c1_i), mask=poly[r0_i:r1_i, c0_i:c1_i], layer=layer.key,
        shape=best, shape_trusted=trusted, shape_iou=max(0.0, 1.0 - distances[best] / cfg.shape_sig_scale), filled=filled,
        scale=scales[best], level=interior if filled else rim, outline=clean, scores=distances,
        window=(t0, l0, band.copy(), occluder.copy(), valid.copy()), blur=blurred.get(best, 0.0),
    )


def _ridge_width(mask: np.ndarray) -> float:
    """Width of the common lines in a mask, read on the ridge of its distance map, independent of line direction.

    Ridges one or two pixels wide are slivers (anti-aliasing, JPEG noise) unless nothing thicker
    exists. The result is the upper end of the main population of widths, because the opening that
    removes lines must remove the thickest of them; symbols contribute only a thin tail of ridge widths.
    """
    if not mask.any():
        return 1.0
    edt = ndi.distance_transform_edt(mask)
    ridge = mask & (edt >= ndi.maximum_filter(edt, size=3))
    widths = np.rint(2.0 * edt[ridge] - 1.0).astype(int)
    widths = widths[widths >= 1]
    if widths.size == 0:
        return 1.0
    hist = np.bincount(widths).astype(float)
    if hist.size > 3 and hist[3:].sum() >= 0.2 * hist.sum():
        hist[:3] = 0.0
    mode = int(np.argmax(hist))
    floor = 0.15 * float(hist[mode])
    top = mode
    while top + 1 < hist.size and (hist[top + 1] >= floor or (top + 2 < hist.size and hist[top + 2] >= floor)):
        top += 1
    return float(top)


def _strip_attachments(item: tuple[int, int, np.ndarray], cfg: RasterSeriesConfig) -> tuple[int, int, np.ndarray]:
    """Trim thin appendages (error bars and caps) from a blob, keeping its solid core."""
    top, left, crop = item
    if max(crop.shape) <= cfg.marker_strip_min_aspect * min(crop.shape):
        return item
    radius = cfg.marker_strip_factor * min(crop.shape)
    core = _open_disc(crop, radius)
    if not core.any():
        return item
    labels, count = ndi.label(core, structure=_EIGHT)
    if count > 1:
        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        sizes[0] = 0
        core = labels == int(np.argmax(sizes))
    if int(core.sum()) < cfg.marker_strip_keep * int(crop.sum()):
        return item
    grown = (ndi.distance_transform_edt(~core) <= 1.5) & crop
    rows, cols = np.nonzero(grown)
    return (top + int(rows.min()), left + int(cols.min()), grown[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1])


def _roundness(crop: np.ndarray) -> float:
    """Minor over major axis of a blob, from its second moments (1 for a disc, near 0 for a stick)."""
    rows, cols = np.nonzero(crop)
    if rows.size < 3:
        return 0.0
    cov = np.cov(np.vstack((rows.astype(float), cols.astype(float))))
    low, high = np.linalg.eigvalsh(cov)
    return math.sqrt(max(float(low), 0.0) / max(float(high), 1e-9))


def _candidates_from(
    mask: np.ndarray, limit_diameter: float, cfg: RasterSeriesConfig
) -> tuple[list[tuple[int, int, np.ndarray]], list[tuple[int, int, np.ndarray]]]:
    """Compact components as (top, left, crop), and larger elongated ones."""
    labels, count = ndi.label(mask, structure=_EIGHT)
    if count == 0:
        return [], []
    compact: list[tuple[int, int, np.ndarray]] = []
    long_ones: list[tuple[int, int, np.ndarray]] = []
    for index, obj in enumerate(ndi.find_objects(labels), start=1):
        h = obj[0].stop - obj[0].start
        w = obj[1].stop - obj[1].start
        crop = labels[obj] == index
        area = float(crop.sum())
        fill = area / float(h * w)
        aspect = max(h, w) / max(min(h, w), 1)
        compact_shape = aspect <= cfg.marker_max_aspect and fill >= cfg.marker_min_fill and max(h, w) <= limit_diameter
        if compact_shape and _roundness(crop) >= cfg.marker_min_roundness:
            compact.append((obj[0].start, obj[1].start, crop))
        elif max(h, w) > limit_diameter or aspect > cfg.marker_max_aspect:
            long_ones.append((obj[0].start, obj[1].start, crop))
    return compact, long_ones


def _drop_text_rows(items: list[tuple[int, int, np.ndarray]], cfg: RasterSeriesConfig) -> list[tuple[int, int, np.ndarray]]:
    """Remove blobs that sit in tight rows or columns like the letters of an upright or rotated word."""
    kept = _drop_text_runs(items, cfg, vertical=False)
    return _drop_text_runs(kept, cfg, vertical=True)


def _relative_mad(values: np.ndarray) -> float:
    """Median absolute deviation relative to the median; one odd value does not matter."""
    return float(np.median(np.abs(values - np.median(values)))) / max(float(np.median(values)), 1.0)


def _drop_text_runs(items: list[tuple[int, int, np.ndarray]], cfg: RasterSeriesConfig, vertical: bool) -> list[tuple[int, int, np.ndarray]]:
    """One pass of :func:`_drop_text_rows` along the rows, or along the columns when ``vertical``."""
    if len(items) < cfg.text_row_min:
        return items
    main, cross = (0, 1) if vertical else (1, 0)
    order = sorted(range(len(items)), key=lambda i: (items[i][main], items[i][cross]))
    tops = [items[i][cross] for i in order]
    bottoms = [items[i][cross] + items[i][2].shape[1 if vertical else 0] for i in order]
    lefts = [items[i][main] for i in order]
    rights = [items[i][main] + items[i][2].shape[0 if vertical else 1] for i in order]
    heights = [b - t for t, b in zip(tops, bottoms)]
    next_in_row: list[Optional[int]] = [None] * len(order)
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            if lefts[j] - rights[i] > cfg.text_row_gap * heights[i]:
                break
            overlap = min(bottoms[i], bottoms[j]) - max(tops[i], tops[j])
            if overlap >= cfg.text_row_overlap * min(heights[i], heights[j]):
                next_in_row[i] = j
                break
    in_text = [False] * len(order)
    visited = [False] * len(order)
    for i in range(len(order)):
        if visited[i]:
            continue
        chain = [i]
        while next_in_row[chain[-1]] is not None:
            chain.append(int(next_in_row[chain[-1]]))  # type: ignore[arg-type]
        for c in chain:
            visited[c] = True
        if len(chain) >= cfg.text_row_min:
            widths = np.array([rights[c] - lefts[c] for c in chain], dtype=float)
            sizes = np.array([bottoms[c] - tops[c] for c in chain], dtype=float)
            uneven = _relative_mad(widths) >= cfg.text_row_cv or _relative_mad(sizes) >= cfg.text_row_cv
            shapes = [_classify_shape(items[order[c]][2], cfg) for c in chain]
            names = [shape[0] for shape in shapes]
            top_share = max(names.count(n) for n in set(names)) / len(names)
            trusted_share = sum(1 for shape in shapes if shape[1]) / len(shapes)
            symbol_like = top_share >= cfg.text_row_shape_share and trusted_share >= 0.5
            if uneven or not symbol_like:
                for c in chain:
                    in_text[c] = True
    return [items[order[i]] for i in range(len(order)) if not in_text[i]]


def _split_merged(crop: np.ndarray, top: int, left: int, radius: float, layer: _Layer, cfg: RasterSeriesConfig) -> list[_Marker]:
    """Split a blob holding several touching symbols at distance-transform peaks; empty if it cannot be split."""
    edt = ndi.distance_transform_edt(crop)
    size = max(int(round(cfg.merged_split_min_dist * radius * 2.0)) | 1, 3)
    peaks = (edt == ndi.maximum_filter(edt, size=size)) & (edt >= cfg.merged_split_peak * radius)
    labels, count = ndi.label(peaks, structure=_EIGHT)
    if count < 2:
        return []
    centres = np.array(ndi.center_of_mass(peaks, labels, index=np.arange(1, count + 1)), dtype=float)
    out: list[_Marker] = []
    distance = np.linalg.norm(np.indices(crop.shape)[None, ...].transpose(0, 2, 3, 1) - centres[:, None, None, :], axis=3)
    owner = np.argmin(distance, axis=0)
    for k in range(count):
        piece = crop & (owner == k)
        rows, cols = np.nonzero(piece)
        if rows.size == 0:
            continue
        r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
        marker = _marker_from_mask(piece[r0:r1, c0:c1], top + int(r0), left + int(c0), layer, cfg)
        marker.merged = True
        marker.u = float(centres[k, 1]) + left
        marker.v = float(centres[k, 0]) + top
        out.append(marker)
    return out


def _consensus_diameter(diameters: np.ndarray) -> float:
    """Modal symbol size on a logarithmic histogram."""
    if diameters.size == 0:
        return 0.0
    low = float(diameters.min())
    bins = np.arange(0.0, math.log(max(diameters.max() / low, 1.0001)) + 0.2, 0.15)
    hist, edges = np.histogram(np.log(diameters / low), bins=bins)
    i = int(np.argmax(hist))
    inside = (np.log(diameters / low) >= edges[max(i - 1, 0)]) & (np.log(diameters / low) <= edges[min(i + 2, edges.size - 1)])
    return float(np.median(diameters[inside]))


def _dense_runs(markers: list[_Marker], diameter: float, cfg: RasterSeriesConfig, stroke: float = 0.0) -> set[int]:
    """Indices of markers in long chains of closely spaced neighbours: Excel-style dense bands, and the dots of a dotted line."""
    n = len(markers)
    if n < cfg.dense_min_count:
        return set()
    xy = np.array([[m.u, m.v] for m in markers])

    def chains(limit: float) -> list[list[int]]:
        near = (np.linalg.norm(xy[:, None] - xy[None, :], axis=2) <= limit) & ~np.eye(n, dtype=bool)
        parent = list(range(n))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i, j in zip(*np.nonzero(near)):
            parent[find(int(i))] = find(int(j))
        members: dict[int, list[int]] = {}
        for i in range(n):
            members.setdefault(find(i), []).append(i)
        return [chain for chain in members.values() if len(chain) >= cfg.dense_min_count]

    dense = {i for chain in chains(cfg.dense_spacing * diameter) for i in chain}
    if stroke > 0.0 and diameter <= cfg.dense_dot_stroke * stroke:
        round_can_be_dot = diameter <= cfg.dense_dot_round_stroke * stroke

        def is_symbol(m: _Marker) -> bool:
            confident = m.shape_trusted and m.scores is not None and m.scores[m.shape] <= cfg.marker_confident_cost
            return confident and not (m.shape == "circle" and round_can_be_dot)

        for chain in chains(cfg.dense_dot_spacing * diameter):
            if sum(is_symbol(markers[i]) for i in chain) < cfg.dense_dot_symbol_share * len(chain):
                dense.update(chain)
    return dense


def _refit_with_known_size(marker: _Marker, specs: list[tuple[str, float, bool, float]], layer: _Layer, stroke: float, cfg: RasterSeriesConfig) -> None:
    """Fit a doubtful symbol again with the size of complete symbols of its colour, for each known shape; only its position is free.

    A symbol partly hidden by ink of another colour leaves too few reliable rays to find size
    and position at once, but its visible rim fixes the position when the size is known.
    """
    if marker.window is None or marker.outline is None:
        return
    t0, l0, band, occluder, _ = marker.window
    rays = cfg.symbol_rays
    angles = np.arange(rays) * 2.0 * math.pi / rays
    cos_t, sin_t = np.cos(angles), np.sin(angles)
    cu_local = marker.u - l0
    cv_local = marker.v - t0
    if marker.shape == "triangle_up":
        cv_local += marker.scale / 3.0
    elif marker.shape == "triangle_down":
        cv_local -= marker.scale / 3.0
    r0 = max(marker.diameter / 2.0, 2.0)
    gap = max(cfg.symbol_gap_frac * r0, cfg.symbol_gap_min_px)
    hole = cfg.symbol_hole_frac * r0
    rmax = cfg.symbol_ray_max * r0 + 3.0
    best_cost, best_name, best_scale, best_centre, best_valid = math.inf, None, 0.0, (0.0, 0.0), None
    for name, scale, _, _ in specs:
        template = _blurred_signature(name, rays, marker.blur) * scale
        cu, cv = cu_local, cv_local
        cost = math.inf
        valid = None
        for _ in range(cfg.symbol_centre_steps + 1):
            rho, hit = _ray_outline(band, cu, cv, rmax, gap, hole, rays, occluder)
            valid = ~_stub_rays(rho, stroke, cfg) & ~hit
            if int(valid.sum()) < 10:
                break
            design = np.column_stack((cos_t[valid], sin_t[valid]))
            target = rho[valid] - template[valid]
            limit = cfg.symbol_whisker_cost * scale * float(np.mean(_template_signature(name, rays)))
            inliers = np.ones(target.size, dtype=bool)
            coef = np.zeros(2)
            for _ in range(4):
                if int(inliers.sum()) < 6:
                    break
                coef, _, _, _ = np.linalg.lstsq(design[inliers], target[inliers], rcond=None)
                residual = target - design @ coef
                new_inliers = residual <= limit
                if np.array_equal(new_inliers, inliers):
                    break
                inliers = new_inliers
            residual = target - design @ coef
            cost = float(np.sqrt(np.mean(np.minimum(residual, limit) ** 2))) / max(float(np.mean(rho[valid])), 1e-6)
            cu, cv = cu + float(coef[0]), cv + float(coef[1])
            if math.hypot(float(coef[0]), float(coef[1])) < 0.3:
                break
        if cost < best_cost and valid is not None and int(valid.sum()) >= 10:
            best_cost, best_name, best_scale, best_centre, best_valid = cost, name, scale, (cu, cv), valid.copy()
    if best_name is None or best_cost > cfg.symbol_refit_max_cost:
        return
    cu, cv = best_centre
    template = _blurred_signature(best_name, rays, marker.blur) * best_scale
    poly, _, _ = _outline_mask(template, cu, cv, band.shape)
    if not poly.any():
        return
    p_rows, p_cols = np.nonzero(poly)
    r0_i, r1_i, c0_i, c1_i = int(p_rows.min()), int(p_rows.max()) + 1, int(p_cols.min()), int(p_cols.max()) + 1
    marker.u = cu + l0
    marker.v = cv + t0
    if best_name == "triangle_up":
        marker.v -= best_scale / 3.0
    elif best_name == "triangle_down":
        marker.v += best_scale / 3.0
    marker.shape = best_name
    marker.shape_trusted = best_cost <= cfg.shape_sig_max
    marker.shape_iou = max(0.0, 1.0 - best_cost / cfg.shape_sig_scale)
    marker.scale = best_scale
    marker.outline = template
    marker.diameter = math.sqrt(4.0 * _outline_area(template) / math.pi)
    marker.bbox = (t0 + r0_i, t0 + r1_i, l0 + c0_i, l0 + c1_i)
    marker.mask = poly[r0_i:r1_i, c0_i:c1_i]
    marker.occluded = True


def _credible_thin(
    thin: list[tuple[_Marker, tuple[int, int, np.ndarray]]], layer: _Layer, others: np.ndarray, stroke: float, cfg: RasterSeriesConfig
) -> list[tuple[_Marker, tuple[int, int, np.ndarray]]]:
    """Blobs hardly wider than their line count as symbols only as a coherent set: many confident outlines of one size.

    A crossing or a thick spot of a curve is hardly wider than the line too, but such blobs vary in size and rarely fit a template.
    """
    if len(thin) < cfg.marker_min_count:
        return [(fit, item) for fit, item in thin if fit.shape_trusted and fit.scores is not None and fit.scores[fit.shape] <= cfg.marker_confident_cost]
    diameters = np.array([fit.diameter for fit, _ in thin])
    spread = float(np.median(np.abs(diameters - np.median(diameters)))) / max(float(np.median(diameters)), 1.0)
    confident = [fit.shape_trusted and fit.scores is not None and fit.scores[fit.shape] <= cfg.marker_confident_cost for fit, _ in thin]
    if spread <= cfg.marker_size_cv and sum(confident) >= cfg.marker_min_count and float(np.mean(confident)) >= cfg.marker_thin_share:
        return thin
    return [entry for entry, sure in zip(thin, confident) if sure]


def _frame_sides(item: tuple[int, int, np.ndarray], frame: tuple[int, int, int, int], cfg: RasterSeriesConfig) -> list[str]:
    """Which sides of the plot frame a candidate touches."""
    top, left, crop = item
    first_row, last_row, first_col, last_col = frame
    h, w = crop.shape
    reach = cfg.frame_touch_px
    sides = []
    if top <= first_row + reach:
        sides.append("top")
    if top + h - 1 >= last_row - reach:
        sides.append("bottom")
    if left <= first_col + reach:
        sides.append("left")
    if left + w - 1 >= last_col - reach:
        sides.append("right")
    return sides


def _is_cut_by_frame(marker: _Marker, sides: Sequence[str], scale: float, cfg: RasterSeriesConfig) -> bool:
    """Whether a symbol touching the frame is visibly shorter across that side than complete symbols."""
    t, b, l, r = marker.bbox
    full = 2.0 * scale
    for side in sides:
        extent = (b - t) if side in ("top", "bottom") else (r - l)
        if extent < cfg.truncated_deficit * full:
            return True
    return False


def _shape_specs(markers: list[_Marker]) -> list[tuple[str, float, bool, float]]:
    """(shape, half extent, filled, darkness) of the shapes seen on complete symbols."""
    groups: dict[tuple[str, bool], list[_Marker]] = {}
    for m in markers:
        if m.shape_trusted and not m.truncated and not m.merged and m.scale > 0.0:
            groups.setdefault((m.shape, m.filled), []).append(m)
    return [
        (name, float(np.median([m.scale for m in items])), filled, float(np.median([m.level for m in items])))
        for (name, filled), items in sorted(groups.items())
    ]


def _truncated_marker(
    item: tuple[int, int, np.ndarray], sides: Sequence[str], layer: _Layer, others: np.ndarray,
    specs: list[tuple[str, float, bool, float]], roi: _Roi, stroke: float, cfg: RasterSeriesConfig,
) -> Optional[_Marker]:
    """A symbol cut by the frame: its centre comes from its far edge and the shape and size of complete symbols."""
    top, left, crop = item
    if not specs or not sides:
        return None
    side = sides[0]
    height, width = layer.mask.shape
    rows, cols = np.nonzero(crop)
    reach = int(math.ceil(2.5 * max(s[1] for s in specs))) + 3
    t0, t1 = max(top - reach, 0), min(top + crop.shape[0] + reach, height)
    l0, l1 = max(left - reach, 0), min(left + crop.shape[1] + reach, width)
    weight = layer.weight[t0:t1, l0:l1]
    crop_weight = layer.weight[top : top + crop.shape[0], left : left + crop.shape[1]]
    values = crop_weight[crop & (crop_weight > 0.0)]
    if values.size == 0:
        return None
    plateau = float(np.percentile(values, 80.0))
    band = (weight >= cfg.symbol_band_low * plateau) | others[t0:t1, l0:l1]
    blob = np.zeros(band.shape, dtype=bool)
    r0, c0 = top - t0, left - l0
    blob[r0 : r0 + crop.shape[0], c0 : c0 + crop.shape[1]] = crop
    near_blob = ndi.distance_transform_edt(~blob) <= 2.0
    band &= near_blob
    first_row, last_row, first_col, last_col = roi.frame
    visible = np.zeros(band.shape, dtype=bool)
    visible[max(first_row - t0, 0) : max(last_row + 1 - t0, 0), max(first_col - l0, 0) : max(last_col + 1 - l0, 0)] = True
    band &= visible
    cu = float(cols.mean()) + left - l0
    cv = float(rows.mean()) + top - t0
    rays = cfg.symbol_rays
    best_iou, best_centre, best_spec, best_mask = -1.0, (cu, cv), None, None
    for name, scale, filled, level in specs:
        outline = _template_signature(name, rays) * scale
        quarter = rays // 4
        if side == "top":
            far = float(rows.max()) + top - t0
            anchor = far - float(outline[quarter])
            offsets = [(0.0, d) for d in np.arange(-3.0, 3.01, 0.5)]
            base = (cu, anchor)
        elif side == "bottom":
            far = float(rows.min()) + top - t0
            anchor = far + float(outline[3 * quarter])
            offsets = [(0.0, d) for d in np.arange(-3.0, 3.01, 0.5)]
            base = (cu, anchor)
        elif side == "left":
            far = float(cols.max()) + left - l0
            anchor = far - float(outline[0])
            offsets = [(d, e) for d in np.arange(-3.0, 3.01, 0.5) for e in (-1.5, 0.0, 1.5)]
            base = (anchor, cv)
        else:
            far = float(cols.min()) + left - l0
            anchor = far + float(outline[2 * quarter])
            offsets = [(d, e) for d in np.arange(-3.0, 3.01, 0.5) for e in (-1.5, 0.0, 1.5)]
            base = (anchor, cv)
        for du, dv in offsets:
            mask, _, _ = _outline_mask(outline, base[0] + du, base[1] + dv, band.shape)
            shown = mask & visible
            area = int(mask.sum())
            if area == 0 or int(shown.sum()) < cfg.truncated_min_visible * area:
                continue
            union = int((shown | band).sum())
            iou = float((shown & band).sum()) / max(union, 1)
            if iou > best_iou:
                best_iou, best_centre, best_spec, best_mask = iou, (base[0] + du, base[1] + dv), (name, scale, filled, level), shown
    if best_spec is None or best_iou < cfg.truncated_min_iou or best_mask is None or not best_mask.any():
        return None
    name, scale, filled, level = best_spec
    u, v = best_centre[0] + l0, best_centre[1] + t0
    if name == "triangle_up":
        v -= scale / 3.0
    elif name == "triangle_down":
        v += scale / 3.0
    m_rows, m_cols = np.nonzero(best_mask)
    r_a, r_b, c_a, c_b = int(m_rows.min()), int(m_rows.max()) + 1, int(m_cols.min()), int(m_cols.max()) + 1
    outline = _template_signature(name, rays) * scale
    return _Marker(
        u=u, v=v, diameter=math.sqrt(4.0 * _outline_area(outline) / math.pi),
        bbox=(t0 + r_a, t0 + r_b, l0 + c_a, l0 + c_b), mask=best_mask[r_a:r_b, c_a:c_b], layer=layer.key,
        shape=name, shape_trusted=best_iou >= 0.75, shape_iou=best_iou, filled=filled, occluded=True, scale=scale, level=level, outline=outline, truncated=side,
    )


def _colour_lost(marker: _Marker, others: np.ndarray, cfg: RasterSeriesConfig) -> bool:
    """Whether a pale neutral blob is a coloured symbol that lost its chroma to JPEG: chromatic ink surrounds it."""
    t, b, l, r = marker.bbox
    pad = 3
    height, width = others.shape
    r0, r1, c0, c1 = max(t - pad, 0), min(b + pad, height), max(l - pad, 0), min(r + pad, width)
    inside = np.zeros((r1 - r0, c1 - c0), dtype=bool)
    inside[t - r0 : t - r0 + marker.mask.shape[0], l - c0 : l - c0 + marker.mask.shape[1]] = marker.mask
    ring = (ndi.distance_transform_edt(~inside) <= pad) & ~inside
    if not ring.any():
        return False
    return float(others[r0:r1, c0:c1][ring].mean()) >= cfg.marker_lost_colour_share


def _open_off_line(
    rest: np.ndarray, stroke: float, cap: float, limit: float, cfg: RasterSeriesConfig
) -> tuple[float, np.ndarray, list[tuple[int, int, np.ndarray]], list[tuple[int, int, np.ndarray]]]:
    """Open the ink so that symbols come apart from their line: radius, opened mask, compact and long blobs.

    A line's thick sections can be too small a share of its ridge for the width reading to count them, and still keep symbols
    chained through the opening. The reading stands whenever it exposes symbol-sized blobs; otherwise a slightly wider opening
    is used, but only if what it exposes is a set of alike symbol-sized blobs.
    """
    first = None
    for step in cfg.marker_open_retry_px:
        trial = min(stroke + step, cap)
        radius = 0.5 * trial + max(cfg.marker_open_margin_px, cfg.marker_open_margin_stroke * trial)
        opened = _open_disc(rest, radius)
        compact, long_blobs = _candidates_from(opened, limit, cfg) if opened.any() else ([], [])
        result = (radius, opened, compact, long_blobs)
        if first is None:
            first = result
        sizes = np.array([math.sqrt(4.0 * float(crop.sum()) / math.pi) for _, _, crop in compact])
        sizes = sizes[sizes >= cfg.marker_min_stroke * trial]
        if sizes.size >= cfg.marker_min_count and sizes.size >= cfg.marker_open_symbol_share * len(compact):
            if step == 0.0 or float(np.percentile(sizes, 20.0)) >= cfg.marker_open_retry_sizes * float(np.median(sizes)):
                return result
    return first


def _find_markers(layer: _Layer, others: np.ndarray, roi: _Roi, dpi: float, cfg: RasterSeriesConfig, symbols_expected: bool = False) -> _LayerMarkers:
    """Detect discrete symbols in one colour layer; ink of other colours crossing a symbol does not cut it."""
    mask = layer.mask
    empty = _LayerMarkers([], np.zeros(mask.shape, dtype=bool), np.zeros(mask.shape, dtype=bool))
    shorter = min(mask.shape)
    bridged = mask | (others & (ndi.distance_transform_edt(~mask) <= cfg.marker_bridge_px))
    filled = _fill_small_holes(bridged, (cfg.marker_hole_frac * shorter) ** 2, cfg.marker_hole_min_fill, cfg.marker_hole_max_aspect)
    limit = cfg.marker_max_frac * shorter
    min_d = cfg.marker_min_pt * dpi / 72.0

    standalone, _ = _candidates_from(filled, limit, cfg)
    standalone = [_strip_attachments(item, cfg) for item in _drop_text_rows(standalone, cfg)]
    occupied = np.zeros(mask.shape, dtype=bool)
    for top, left, crop in standalone:
        occupied[top : top + crop.shape[0], left : left + crop.shape[1]] |= crop

    rest = filled & ~occupied
    attached: list[tuple[int, int, np.ndarray]] = []
    elongated: list[tuple[int, int, np.ndarray]] = []
    radius = 0.0
    stroke = _ridge_width(mask)
    # What is left beside whole symbols may hold nothing but symbol bodies, whose ridges are not line widths.
    prefits = [_fit_symbol(layer, others, item, stroke, False, cfg) for item in standalone]
    whole = [f.diameter for f in prefits if f is not None and f.shape_trusted and f.diameter >= min_d]
    cap = cfg.marker_stroke_cap * float(np.median(whole)) if len(whole) >= cfg.marker_min_count else math.inf
    stroke = min(stroke, cap)
    if rest.any():
        stroke = min(_ridge_width(rest & mask), cap)
        radius, opened, compact, long_blobs = _open_off_line(rest, stroke, cap, limit, cfg)
        if opened.any():
            min_attached = cfg.marker_min_stroke * stroke
            grown = (ndi.distance_transform_edt(~opened) <= 1.5) & rest
            for top, left, crop in compact:
                diameter = math.sqrt(4.0 * float(crop.sum()) / math.pi)
                if diameter >= min_attached:
                    attached.append(_regrow(top, left, crop, grown))
            smallest = (min_attached / 2.0) ** 2 * math.pi
            for top, left, crop in long_blobs:
                if crop.sum() < smallest:
                    continue
                item = _regrow(top, left, crop, grown)
                # A symbol cut by the frame looks elongated along the frame; it is handled as a cut symbol, not as a merged run.
                (attached if _frame_sides(item, roi.frame, cfg) else elongated).append(item)
    candidates: list[tuple[_Marker, tuple[int, int, np.ndarray]]] = []
    fits = list(zip(prefits, standalone, [False] * len(standalone))) + [(_fit_symbol(layer, others, c, stroke, True, cfg), c, True) for c in attached]
    thin: list[tuple[_Marker, tuple[int, int, np.ndarray]]] = []
    for fit, item, is_attached in fits:
        if fit is None or fit.diameter < min_d:
            continue
        if is_attached and fit.diameter < cfg.marker_min_stroke_fit * stroke:
            thin.append((fit, item))  # hardly wider than the line it sits on: judged below as a set
            continue
        if is_attached and not fit.shape_trusted and _is_hump_apex(item[0], item[1], item[2], fit.diameter, rest, stroke, cfg):
            continue
        if layer.achromatic and fit.level < cfg.marker_min_darkness and (fit.level < cfg.marker_pale_level or _colour_lost(fit, others, cfg)):
            continue
        candidates.append((fit, item))
    candidates.extend(_credible_thin(thin, layer, others, stroke, cfg))
    if len(candidates) < cfg.marker_min_count:
        return empty
    away = [fit.diameter for fit, item in candidates if not _frame_sides(item, roi.frame, cfg)]
    consensus = _consensus_diameter(np.array(away if len(away) >= 2 else [fit.diameter for fit, _ in candidates]))
    scale = float(np.median([fit.scale for fit, item in candidates if not _frame_sides(item, roi.frame, cfg)] or [fit.scale for fit, _ in candidates]))
    markers: list[_Marker] = []
    touching: list[tuple[_Marker, tuple[int, int, np.ndarray], list[str]]] = []
    for fit, item in candidates:
        sides = _frame_sides(item, roi.frame, cfg)
        if sides and _is_cut_by_frame(fit, sides, scale, cfg):
            touching.append((fit, item, sides))
        elif cfg.marker_size_low * consensus <= fit.diameter <= cfg.marker_size_high * consensus:
            markers.append(fit)
        elif fit.diameter > cfg.marker_size_high * consensus:
            top, left, crop = item
            markers.extend(_split_merged(crop, top, left, consensus / 2.0, layer, cfg))
    for top, left, crop in elongated:
        if float(crop.sum()) <= cfg.marker_merged_max_area * (math.pi / 4.0) * consensus**2:
            markers.extend(_split_merged(crop, top, left, consensus / 2.0, layer, cfg))
    if not _credible_marker_set(markers, cfg, symbols_expected):
        return empty
    specs = _shape_specs(markers)
    if specs:
        limit_d = cfg.symbol_refit_size * consensus
        for marker in markers:
            if not marker.merged and marker.window is not None and (not marker.shape_trusted or marker.diameter > limit_d):
                _refit_with_known_size(marker, specs, layer, stroke, cfg)
    frame_lost = 0
    for fit, item, sides in touching:
        recovered = _truncated_marker(item, sides, layer, others, specs, roi, stroke, cfg)
        if recovered is not None:
            markers.append(recovered)
        else:
            frame_lost += 1
    for marker in markers:
        t, b, l, r = marker.bbox
        marker.occluded = marker.occluded or float((others[t:b, l:r] & marker.mask).sum()) > cfg.marker_occluded_share * float(marker.mask.sum())
    dense_idx = _dense_runs(markers, consensus, cfg, stroke)
    dense = np.zeros(mask.shape, dtype=bool)
    centres = np.zeros(mask.shape, dtype=bool)
    discrete: list[_Marker] = []
    for i, marker in enumerate(markers):
        t, b, l, r = marker.bbox
        if i in dense_idx:
            dense[t:b, l:r] |= marker.mask
        else:
            centres[t:b, l:r] |= marker.mask
            discrete.append(marker)
    footprint = (ndi.distance_transform_edt(~centres) <= radius + 1.5) & filled if centres.any() else centres
    return _LayerMarkers(discrete, footprint, dense, consensus, None, stroke, frame_lost)


def _is_hump_apex(top: int, left: int, crop: np.ndarray, diameter: float, ink: np.ndarray, stroke: float, cfg: RasterSeriesConfig) -> bool:
    """Whether a small blob is the merged top of a narrow peak: exactly two strokes leave it, close in angle."""
    if diameter >= cfg.marker_apex_check_stroke * stroke:
        return False
    pad = int(math.ceil(stroke + 3))
    r0 = max(top - pad, 0)
    c0 = max(left - pad, 0)
    r1 = min(top + crop.shape[0] + pad, ink.shape[0])
    c1 = min(left + crop.shape[1] + pad, ink.shape[1])
    window = ink[r0:r1, c0:c1]
    distance = np.full(window.shape, np.inf)
    blob = np.zeros(window.shape, dtype=bool)
    blob[top - r0 : top - r0 + crop.shape[0], left - c0 : left - c0 + crop.shape[1]] = crop
    distance = ndi.distance_transform_edt(~blob)
    ring = window & (distance >= 1.5) & (distance <= stroke + 2.5)
    labels, count = ndi.label(ring, structure=_EIGHT)
    if count != 2:
        return False
    centre = np.array(ndi.center_of_mass(blob))
    points = np.array(ndi.center_of_mass(ring, labels, index=[1, 2]))
    a, b = points[0] - centre, points[1] - centre
    cosine = float(a @ b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-9)
    return cosine >= math.cos(math.radians(cfg.marker_apex_angle_deg))


def _credible_marker_set(markers: list[_Marker], cfg: RasterSeriesConfig, symbols_expected: bool = False) -> bool:
    """Whether blobs form a symbol set: many blobs always do; fewer must share one shape, three of them trusted when very few.

    When the legend shows symbol keys, symbols are known to be plotted, and a few trusted outlines suffice.
    """
    n = len(markers)
    if n < cfg.marker_min_count:
        return False
    if symbols_expected and sum(m.shape_trusted for m in markers) >= cfg.marker_min_count:
        return True
    if sum(m.shape_trusted for m in markers) >= max(cfg.marker_min_count, cfg.marker_consensus_share * n):
        return True  # outlines fit symbol templates well; several series of one colour may use different symbols
    if n >= cfg.marker_untrusted_min:
        return float(np.mean([m.shape_iou >= cfg.marker_consensus_iou for m in markers])) >= cfg.marker_consensus_share
    diameters = np.array([m.diameter for m in markers])
    fills = np.array([float(m.mask.mean()) for m in markers])
    uniform = float(diameters.std() / diameters.mean()) <= cfg.marker_size_cv and float(fills.std() / fills.mean()) <= cfg.marker_size_cv
    if n >= cfg.marker_consensus_min and uniform:
        return True
    counts: dict[tuple[str, bool], int] = {}
    trusted: dict[tuple[str, bool], int] = {}
    for m in markers:
        key = (m.shape, m.filled)
        counts[key] = counts.get(key, 0) + 1
        trusted[key] = trusted.get(key, 0) + int(m.shape_trusted)
    key = max(sorted(counts), key=lambda k: counts[k])
    if counts[key] < cfg.marker_consensus_share * n:
        return False
    if float(np.mean([m.shape_iou for m in markers])) < cfg.marker_consensus_iou:
        return False
    return n >= cfg.marker_consensus_min or trusted[key] >= cfg.marker_min_count or counts[key] >= cfg.marker_agree_share * n


def _regrow(top: int, left: int, crop: np.ndarray, grown: np.ndarray) -> tuple[int, int, np.ndarray]:
    """Extend an opened blob by the pixels connected to it in ``grown``, restoring its outline."""
    pad = 2
    r0, c0 = max(top - pad, 0), max(left - pad, 0)
    r1 = min(top + crop.shape[0] + pad, grown.shape[0])
    c1 = min(left + crop.shape[1] + pad, grown.shape[1])
    piece = grown[r0:r1, c0:c1]
    seeds = np.zeros(piece.shape, dtype=bool)
    seeds[top - r0 : top - r0 + crop.shape[0], left - c0 : left - c0 + crop.shape[1]] = crop
    labels, _ = ndi.label(piece, structure=_EIGHT)
    piece = np.isin(labels, np.unique(labels[seeds & (labels > 0)]))
    rows, cols = np.nonzero(piece)
    return (r0 + int(rows.min()), c0 + int(cols.min()), piece[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1])


# --- Error bars ---------------------------------------------------------------------


def _run_width_at(column: np.ndarray, seed: int) -> int:
    """Width of the ink run through position ``seed`` of a 1-D row, or 0."""
    if not column[seed]:
        return 0
    left = seed
    while left > 0 and column[left - 1]:
        left -= 1
    right = seed
    while right < column.size - 1 and column[right + 1]:
        right += 1
    return right - left + 1


def _wide_extent(ink: np.ndarray, centre: int, start: int, direction: int, limit: int, cfg: RasterSeriesConfig) -> int:
    """How many rows from ``start`` the ink through column ``centre`` continues (gaps up to ``bar_gap_px`` bridged)."""
    rows = ink.shape[0]
    extent = 0
    gap = 0
    row = start
    near = range(max(centre - 1, 0), min(centre + 2, ink.shape[1]))
    while 0 <= row < rows and extent + gap <= limit:
        if any(ink[row, c] for c in near):
            extent += gap + 1
            gap = 0
        else:
            gap += 1
            if gap > cfg.bar_gap_px:
                break
        row += direction
    return extent


def _follow_bar(
    ink: np.ndarray, centre: int, start: int, direction: int, limit: int, cfg: RasterSeriesConfig, max_width: float = math.inf,
    cap_rows: int = 0,
) -> tuple[int, bool, int]:
    """Walk along rows from ``start`` on a thin stroke centred on column ``centre``.

    Returns its length, whether it ends in a cap, and the extent of ink that is too wide to be a bar. When the first
    ink met is wider than ``max_width`` it is not a bar stroke but more of a symbol (or a cap lying on the outline):
    the walk stops with length 0 and the third value gives how far that wide ink reaches, so the caller can doubt the
    symbol's outline instead of measuring the body of the symbol as a bar (repair round 7: a triangle split by a
    horizontal bar had its lower half walked as a 20 px vertical bar).

    A wide first run that is centred on the bar's line, at most ``cap_rows`` thick and followed by no more ink is the
    cap of a bar that ends just past the outline; its middle gives the length. The caller allows this only for a
    trusted outline, where the rest of the symbol cannot lie beyond it.
    """
    rows, cols = ink.shape
    length = 0
    gap = 0
    bar_width = 0
    row = start
    capped = False
    while 0 <= row < rows and length + gap <= limit:
        column = ink[row, :]
        near = range(max(centre - 1, 0), min(centre + 2, cols))
        seed = next((c for c in near if column[c]), -1)
        if seed < 0:
            gap += 1
            if gap > cfg.bar_gap_px:
                break
            row += direction
            continue
        left = seed
        while left > 0 and column[left - 1]:
            left -= 1
        right = seed
        while right < cols - 1 and column[right + 1]:
            right += 1
        width = right - left + 1
        if bar_width and width >= cfg.bar_cap_stroke * bar_width:
            capped = True
            length += gap + 1
            probe = row + direction
            thickness = 1
            while 0 <= probe < rows and _run_width_at(ink[probe, :], seed) >= cfg.bar_cap_stroke * bar_width:
                thickness += 1
                probe += direction
            length += (thickness - 1) // 2
            break
        if not bar_width and width > max_width:
            extent = _wide_extent(ink, centre, row, direction, limit, cfg)
            if extent <= cap_rows and abs((left + right) / 2.0 - centre) <= 1.5:
                return gap + 1 + (extent - 1) // 2, True, 0
            return 0, False, extent + (row - start) * direction
        if bar_width and abs(width - bar_width) > max(2.0, 0.5 * bar_width):
            # A bar is a stroke of one width up to its cap; ink that widens or narrows on the way (the point of a star
            # or triangle beyond a misfitted outline, a crossing line) is not a bar and is reported, not measured.
            return 0, False, _wide_extent(ink, centre, start, direction, limit, cfg)
        if abs((left + right) / 2.0 - centre) > 1.5:
            break
        bar_width = bar_width or width
        length += gap + 1
        gap = 0
        row += direction
    return length, capped, 0


def _direction_joined(marker: _Marker, angle: float, tol_deg: float = 25.0) -> bool:
    """Whether a line joining this symbol to another leaves it near the given direction."""
    for _, link_angle, _ in marker.links:
        if abs(math.remainder(link_angle - angle, 2.0 * math.pi)) <= math.radians(tol_deg):
            return True
    return False


def _outline_span(marker: _Marker, line: int, row_axis: bool) -> Optional[tuple[int, int]]:
    """Where the symbol's own fitted outline ends along one image line through it (half-open, image pixels).

    ``row_axis`` True: the column ``line``, giving the top and bottom rows; False: the row ``line``, giving the left and
    right columns. Only a symbol with a fitted outline qualifies: its mask is the outline polygon alone, never a bar
    attached to it. The widest extent over the line and its two neighbours is taken, so a bar centred within a pixel
    of the symbol centre starts outside the outline. None when there is no fitted outline or the line misses it.
    """
    if marker.outline is None or marker.mask is None or not marker.mask.any():
        return None
    top, _bottom, left, _right = marker.bbox
    m = marker.mask if row_axis else marker.mask.T
    offset_line, offset_run = (left, top) if row_axis else (top, left)
    k = line - offset_line
    lines = [j for j in (k - 1, k, k + 1) if 0 <= j < m.shape[1]]
    if not lines:
        return None
    hit = m[:, lines].any(axis=1)
    if not hit.any():
        return None
    rows = np.flatnonzero(hit)
    return int(rows.min()) + offset_run, int(rows.max()) + 1 + offset_run


def _measure_error_bars(markers: list[_Marker], mask: np.ndarray, others: list[_Marker], cfg: RasterSeriesConfig, own: Optional[np.ndarray] = None) -> np.ndarray:
    """Measure vertical and horizontal bars through symbols; return a mask of the bar pixels.

    Bars are walked on the ink with the symbol's own fitted outline (grown by one pixel for its antialiased edge)
    taken out, so that the slanted side of a triangle or diamond next to a bar's line is not read as part of the bar.
    Ink on a bar's line that is wider than a bar (``bar_max_width_share``) is never measured: no arm is exported on
    that side and the symbol is marked bar_unresolved; when such ink of the symbol's own colour (``own``) reaches
    further than the symbol's radius, the fitted outline covers only part of the symbol (outline_short).
    """
    height, width = mask.shape
    bars = np.zeros(mask.shape, dtype=bool)
    occupied = np.zeros(mask.shape, dtype=bool)
    for m in others:
        t, b, l, r = m.bbox
        occupied[t:b, l:r] |= m.mask
    for marker in markers:
        if marker.outline is not None and marker.mask is not None and marker.mask.any():
            # take the symbol out of the ink while its bars are walked, and put it back afterwards
            t0, b0, l0, r0 = marker.bbox
            pt, pl = max(t0 - 1, 0), max(l0 - 1, 0)
            grown = np.zeros((b0 - t0 + 2, r0 - l0 + 2), dtype=bool)
            grown[1:-1, 1:-1] = marker.mask
            grown = ndi.binary_dilation(np.pad(grown, 1), structure=_EIGHT)[1:-1, 1:-1]
            grown = grown[pt - (t0 - 1) :, pl - (l0 - 1) :]
            grown = grown[: height - pt, : width - pl]
            region = (slice(pt, pt + grown.shape[0]), slice(pl, pl + grown.shape[1]))
            saved = mask[region].copy()
            mask[region] &= ~grown
            try:
                _measure_symbol_bars(marker, mask, occupied, bars, cfg, own, (grown, pt, pl))
            finally:
                mask[region] = saved
        else:
            _measure_symbol_bars(marker, mask, occupied, bars, cfg, own)
    return bars & mask


def _grown_span(grown: tuple[np.ndarray, int, int], line: int, row_axis: bool, reach: int) -> Optional[tuple[int, int]]:
    """Where the grown symbol region ends along the lines ``line - reach .. line + reach`` (half-open, image pixels).

    ``row_axis`` True: columns around ``line``, giving the top and bottom rows; False: rows, giving left and right.
    """
    region, top, left = grown
    m = region if row_axis else region.T
    offset_line, offset_run = (left, top) if row_axis else (top, left)
    k = line - offset_line
    lines = [j for j in range(k - reach, k + reach + 1) if 0 <= j < m.shape[1]]
    if not lines:
        return None
    hit = m[:, lines].any(axis=1)
    if not hit.any():
        return None
    rows = np.flatnonzero(hit)
    return int(rows.min()) + offset_run, int(rows.max()) + 1 + offset_run


def _measure_symbol_bars(
    marker: _Marker, mask: np.ndarray, occupied: np.ndarray, bars: np.ndarray, cfg: RasterSeriesConfig, own: Optional[np.ndarray],
    grown: Optional[tuple[np.ndarray, int, int]] = None,
) -> None:
    """Measure the bars of one symbol on ``mask`` (see _measure_error_bars), marking their pixels in ``bars``.

    ``grown`` is the region taken out of ``mask`` for this symbol, with its top and left. The walks start just
    beyond it over a band two pixels either side of the bar's line (a bar is rarely thicker than five pixels): a
    walk started beside a slanted side began on a bar column the region had partly cut, and the next, whole bar
    column then passed for a cap (repair round 7).
    """
    height, width = mask.shape
    outer_t, outer_b, l, r = marker.bbox
    half = marker.diameter / 2.0
    t, b = max(outer_t, int(marker.v - half)), min(outer_b, int(marker.v + half) + 1)
    l, r = max(l, int(marker.u - half)), min(r, int(marker.u + half) + 1)
    col = int(round(marker.u))
    # A bar is ink beyond the symbol's own outline. The equal-area diameter lies inside the outline of every
    # pointed shape (a diamond's or triangle's tip reaches past it), and walking from there took the tip itself for
    # a bar on every symbol. A fitted outline knows where the symbol ends on the bar's line; start there.
    span = _outline_span(marker, col, row_axis=True) if grown is None else _grown_span(grown, col, True, 2)
    if span is not None:
        t, b = span
    minimum = max(int(round(cfg.bar_min_len_stroke * half)), 3)
    max_width = max(cfg.bar_max_width_share * marker.diameter, 2.0)
    wide: list[tuple[np.ndarray, int, int, int, int]] = []  # (ink, centre, start, direction, extent) of wide ink

    # A cap lying on the outline is accepted only beside a trusted outline. A cap is drawn with its bar's line, and a
    # bar is at most ``max_width`` wide, so a cap is no thicker than that.
    cap_rows = int(max_width) if marker.shape_trusted else 0

    def walk(ink: np.ndarray, centre: int, start: int, direction: int, limit: int) -> tuple[int, bool]:
        length, capped, extent = _follow_bar(ink, centre, start, direction, limit, cfg, max_width, cap_rows)
        if extent:
            wide.append((ink, centre, start, direction, extent))
        return length, capped

    limit = int(cfg.bar_max_len_frac * height)
    joined_up = _direction_joined(marker, 1.5 * math.pi)
    joined_down = _direction_joined(marker, 0.5 * math.pi)
    up, cap_up = (0, False) if joined_up else walk(mask, col, t - 1, -1, limit)
    down, cap_down = (0, False) if joined_down else walk(mask, col, b, 1, limit)
    band = (max(col - 1, 0), col + 2)
    above = occupied[max(t - up - 1, 0) : min(outer_t, t) - 1, band[0] : band[1]]
    below = occupied[max(outer_b, b) + 1 : b + down + 1, band[0] : band[1]]
    reaches_other = bool(above.any() or below.any())
    valid_up = up >= minimum or (cap_up and up >= 1)
    valid_down = down >= minimum or (cap_down and down >= 1)
    # a bar is identified by a cap, or by a counterpart of like length on the other side of the symbol
    symmetric = valid_up and valid_down and abs(up - down) <= cfg.bar_symmetry * max(up, down)
    if ((valid_up and cap_up) or (valid_down and cap_down) or symmetric) and not reaches_other:
        if valid_up:
            marker.err_v_high = marker.v - (t - up)
            bars[max(t - up, 0) : t, max(col - 1, 0) : col + 2] = True
        if valid_down:
            marker.err_v_low = (b + down - 1) - marker.v
            bars[b : b + down, max(col - 1, 0) : col + 2] = True
    elif not reaches_other and max(up, down) >= 3 * minimum:
        marker.bar_unresolved = True
    limit = int(cfg.bar_max_len_frac * width)
    joined_left = _direction_joined(marker, math.pi)
    joined_right = _direction_joined(marker, 0.0)

    def horizontal(row: int) -> tuple[bool, int, int, int, int, list[tuple[np.ndarray, int, int, int, int]]]:
        """Walk the horizontal bars on one row: whether they are accepted, the symbol's span, the arm lengths, wide ink."""
        span_h = _outline_span(marker, row, row_axis=False) if grown is None else _grown_span(grown, row, False, 2)
        lh, rh = (l, r) if span_h is None else span_h
        found: list[tuple[np.ndarray, int, int, int, int]] = []

        def side(start: int, direction: int) -> tuple[int, bool]:
            length, capped, extent = _follow_bar(mask.T, row, start, direction, limit, cfg, max_width, cap_rows)
            if extent:
                found.append((mask.T, row, start, direction, extent))
            return length, capped

        left_len, cap_left = (0, False) if joined_left else side(lh - 1, -1)
        right_len, cap_right = (0, False) if joined_right else side(rh, 1)
        # as for vertical bars, a capped stub shorter than ``minimum`` is a bar (a bar ending just past a large symbol)
        valid_left = left_len >= minimum or (cap_left and left_len >= 1)
        valid_right = right_len >= minimum or (cap_right and right_len >= 1)
        accepted = valid_left and valid_right and (cap_left or cap_right) and abs(left_len - right_len) <= cfg.bar_symmetry * max(left_len, right_len)
        return accepted, lh, rh, left_len, right_len, found

    # A horizontal bar is drawn through the point the plotting program anchored the symbol on. For circles, squares,
    # diamonds and the like that is the reported centre. For a triangle it is not: the reported point is the centre
    # of the drawn outline's box, and the edge line's pointed join reaches further past the apex than past the base,
    # so the box centre lies towards the apex from the box centre of the path (matplotlib's anchor; measured 1.4 to
    # 2.4 px at 300 dpi with a 1.1 pt edge), and a program anchoring on the centroid puts the bar a further third of
    # the half height towards the base. A thin bar walked along the reported row was missed altogether (repair round
    # 7: x bars on small downward triangles were lost without a flag). For triangles the rows from the reported
    # centre towards the base, as far as the centroid and two pixels for the edge and pixel snapping, and one row the
    # other way, are tried nearest first; the first row whose bars are accepted is used, or the reported row as before.
    row0 = int(round(marker.v))
    rows = [row0]
    if marker.shape in ("triangle_up", "triangle_down"):
        base = 1 if marker.shape == "triangle_up" else -1
        reach = int(math.ceil(marker.scale / 3.0)) + 2
        rows += sorted([row0 + base * k for k in range(1, reach + 1)] + [row0 - base], key=lambda x: abs(x - row0))
    rows = [x for x in rows if 0 <= x < height]
    trial = horizontal(row0) if rows and rows[0] == row0 else (False, l, r, 0, 0, [])
    chosen, chosen_row = trial, row0

    def ends_short(candidate: tuple[bool, int, int, int, int, list[tuple[np.ndarray, int, int, int, int]]]) -> bool:
        """Whether the reported row's walk followed bar ink beyond where the candidate row's bar is said to end.

        A cap is where a bar ends. When the walk on the reported row followed thin ink further out than the candidate
        row's 'cap', that cap is not the bar's end but other ink beside the bar's line, such as the symbol's own body
        overhanging a row next to the bar (checker of repair round 7: uncapped x bars of 9.5 pt downward triangles were
        exported a third short on a neighbouring row). Two pixels allow for antialiasing at the bar's end.
        """
        _, tl, tr, t_left, t_right, _ = trial
        _, cl, cr, c_left, c_right, _ = candidate
        return (t_left > 0 and tl - t_left < cl - c_left - 2) or (t_right > 0 and tr + t_right > cr + c_right + 2)

    for row in rows[1:] if not trial[0] else []:
        candidate = horizontal(row)
        if candidate[0] and not ends_short(candidate):
            chosen, chosen_row = candidate, row
            break
    accepted, l, r, left_len, right_len, found = chosen
    row = chosen_row
    wide.extend(found)
    if accepted:
        marker.err_u_low = marker.u - (l - left_len)
        marker.err_u_high = (r + right_len - 1) - marker.u
        bars[max(row - 1, 0) : row + 2, max(l - left_len, 0) : l] = True
        bars[max(row - 1, 0) : row + 2, r : r + right_len] = True
    # Ink wider than a bar on a bar's line, two rows or more: whatever arm lies there cannot be told from symbol ink
    # (a cap on the outline, or the rest of a symbol whose outline was fitted to a part of it). No arm was measured on
    # that side; the doubt is reported. One row is the antialiased rim of the symbol itself.
    for ink, centre, start, direction, extent in wide:
        if extent < 2:
            continue
        vertical = ink is mask
        stop = start + direction * extent
        lo, hi = min(start, stop - direction), max(start, stop - direction) + 1
        lines = (slice(max(lo, 0), hi), slice(max(centre - 1, 0), centre + 2))
        if (occupied if vertical else occupied.T)[lines].any():
            continue  # another fitted symbol touches this one there; as for bars, it is that symbol's ink
        marker.bar_unresolved = True
        if own is None or extent <= half:
            continue
        piece = (own if vertical else own.T)[lines]
        if piece.size and float(piece.any(axis=1).mean()) >= 0.5:
            marker.outline_short = True
    if marker.outline_short:
        # the outline is a part of the symbol, so its centre is not the symbol's: no arm measured from it is exported
        marker.err_v_low = marker.err_v_high = marker.err_u_low = marker.err_u_high = math.nan


# --- Curve tracking -----------------------------------------------------------------


def _column_runs(
    mask: np.ndarray,
    weight: np.ndarray,
    hidden: Optional[np.ndarray] = None,
    join_limit: float = 0.0,
    close_limit: float = 0.0,
    hidden_share: float = 1.0,
) -> list[list[_Run]]:
    """Ink runs per column, with darkness-weighted sub-pixel centres.

    Two runs separated only by hidden pixels (another curve drawn across, a mask) are one run,
    so that a crossing cannot split a curve; so are runs split by a gap smaller than ``close_limit``.
    The centre of a joined run comes from the visible ink only.
    """
    out: list[list[_Run]] = []
    for u in range(mask.shape[1]):
        column = mask[:, u]
        if not column.any():
            out.append([])
            continue
        bands = _bands(column)
        was_joined = [False] * len(bands)
        if hidden is not None and len(bands) > 1:
            joined = [bands[0]]
            was_joined = [False]
            for start, stop in bands[1:]:
                gap = start - joined[-1][1]
                if gap <= close_limit or (gap <= join_limit and float(hidden[joined[-1][1] : start, u].mean()) >= hidden_share):
                    joined[-1] = (joined[-1][0], stop)
                    was_joined[-1] = True
                else:
                    joined.append((start, stop))
                    was_joined.append(False)
            bands = joined
        runs: list[_Run] = []
        for (top, stop), flag in zip(bands, was_joined):
            darkness = weight[top:stop, u] * column[top:stop]
            mass = float(darkness.sum())
            if mass <= 0.0:
                continue
            centroid = float((np.arange(top, stop) * darkness).sum() / mass)
            runs.append(_Run(top, stop - 1, centroid, mass, float(darkness.max()), flag))
        out.append(runs)
    return out


def _piece_ends(
    labels: np.ndarray, obj: tuple[slice, slice], index: int, cfg: RasterSeriesConfig
) -> list[tuple[float, float, Optional[np.ndarray]]]:
    """End points of a short ink piece as (row, column, outward direction); a dot has one end and no direction."""
    rows, cols = np.nonzero(labels[obj] == index)
    pts = np.column_stack((rows + obj[0].start, cols + obj[1].start)).astype(float)
    centre = pts.mean(axis=0)
    if pts.shape[0] >= 3:
        values, vectors = np.linalg.eigh(np.cov(pts.T))
        if math.sqrt(max(float(values[1]), 0.0) / max(float(values[0]), 1e-9)) >= cfg.dash_min_elongation:
            axis = vectors[:, 1]
            along = (pts - centre) @ axis
            first = centre + float(along.min()) * axis
            last = centre + float(along.max()) * axis
            return [(float(first[0]), float(first[1]), -axis), (float(last[0]), float(last[1]), axis)]
    return [(float(centre[0]), float(centre[1]), None)]


def _dash_links(mask: np.ndarray, stroke: float, cfg: RasterSeriesConfig) -> np.ndarray:
    """Virtual ink along the gaps of a broken line, so that dashes and dots of one curve stay on one track."""
    labels, count = ndi.label(mask, structure=_EIGHT)
    if count < cfg.dash_min_pieces:
        return np.zeros(mask.shape, dtype=bool)
    limit = cfg.dash_max_stroke * stroke
    ends: list[tuple[float, float, Optional[np.ndarray]]] = []
    owner: list[int] = []
    for index, obj in enumerate(ndi.find_objects(labels), start=1):
        if max(obj[0].stop - obj[0].start, obj[1].stop - obj[1].start) <= limit:
            for end in _piece_ends(labels, obj, index, cfg):
                ends.append(end)
                owner.append(index)
    if len(ends) < cfg.dash_min_pieces:
        return np.zeros(mask.shape, dtype=bool)
    points = np.array([[e[0], e[1]] for e in ends])
    pairs = sorted(cKDTree(points).query_pairs(cfg.dash_link_stroke * stroke))
    pairs.sort(key=lambda p: (float(np.linalg.norm(points[p[0]] - points[p[1]])), p))
    uses = [0] * len(ends)
    parent = list(range(count + 1))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    links: list[tuple[int, int]] = []
    directions: dict[int, np.ndarray] = {}
    for a, b in pairs:
        ra, rb = find(owner[a]), find(owner[b])
        if owner[a] == owner[b] or ra == rb or uses[a] >= _allowed_uses(ends[a]) or uses[b] >= _allowed_uses(ends[b]):
            continue
        link = points[b] - points[a]
        length = float(np.linalg.norm(link))
        if length == 0.0:
            continue
        link /= length
        if (ends[a][2] is None) != (ends[b][2] is None):
            continue
        if not (_direction_agrees(ends[a][2], link, cfg) and _direction_agrees(ends[b][2], -link, cfg)):
            continue
        if not (_extends_chain(directions.get(a), link, cfg) and _extends_chain(directions.get(b), -link, cfg)):
            continue
        parent[ra] = rb
        uses[a] += 1
        uses[b] += 1
        directions[a] = link
        directions[b] = -link
        links.append((a, b))
    if not links:
        return np.zeros(mask.shape, dtype=bool)
    members: dict[int, int] = {}
    for i in range(1, count + 1):
        members[find(i)] = members.get(find(i), 0) + 1
    drawn = np.zeros(mask.shape, dtype=bool)
    for a, b in links:
        if members[find(owner[a])] < cfg.dash_min_chain:
            continue
        n = int(math.ceil(float(np.linalg.norm(points[b] - points[a])))) + 1
        rows = np.rint(np.linspace(points[a, 0], points[b, 0], n)).astype(int)
        cols = np.rint(np.linspace(points[a, 1], points[b, 1], n)).astype(int)
        drawn[rows, cols] = True
    if not drawn.any():
        return drawn
    return (ndi.distance_transform_edt(~drawn) <= max(stroke / 2.0, 1.5)) & ~mask


def _extends_chain(previous: Optional[np.ndarray], link: np.ndarray, cfg: RasterSeriesConfig) -> bool:
    """A dot joined twice must lie on a roughly straight chain."""
    return previous is None or float(previous @ link) <= -cfg.dash_min_alignment


def _allowed_uses(end: tuple[float, float, Optional[np.ndarray]]) -> int:
    return 2 if end[2] is None else 1


def _direction_agrees(outward: Optional[np.ndarray], link: np.ndarray, cfg: RasterSeriesConfig) -> bool:
    """Whether a link leaves an end along its outward direction (dots accept any direction)."""
    return outward is None or float(outward @ link) >= cfg.dash_min_alignment


def _match_cost(track: _Track, pred: float, slope: float, run: _Run, u: int, stroke: float, cfg: RasterSeriesConfig) -> float:
    """Assignment cost between a track and a run; infeasible pairs get a huge cost."""
    gap = u - track.last_u
    distance = max(run.top - pred, pred - run.bot, 0.0)
    previous = track.runs[-1]
    connected = gap == 1 and previous.top <= run.bot + 1 and run.top <= previous.bot + 1
    young = cfg.match_young / len(track.u)
    if connected:
        d = min(distance / stroke, cfg.match_cap)
        off = min(abs(run.centroid - pred) / max(stroke, 1.0 + abs(slope)), cfg.match_cap)
        kink = min(abs((run.centroid - track.v[-1]) - slope), cfg.match_kink_cap)
        return cfg.match_connected_scale * d + cfg.match_centroid_scale * off + cfg.match_kink_scale * kink / (1.0 + abs(slope)) + young
    allowed = stroke * (cfg.allow_base_stroke + cfg.allow_gap_stroke * gap) + cfg.allow_slope * abs(slope) * gap
    allowed = max(allowed, cfg.allow_reach_stroke * stroke)
    if distance > allowed:
        return _INFEASIBLE
    return cfg.match_disconnected + distance / stroke + young


def _assign(costs: np.ndarray, cfg: RasterSeriesConfig) -> list[tuple[int, int]]:
    """Optimal one-to-one matching with an explicit option of staying unmatched."""
    n, m = costs.shape
    matrix = np.full((n + m, n + m), 0.0)
    matrix[:n, :m] = costs
    matrix[:n, m:] = _INFEASIBLE
    matrix[n:, :m] = _INFEASIBLE
    matrix[np.arange(n), m + np.arange(n)] = cfg.match_unmatched
    matrix[n + np.arange(m), np.arange(m)] = cfg.match_unmatched
    rows, cols = linear_sum_assignment(matrix)
    return [(int(r), int(c)) for r, c in zip(rows, cols) if r < n and c < m and costs[r, c] < _INFEASIBLE]


def _track_runs(columns: list[list[_Run]], stroke: float, max_gap: float, cfg: RasterSeriesConfig) -> list[_Track]:
    """Follow ink runs across columns; a run can be shared by tracks that merge."""
    active: list[_Track] = []
    done: list[_Track] = []
    for u, runs in enumerate(columns):
        keep: list[_Track] = []
        for track in active:
            patience = min(max_gap, cfg.young_gap_stroke * stroke + cfg.young_gap_points * len(track.u))
            (done if u - track.last_u > patience else keep).append(track)
        active = keep
        if not runs:
            continue
        predictions = [t.predict(u, cfg.track_history) for t in active]
        matched_run: dict[int, int] = {}
        if active:
            costs = np.array([[_match_cost(t, p[0], p[1], r, u, stroke, cfg) for r in runs] for t, p in zip(active, predictions)])
            matched_run = {i: j for i, j in _assign(costs, cfg)}
        taken = set(matched_run.values())
        for i, track in enumerate(active):
            pred = predictions[i][0]
            if i in matched_run:
                j = matched_run[i]
                track.u.append(u)
                track.v.append(runs[j].centroid)
                track.runs.append(runs[j])
                track.shared.append(False)
                continue
            if len(track.u) < max(cfg.share_min_points, stroke):
                continue
            for j in sorted(taken):
                run = runs[j]
                margin = cfg.share_margin_stroke * stroke
                if run.top - margin <= pred <= run.bot + margin and run.bot - run.top + 1 >= cfg.share_min_height * stroke:
                    track.u.append(u)
                    track.v.append(pred)
                    track.runs.append(run)
                    track.shared.append(True)
                    break
        for j, run in enumerate(runs):
            if j not in taken and not _is_sliver(run, [runs[k] for k in taken], stroke, cfg):
                active.append(_Track([u], [run.centroid], [run], [False]))
    return done + active


def _is_sliver(run: _Run, neighbours: Sequence[_Run], stroke: float, cfg: RasterSeriesConfig) -> bool:
    """Whether a run is a small fragment beside a run already claimed in the same column."""
    if (run.bot - run.top + 1) > cfg.sliver_height * stroke:
        return False
    return any(max(run.top - n.bot, n.top - run.bot) <= cfg.sliver_gap * stroke for n in neighbours)


def _run_key(run: _Run, u: int) -> tuple[int, int]:
    return (u, run.top)


def _split_shared_runs(tracks: list[_Track], stroke: float) -> None:
    """Give tracks sharing a tall run their own position from the run edges."""
    owners: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for ti, track in enumerate(tracks):
        for pi, (u, run) in enumerate(zip(track.u, track.runs)):
            owners.setdefault(_run_key(run, u), []).append((ti, pi))
    for sharing in owners.values():
        if len(sharing) < 2:
            ti, pi = sharing[0]
            track = tracks[ti]
            if track.shared[pi]:
                # The track that held this run was rejected, so the point still sits at this track's own prediction,
                # which can lie outside the ink. Move it to the nearest row on the run that a stroke centre can take.
                run = track.runs[pi]
                low, high = run.top - 0.5 + stroke / 2.0, run.bot + 0.5 - stroke / 2.0  # rows are pixel centres
                track.v[pi] = run.centroid if low > high else min(max(track.v[pi], low), high)
            continue
        run = tracks[sharing[0][0]].runs[sharing[0][1]]
        order = sorted(sharing, key=lambda s: (tracks[s[0]].v[s[1]], s[0]))
        height = run.bot - run.top + 1
        for rank, (ti, pi) in enumerate(order):
            track = tracks[ti]
            track.shared[pi] = True
            if height >= len(order) * stroke * 0.8:
                fraction = rank / (len(order) - 1)
                track.v[pi] = run.top + stroke / 2.0 + fraction * (height - stroke)
            else:
                track.v[pi] = run.centroid


def _start_slope(track: _Track, history: int) -> float:
    """Least-squares slope over the first points of a track."""
    head = _Track(track.u[:history], track.v[:history], track.runs[:history], track.shared[:history])
    return head.slope(history)


def _explained_gap(a: _Track, b: _Track, hidden: np.ndarray, stroke: float, cfg: RasterSeriesConfig) -> bool:
    """Whether the columns between two tracks are mostly hidden by another element."""
    u0, u1 = a.last_u + 1, b.u[0]
    if u1 <= u0:
        return True
    v0 = a.v[-1]
    v1 = b.v[0]
    rise = max(abs(a.slope(cfg.track_history)), abs(_start_slope(b, cfg.track_history))) * (u1 - u0) / 2.0
    half = max(int(math.ceil(max(stroke, 0.5 * rise))), 1)
    hits = 0
    for u in range(u0, u1):
        v = v0 + (v1 - v0) * (u - u0 + 1) / (u1 - u0 + 1)
        r0 = max(int(round(v)) - half, 0)
        r1 = min(int(round(v)) + half + 1, hidden.shape[0])
        if r0 < r1 and hidden[r0:r1, u].any():
            hits += 1
    return hits >= cfg.stitch_explained * (u1 - u0)


def _leaves_frame(run: _Run, height: int, blocked: np.ndarray, u: int, cfg: RasterSeriesConfig) -> str:
    """Which plot edge a run touches: 'top', 'bottom' or ''."""
    zone = cfg.clip_zone_frac * height
    if run.top <= zone and blocked[max(run.top - 1, 0), u]:
        return "top"
    if run.bot >= height - 1 - zone and blocked[min(run.bot + 1, height - 1), u]:
        return "bottom"
    return ""


def _trim_overlap(a: _Track, first_u: int) -> None:
    """Drop the points of ``a`` at or after column ``first_u``."""
    while a.u and a.last_u >= first_u:
        a.u.pop()
        a.v.pop()
        a.runs.pop()
        a.shared.pop()


def _stitch(
    tracks: list[_Track], hidden: np.ndarray, blocked: np.ndarray, stroke: float, width: int, cfg: RasterSeriesConfig
) -> list[_Track]:
    """Join track pieces across occlusions or a passage outside the frame; a small overlap is trimmed."""
    tracks = sorted(tracks, key=lambda t: (t.u[0], t.v[0]))
    height = hidden.shape[0]
    max_gap = cfg.stitch_gap_frac * width
    used: set[int] = set()
    root_of: dict[int, int] = {}
    for i, _ in enumerate(tracks):
        if i in used:
            continue
        current = i
        while True:
            a = tracks[root_of.get(current, current)]
            best, best_cost = -1, _INFEASIBLE
            for j, b in enumerate(tracks):
                if j in used or j == i or j == current:
                    continue
                overlap = a.last_u - b.u[0] + 1
                if overlap > cfg.stitch_overlap_px or b.last_u <= a.last_u:
                    continue
                gap = b.u[0] - a.last_u
                if gap > max_gap:
                    continue
                slope_a = a.slope(cfg.track_history)
                slope_b = _start_slope(b, cfg.track_history)
                pred = a.v[-1] + slope_a * gap
                distance = abs(b.v[0] - pred)
                edge_a = _leaves_frame(a.runs[-1], height, blocked, a.last_u, cfg)
                same_edge = gap > 0 and edge_a != "" and edge_a == _leaves_frame(b.runs[0], height, blocked, b.u[0], cfg)
                tolerance = cfg.stitch_tol_stroke * stroke + 0.5 * (abs(slope_a) + abs(slope_b)) * max(gap, 1)
                explained = gap <= cfg.stitch_free_gap_stroke * stroke or _explained_gap(a, b, hidden, stroke, cfg)
                if (same_edge or (distance <= tolerance and explained)) and distance < best_cost:
                    best, best_cost = j, distance
            if best < 0:
                break
            b = tracks[best]
            _trim_overlap(a, b.u[0])
            a.u.extend(b.u)
            a.v.extend(b.v)
            a.runs.extend(b.runs)
            a.shared.extend(b.shared)
            used.add(best)
            root_of[best] = root_of.get(current, current)
            current = best
    return [t for i, t in enumerate(tracks) if i not in used and t.u]


def _accept_track(track: _Track, stroke: float, shape: tuple[int, int], has_markers: bool, cfg: RasterSeriesConfig) -> bool:
    """Reject fragments, glyph-like tracks and non-data straight marks."""
    height, width = shape
    n = len(track.u)
    u = np.asarray(track.u, dtype=float)
    v = np.asarray(track.v, dtype=float)
    span_u = float(u[-1] - u[0] + 1)
    span_v = float(v.max() - v.min())
    if n < max(cfg.track_min_points_px, cfg.track_min_points_frac * width):
        return False
    if span_u < cfg.track_min_span_frac * width and span_v < cfg.track_min_vspan_frac * height:
        return False
    if n / span_u < cfg.track_min_fill:
        return False
    heights = np.array([r.bot - r.top + 1 for r in track.runs], dtype=float)
    delta = np.diff(v)
    moving = delta[np.abs(delta) > 0.5]
    zigzag = float(np.mean(np.sign(moving[1:]) != np.sign(moving[:-1]))) if moving.size > 1 else 0.0
    height_cv = float(heights.std() / max(heights.mean(), 1.0))
    if zigzag >= cfg.text_zigzag and float(np.median(np.abs(delta))) >= cfg.text_jag_stroke * stroke and height_cv >= cfg.text_height_cv:
        return False
    short = span_u <= cfg.text_scatter_span_frac * width
    gappy = n / span_u < cfg.text_low_fill
    if short and (
        (zigzag >= cfg.text_scatter_zigzag and _trend_scatter(v, stroke) >= cfg.text_scatter_stroke * stroke)
        or (gappy and (height_cv >= cfg.text_height_cv_low or zigzag >= cfg.text_gappy_zigzag))
        or (zigzag >= cfg.text_high_zigzag and span_u <= cfg.text_high_zigzag_span_frac * width)
    ):
        return False
    local_slope = np.abs(np.gradient(v, u)) if n > 2 else np.zeros(n)
    tall_runs = float(np.median(heights)) >= cfg.text_tall_run_stroke * stroke and float(np.median(local_slope)) <= cfg.text_tall_max_slope
    if span_u <= cfg.text_scatter_span_frac * width and tall_runs:
        return False
    slope, intercept = np.polyfit(u, v, 1)
    residual = v - (slope * u + intercept)
    rms = float(np.sqrt(np.mean(residual**2)))
    robust = 1.4826 * float(np.median(np.abs(residual - np.median(residual))))
    if abs(slope) <= cfg.flat_max_slope and rms <= cfg.flat_max_rms_px:
        if span_u < cfg.flat_short_span_frac * width or span_u > cfg.flat_long_span_frac * width:
            return False
    centre_v = float(np.median(v))
    near_edge = centre_v <= cfg.frame_track_frac * height or centre_v >= (1.0 - cfg.frame_track_frac) * height
    if near_edge and abs(slope) <= cfg.frame_track_slope and robust <= cfg.straight_max_rms_px and span_u > cfg.flat_long_span_frac * width:
        return False
    straight_mark = robust <= cfg.straight_max_rms_px and span_u < cfg.straight_short_span_frac * width and abs(slope) > cfg.flat_max_slope
    if straight_mark and not has_markers:
        return False
    return True


def _trend_scatter(v: np.ndarray, stroke: float) -> float:
    """Robust scatter of a track around its local trend; large for tracks strung through glyphs."""
    if v.size < 5:
        return 0.0
    window = max(int(4.0 * stroke) | 1, 5)
    trend = ndi.median_filter(v, size=window, mode="nearest")
    return 1.4826 * float(np.median(np.abs(v - trend)))


def _edge_position(weight: np.ndarray, u: int, run: _Run, top: bool) -> float:
    """Sub-pixel outer edge of a run, from the partial coverage of its end pixels."""
    darkness = weight[run.top : run.bot + 1, u]
    full = max(float(darkness.max()), 1e-6)
    fraction = np.clip(darkness / full, 0.0, 1.0)
    if not top:
        fraction = fraction[::-1]
    partial = 0.0
    for value in fraction:
        partial += 1.0 - float(value)
        if value >= 0.9:
            break
    return run.top - 0.5 + partial if top else run.bot + 0.5 - partial


def _mark_apex(
    v: np.ndarray,
    runs: list[_Run],
    weight: np.ndarray,
    u: np.ndarray,
    stroke_mask: float,
    stroke_true: float,
    flags: list[list[str]],
    cfg: RasterSeriesConfig,
) -> None:
    """Replace biased centroids at local extrema by the outer edge plus half a stroke."""
    n = v.size
    window = cfg.apex_window
    base = v.copy()
    for i in range(n):
        lo, hi = max(i - window, 0), min(i + window + 1, n)
        if hi - lo < 3:
            continue
        run = runs[i]
        height = run.bot - run.top + 1
        if height < cfg.apex_height_factor * stroke_mask:
            continue
        neighbours = base[lo:hi]
        is_peak = base[i] <= neighbours.min() + cfg.apex_flat_tol_px and base[lo:hi].max() - base[i] > 0.5
        is_valley = base[i] >= neighbours.max() - cfg.apex_flat_tol_px and base[i] - base[lo:hi].min() > 0.5
        if is_peak:
            v[i] = _edge_position(weight, int(u[i]), run, True) + stroke_true / 2.0
            flags[i].append("apex_corrected")
        elif is_valley:
            v[i] = _edge_position(weight, int(u[i]), run, False) - stroke_true / 2.0
            flags[i].append("apex_corrected")


def _finish_track(
    track: _Track,
    layer: _Layer,
    roi: _Roi,
    others: np.ndarray,
    footprint: np.ndarray,
    dense: np.ndarray,
    stroke: float,
    dpi: float,
    cfg: RasterSeriesConfig,
) -> _Curve:
    """Turn a track into measured points with point flags."""
    height = roi.shape[0]
    u = np.asarray(track.u, dtype=int)
    v = np.asarray(track.v, dtype=float)
    runs = track.runs
    top = np.array([r.top for r in runs])
    bot = np.array([r.bot for r in runs])
    heights = bot - top + 1
    level = np.abs(np.gradient(v, u)) <= 1.0 if u.size > 2 else np.ones(u.size, dtype=bool)
    flat = level & (heights <= 1.5 * float(np.median(heights[level]))) if level.any() else level
    peaks = np.array([r.peak for r in runs])
    masses = np.array([r.mass for r in runs])
    reference = max(float(np.percentile(peaks, 90)), 1e-6)
    stroke_true = float(np.median(masses[flat] / reference)) if int(flat.sum()) >= cfg.stroke_min_columns else 0.9 * stroke
    flags: list[list[str]] = [[] for _ in range(u.size)]
    thick_band = stroke_true >= cfg.dense_stroke_pt * dpi / 72.0
    for i, shared in enumerate(track.shared):
        if shared:
            flags[i].append("overlap")
    _mark_apex(v, runs, layer.weight, u, stroke, stroke_true, flags, cfg)
    slopes = np.gradient(v, u) if u.size > 2 else np.zeros(u.size)
    expected = stroke * np.sqrt(1.0 + slopes**2) + np.abs(slopes) + 1.0
    for i in range(u.size):
        if "apex_corrected" not in flags[i] and "overlap" not in flags[i] and not runs[i].joined:
            if heights[i] > cfg.overlap_height_factor * expected[i] and heights[i] > cfg.overlap_min_stroke * stroke:
                flags[i].append("overlap")
        r_top = max(top[i] - 1, 0)
        r_bot = min(bot[i] + 1, height - 1)
        if roi.blocked[r_top, u[i]] or roi.blocked[r_bot, u[i]] or others[r_top, u[i]] or others[r_bot, u[i]]:
            flags[i].append("occluded")
        if thick_band or dense[top[i] : bot[i] + 1, u[i]].any():
            flags[i].append("dense_marker")
        if runs[i].mass / max(heights[i], 1) < cfg.weak_run_weight:
            flags[i].append("low_confidence")
    zone = cfg.clip_zone_frac * height
    at_top = (top <= zone) & roi.blocked[np.maximum(top - 1, 0), u]
    at_bottom = (bot >= height - 1 - zone) & roi.blocked[np.minimum(bot + 1, height - 1), u]
    for i in np.flatnonzero(at_top | at_bottom):
        if "low_confidence" not in flags[i]:
            flags[i].append("low_confidence")
    clipped = int(at_top.sum() + at_bottom.sum())
    side = "top" if at_top.sum() >= at_bottom.sum() else "bottom"
    gaps = _classify_gaps(track, roi.blocked | others | footprint, stroke, cfg)
    n_occluded = sum(1 for g in gaps if g == "occluded")
    n_dash = sum(1 for g in gaps if g == "dash")
    style = _line_style(u, n_dash, stroke_true)
    rgb = _track_colour(track, layer, roi)
    return _Curve(
        u=u, v=v, top=top, bot=bot, flags=flags, layer=layer, stroke_mask=stroke, stroke_true=stroke_true, rgb=rgb,
        n_gap_dash=n_dash, n_gap_occluded=n_occluded, line_style=style, clipped=clipped, clip_side=side,
    )


def _track_colour(track: _Track, layer: _Layer, roi: _Roi) -> tuple[int, int, int]:
    """Colour of the darkest pixels in the runs of a track."""
    samples = []
    for u, run in zip(track.u, track.runs):
        col = layer.weight[run.top : run.bot + 1, u]
        best = int(np.argmax(col))
        samples.append(roi.rgb[run.top + best, u])
    return tuple(int(round(x)) for x in np.median(np.array(samples), axis=0))


def _classify_gaps(track: _Track, hidden: np.ndarray, stroke: float, cfg: RasterSeriesConfig) -> list[str]:
    """Label each gap between consecutive points as ``dash`` or ``occluded``."""
    labels: list[str] = []
    u = track.u
    v = track.v
    for i in range(len(u) - 1):
        gap = u[i + 1] - u[i] - 1
        if gap <= 0:
            continue
        half = max(int(math.ceil(stroke)), 1)
        hits = 0
        for k in range(1, gap + 1):
            row = v[i] + (v[i + 1] - v[i]) * k / (gap + 1)
            r0, r1 = max(int(round(row)) - half, 0), min(int(round(row)) + half + 1, hidden.shape[0])
            if r0 < r1 and hidden[r0:r1, u[i] + k].any():
                hits += 1
        labels.append("occluded" if hits >= cfg.stitch_explained * gap else "dash")
    return labels


def _line_style(u: np.ndarray, n_dash: int, stroke: float) -> str:
    """solid, dashed or dotted from the gaps in the sampled columns."""
    if u.size < 2 or n_dash < 3:
        return "solid"
    pieces = np.diff(np.flatnonzero(np.diff(np.concatenate(([0], (np.diff(u) == 1).astype(int), [0])))))[::2] + 1
    if pieces.size == 0:
        return "solid"
    return "dotted" if float(np.median(pieces)) <= 2.5 * max(stroke, 1.0) else "dashed"


def _flag_touching(curves: list[_Curve], stroke: float, cfg: RasterSeriesConfig) -> None:
    """Mark columns where two curves of one layer come within a stroke or two: identity is unsafe there."""
    for i, a in enumerate(curves):
        for b in curves[i + 1 :]:
            common, ia, ib = np.intersect1d(a.u, b.u, return_indices=True)
            if common.size == 0:
                continue
            close = np.abs(a.v[ia] - b.v[ib]) <= cfg.touch_stroke * stroke
            for k in np.flatnonzero(close):
                for curve, index in ((a, ia[k]), (b, ib[k])):
                    if "overlap" not in curve.flags[index]:
                        curve.flags[index].append("overlap")


def _absorb_fragments(curves: list[_Curve], cfg: RasterSeriesConfig) -> list[_Curve]:
    """Merge or drop short pieces that repeat a longer curve (a line that lost its colour in JPEG blocks)."""
    order = sorted(range(len(curves)), key=lambda i: -curves[i].u.size)
    absorbed: set[int] = set()
    for i in order:
        host = curves[i]
        if i in absorbed:
            continue
        for j in order:
            piece = curves[j]
            if j == i or j in absorbed or piece.u.size > cfg.absorb_max_share * host.u.size:
                continue
            if not piece.layer.achromatic and piece.layer.key == host.layer.key:
                continue
            relation = _relate_piece(host, piece, cfg)
            if relation == "fills":
                _insert_points(host, piece)
            if relation:
                absorbed.add(j)
    return [c for k, c in enumerate(curves) if k not in absorbed]


def _relate_piece(host: _Curve, piece: _Curve, cfg: RasterSeriesConfig) -> str:
    """'fills' when a piece lies in the gaps or at the ends of a host and continues its path; 'repeats' when it duplicates host columns."""
    tolerance = cfg.absorb_tol_stroke * max(host.stroke_mask, piece.stroke_mask) + 1.0
    shared, _, piece_index = np.intersect1d(host.u, piece.u, return_indices=True)
    expected = np.array([_curve_row_at(host, float(u)) for u in piece.u])
    close = np.abs(expected - piece.v) <= tolerance
    if float(np.mean(close)) < cfg.absorb_min_match:
        return ""
    if shared.size > cfg.absorb_max_overlap * piece.u.size:
        return "repeats"
    reach = cfg.absorb_end_reach * max(host.stroke_mask, piece.stroke_mask)
    if piece.u[-1] < host.u[0] - reach or piece.u[0] > host.u[-1] + reach:
        return ""
    return "fills"


def _insert_points(host: _Curve, piece: _Curve) -> None:
    """Add a piece's points to the host curve, keeping columns in order."""
    keep = ~np.isin(piece.u, host.u)
    u = np.concatenate((host.u, piece.u[keep]))
    order = np.argsort(u, kind="stable")
    host.v = np.concatenate((host.v, piece.v[keep]))[order]
    host.top = np.concatenate((host.top, piece.top[keep]))[order]
    host.bot = np.concatenate((host.bot, piece.bot[keep]))[order]
    extra = [f + (["low_confidence"] if "low_confidence" not in f else []) for f, k in zip(piece.flags, keep) if k]
    merged = host.flags + extra
    host.flags = [merged[int(k)] for k in order]
    host.u = u[order]


def _trace_layer(
    layer: _Layer, roi: _Roi, others: np.ndarray, found: _LayerMarkers, occluder: float, dpi: float, cfg: RasterSeriesConfig, connectors_only: bool = False
) -> list[_Curve]:
    """Trace the curves of one colour layer, with discrete markers removed; ``occluder`` is the widest symbol drawn."""
    connector = found.connector if found.connector is not None else np.zeros(layer.mask.shape, dtype=bool)
    mask = (layer.mask & ~found.footprint & connector) if connectors_only else (layer.mask & ~found.footprint & ~connector)
    if not mask.any():
        return []
    height, width = roi.shape
    stroke = _stroke_width(mask)
    max_gap = max(cfg.track_max_gap_stroke * stroke, cfg.track_max_gap_frac * width, 1.3 * found.diameter)
    hidden = roi.blocked | others | found.footprint | (np.zeros(connector.shape, dtype=bool) if connectors_only else connector)
    join_limit = max(cfg.run_join_stroke * stroke + 1.0, 1.6 * occluder)
    hidden_for_tracking = hidden | _dash_links(mask, stroke, cfg)
    columns = _column_runs(mask, layer.weight, hidden_for_tracking, join_limit, cfg.run_close_stroke * stroke, cfg.run_join_share)
    tracks = _track_runs(columns, stroke, max_gap, cfg)
    if not tracks:
        return []
    tracks = _stitch(tracks, hidden, roi.blocked, stroke, width, cfg)
    accepted = [t for t in tracks if _accept_track(t, stroke, roi.shape, bool(found.markers), cfg)]
    _split_shared_runs(accepted, stroke)
    curves = [_finish_track(t, layer, roi, others, found.footprint, found.dense, stroke, dpi, cfg) for t in accepted]
    for curve in curves:
        _flag_identity(curve, columns, stroke, cfg)
    _flag_touching(curves, stroke, cfg)
    return curves


def _rival_runs(column: Sequence[_Run], own_top: int) -> list[_Run]:
    return [r for r in column if r.top != own_top]


def _flag_identity(curve: _Curve, columns: Sequence[Sequence[_Run]], stroke: float, cfg: RasterSeriesConfig) -> None:
    """Flag the points whose curve identity rests on a guess: contact zones with other ink of the layer, and what follows
    a zone (or a gap) that the path does not clearly continue through.

    A column tracker follows one run per column. Where another curve of the same colour comes within a few line
    widths, or the track resumes after a gap with other runs beside it, the tracker may take the other curve and keep
    it. Points in a contact zone are flagged ``overlap``. Leaving a zone, positions no longer tell the branches apart
    (they were within a few line widths), but directions do: a smooth printed curve does not kink where it meets
    another, so the branch that turns least from the direction before the zone is its continuation. When another
    branch turns about as little as the track's own (within ``identity_angle_deg``), the choice was a guess, and every
    later point is flagged ``identity_uncertain`` and ``low_confidence``: identity is defined by continuity from the
    start of the trace (left to right), and nothing after the guess re-establishes it.
    """
    n = curve.u.size
    if n < 3:
        return
    u = curve.u
    v = curve.v
    reach = cfg.rival_reach_stroke * stroke

    def rivals(i: int) -> list[_Run]:
        k = int(u[i])
        return _rival_runs(columns[k], int(curve.top[i])) if 0 <= k < len(columns) else []

    near = np.array([("overlap" in curve.flags[i]) or any(abs(r.centroid - float(v[i])) <= reach for r in rivals(i)) for i in range(n)])
    uncertain_from = n
    # resumption after a gap with other runs in the column: the choice of run may be a guess
    for i in range(1, n):
        if u[i] - u[i - 1] > 1 and rivals(i) and not _continuation_clear(curve, i, i, columns, stroke, cfg):
            uncertain_from = i
            near[i] = True
            break
    # contact zones: stretches of near points, joined across short clear stretches
    zones: list[list[int]] = []
    for i in np.flatnonzero(near):
        if zones and float(u[i] - u[zones[-1][1]]) <= cfg.junction_join_stroke * stroke:
            zones[-1][1] = int(i)
        else:
            zones.append([int(i), int(i)])
    for a, b in zones:
        for i in range(a, b + 1):
            if "overlap" not in curve.flags[i]:
                curve.flags[i].append("overlap")
        if b + 1 < n and b + 1 < uncertain_from and not _continuation_clear(curve, a, b + 1, columns, stroke, cfg):
            uncertain_from = b + 1
    for i in range(uncertain_from, n):
        for code in ("identity_uncertain", "low_confidence"):
            if code not in curve.flags[i]:
                curve.flags[i].append(code)


def _slope_angle(u: np.ndarray, v: np.ndarray) -> Optional[float]:
    """Direction of a short path in degrees (pixel rows grow downwards; only differences of angles are used)."""
    if u.size < 2 or float(np.ptp(u)) == 0.0:
        return None
    return math.degrees(math.atan(float(np.polyfit(u.astype(float), v.astype(float), 1)[0])))


def _entering_angle(u: np.ndarray, v: np.ndarray, at: float) -> Optional[float]:
    """Direction of the path before a contact, carried to column ``at``: a quadratic fit keeps the bending of a peak
    flank, a straight fit is used when too few points are known for a curvature."""
    if u.size < 2 or float(np.ptp(u)) == 0.0:
        return None
    if u.size >= 6:
        c2, c1, _ = np.polyfit(u.astype(float), v.astype(float), 2)
        slope_end = 2.0 * float(c2) * float(u[-1]) + float(c1)
        slope_at = 2.0 * float(c2) * at + float(c1)
        # the carried slope may not turn the path by more than 90 degrees from its last measured direction
        if np.sign(slope_at) == np.sign(slope_end) or abs(slope_end) < 1e-9:
            return math.degrees(math.atan(slope_at))
        return math.degrees(math.atan(slope_end))
    return _slope_angle(u, v)


def _follow_run(columns: Sequence[Sequence[_Run]], u0: int, run: _Run, steps: int, stroke: float, direction: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Follow a run through touching or nearly touching runs, to the right (``direction`` 1) or left (-1)."""
    us, vs = [u0], [run.centroid]
    current = run
    for step in range(1, steps + 1):
        k = u0 + direction * step
        if not 0 <= k < len(columns):
            break
        nxt = [r for r in columns[k] if r.top <= current.bot + stroke and r.bot >= current.top - stroke]
        if not nxt:
            break
        current = min(nxt, key=lambda r: abs(r.centroid - current.centroid))
        us.append(k)
        vs.append(current.centroid)
    return np.array(us), np.array(vs)


def _continuation_clear(curve: _Curve, before: int, exit_index: int, columns: Sequence[Sequence[_Run]], stroke: float, cfg: RasterSeriesConfig) -> bool:
    """Whether the track's branch at ``exit_index`` is clearly the continuation of its path before index ``before``.

    Competing branches are the other runs of the exit column that, followed back to the left, come within
    ``rival_reach_stroke`` strokes of the track inside the contact or along the path fitted before it: a run that
    never met the track is another curve running elsewhere, not a branch of this contact. The direction before the contact is fitted on up to
    2 * ``track_history`` points and carried across the contact with its curvature; the track's branch and each
    competing branch are followed for ``track_history`` columns. The track's branch is clear when it turns from the
    carried direction by at least ``identity_angle_deg`` degrees less than every competing branch, and by no more than
    ``identity_kink_deg`` degrees in all. A branch that cannot
    be followed for two columns is a blob, not a curve, and does not compete. Without a path before the contact,
    identity starts at the contact and nothing is in doubt.
    """
    u, v = curve.u, curve.v
    k = int(u[exit_index])
    if not 0 <= k < len(columns):
        return True
    lo = max(0, before - 2 * cfg.track_history)
    hi = min(u.size, exit_index + cfg.track_history)
    # A broken line style (dashed, dash-dot, dotted) is traced in fragments: a dash or a dot alone gives no direction
    # (its end columns and caps tilt the fit; a dash-dot line crossing another at 41 degrees was read as turning by
    # 80 degrees). When the trace's line style is broken (not solid) and it has at least two gaps near the contact,
    # both directions are measured over identity_broken_span track windows of columns, which take in several dashes,
    # with a straight fit before the contact (a curvature fitted on fragments is noise, and carried across the contact
    # it turns the path arbitrarily). A solid curve with occlusion gaps keeps the short windows, which follow the
    # bending of a peak flank.
    span = cfg.identity_broken_span * cfg.track_history
    near_before = np.flatnonzero((u[:before] >= float(u[before - 1]) - span)) if before > 0 else np.array([], dtype=int)
    near_after = exit_index + np.flatnonzero(u[exit_index:] <= float(u[exit_index]) + span)
    gaps = int((np.diff(u[near_before]) > 1).sum() + (np.diff(u[near_after]) > 1).sum())
    broken = curve.line_style != "solid" and gaps >= 2
    if broken and near_before.size >= 2 and near_after.size >= 2:
        lo, hi = int(near_before[0]), int(near_after[-1]) + 1
        entering = _slope_angle(u[lo:before], v[lo:before])
    else:
        entering = _entering_angle(u[lo:before], v[lo:before], float(k))
    if entering is None:
        return True
    own = _slope_angle(u[exit_index:hi], v[exit_index:hi])
    if own is None:
        return False  # the track ends at the contact: its last points are as likely the other curve's
    own_turn = abs(own - entering)
    others = _rival_runs(columns[k], int(curve.top[exit_index]))
    if not others:
        return True  # nothing else in the exit column: there was no other branch to take
    if own_turn > cfg.identity_kink_deg:
        return False  # a turn this sharp beside other ink cannot be told from a jump onto the other branch
    reach = cfg.rival_reach_stroke * stroke
    first = int(u[lo])  # the path before the contact counts: at a crossing the track may leave the other curve's line there
    path = dict(zip(u.tolist(), v.tolist()))
    for run in others:
        back_u, back_v = _follow_run(columns, k, run, k - first, stroke, direction=-1)
        met = any(abs(bv - path[bu]) <= reach for bu, bv in zip(back_u.tolist(), back_v.tolist()) if bu in path and bu < k)
        if not met:
            continue
        ru, rv = _follow_run(columns, k, run, cfg.track_history, stroke)
        angle = _slope_angle(ru, rv)
        if angle is not None and abs(angle - entering) <= own_turn + cfg.identity_angle_deg:
            return False
    return True


# --- Lines joining symbols -----------------------------------------------------------------
#
# A line joining symbols is recognised geometrically, before anything is tracked: the straight
# chord between two symbols must be covered by ink whose centre lies on the chord. This needs no
# column-by-column tracking, so near-vertical joins are handled like any other. Ink explained by
# such chords is not data: it is taken out before curves are traced, and the symbols record that
# they are joined. A chain whose both ends carry on past their last symbols is a line through the
# symbols (a fit or a trace), not a join, and is left alone.


@dataclass
class _Chord:
    a: int
    b: int
    layer: str
    cover: float
    style: str
    bow: float = 0.0  # signed offset of the ink from the chord halfway along it, positive to the left of a -> b


def _outline_radius(marker: _Marker, angle: float) -> float:
    """Distance from the symbol centre to its outline in a direction (radians, v downward)."""
    if marker.outline is None:
        return marker.diameter / 2.0
    n = marker.outline.size
    index = (angle % (2.0 * math.pi)) * n / (2.0 * math.pi)
    low = int(math.floor(index)) % n
    return float(marker.outline[low] * (1.0 - (index - math.floor(index))) + marker.outline[(low + 1) % n] * (index - math.floor(index)))


def _chord_samples(
    start_uv: np.ndarray, direction: np.ndarray, from_s: float, to_s: float, ink: np.ndarray, hidden: np.ndarray, stroke: float, cfg: RasterSeriesConfig, extra_tol: float = 0.0
) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Along a straight piece: whether ink is centred on it at each sample, whether the sample can be seen, and the signed ink offset."""
    samples = np.arange(from_s, to_s, 1.0)
    if samples.size < 2:
        return None
    ux, uy = float(direction[0]), float(direction[1])
    tol = max(cfg.connector_tol_px, cfg.connector_tol_stroke * stroke) + extra_tol
    search = max(cfg.connector_search_stroke * stroke, tol + 1.0)
    offsets = np.arange(-search, search + 0.25, 0.5)
    base_x = start_uv[0] + samples * ux
    base_y = start_uv[1] + samples * uy
    cols = np.rint(base_x[:, None] - uy * offsets[None, :]).astype(int)
    rows = np.rint(base_y[:, None] + ux * offsets[None, :]).astype(int)
    height, width = ink.shape
    inside = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
    profile = np.zeros(rows.shape, dtype=bool)
    profile[inside] = ink[rows[inside], cols[inside]]
    counts = profile.sum(axis=1)
    offset = (profile * offsets[None, :]).sum(axis=1) / np.maximum(counts, 1)
    on = (counts > 0) & (np.abs(offset) <= tol)
    centre_c = np.clip(np.rint(base_x).astype(int), 0, width - 1)
    centre_r = np.clip(np.rint(base_y).astype(int), 0, height - 1)
    visible = ~hidden[centre_r, centre_c]
    return on, visible, offset


def _chord_style(on: np.ndarray, visible: np.ndarray, stroke: float, cfg: RasterSeriesConfig) -> Optional[tuple[float, str]]:
    """Covered share and line style of a chord; None when it is not a join."""
    n_visible = int(visible.sum())
    if n_visible < cfg.connector_min_visible_px or float(np.mean(~visible)) > cfg.connector_max_hidden:
        return None
    cover = float(np.mean(on[visible]))
    if cover >= cfg.connector_min_cover:
        return cover, "solid"
    if cover < cfg.connector_dash_cover:
        return None
    seen = np.where(visible, on, True)
    runs = _bands(seen)
    if len(runs) < cfg.connector_dash_min_runs:
        return None
    inner = seen[runs[0][0] : runs[-1][1]]
    gaps = [b - a for a, b in _bands(~inner)]
    if not gaps or max(gaps) > cfg.connector_dash_max_gap * stroke:
        return None
    lengths = [b - a for a, b in runs]
    return cover, ("dotted" if float(np.median(lengths)) <= 2.5 * max(stroke, 1.0) else "dashed")


def _candidate_pairs(points: np.ndarray, cfg: RasterSeriesConfig, limit: float) -> list[tuple[int, int]]:
    """Index pairs of nearby symbols, each with up to a fixed number of nearest neighbours."""
    n = points.shape[0]
    if n < 2:
        return []
    k = min(cfg.connector_neighbours + 1, n)
    _, nearest = cKDTree(points).query(points, k=k)
    pairs: set[tuple[int, int]] = set()
    for i in range(n):
        for j in np.atleast_1d(nearest[i]):
            j = int(j)
            if j != i and float(np.linalg.norm(points[i] - points[j])) <= limit:
                pairs.add((min(i, j), max(i, j)))
    return sorted(pairs)


def _end_offset(on: np.ndarray, visible: np.ndarray, offset: np.ndarray, from_start: bool, count: int) -> Optional[float]:
    """Median signed distance of the ink from the chord next to one of its ends."""
    good = np.flatnonzero(on & visible)
    if good.size == 0:
        return None
    chosen = good[: count] if from_start else good[-count:]
    return float(np.median(offset[chosen]))


def _end_tolerance(marker: _Marker, stroke: float, cfg: RasterSeriesConfig) -> float:
    """How far the ink may miss a symbol centre beside it; a triangle's centre depends on the drawing program."""
    base = max(cfg.connector_end_tol_px, cfg.connector_end_tol_stroke * stroke)
    return max(base, 0.35 * marker.scale) if marker.shape in ("triangle_up", "triangle_down") else base


def _different_series(a: _Marker, b: _Marker, cfg: RasterSeriesConfig) -> bool:
    """A line does not join two symbols of clearly different shape or fill."""
    if a.scores is None or b.scores is None or not a.shape_trusted or not b.shape_trusted:
        return False
    confident = a.scores[a.shape] <= cfg.chain_confident_cost and b.scores[b.shape] <= cfg.chain_confident_cost
    return confident and (a.shape != b.shape or a.filled != b.filled)


def _reference_points(marker: _Marker) -> list[tuple[float, float]]:
    """Points a line may pass through: the symbol centre, and for triangles also the centroid, which some programs use."""
    points = [(marker.u, marker.v)]
    if marker.shape == "triangle_up":
        points.append((marker.u, marker.v + marker.scale / 3.0))
    elif marker.shape == "triangle_down":
        points.append((marker.u, marker.v - marker.scale / 3.0))
    return points


def _evaluate_chord(
    markers: list[_Marker], a: int, b: int, ink: np.ndarray, hidden: np.ndarray, stroke: float, cfg: RasterSeriesConfig
) -> Optional[tuple[float, str, float]]:
    """Whether the straight chord between two symbols carries a line that actually goes through both centres."""
    if _different_series(markers[a], markers[b], cfg):
        return None
    best: Optional[tuple[float, str, float]] = None
    for pa_xy in _reference_points(markers[a]):
        for pb_xy in _reference_points(markers[b]):
            verdict = _evaluate_chord_at(np.array(pa_xy), np.array(pb_xy), markers[a], markers[b], ink, hidden, stroke, cfg)
            if verdict is not None and (best is None or verdict[0] > best[0]):
                best = verdict
    return best


def _evaluate_chord_at(
    pa: np.ndarray, pb: np.ndarray, marker_a: _Marker, marker_b: _Marker, ink: np.ndarray, hidden: np.ndarray, stroke: float, cfg: RasterSeriesConfig
) -> Optional[tuple[float, str, float]]:
    """Coverage, style and bow of the chord between two given points; None when it carries no line through them."""
    delta = pb - pa
    length = float(np.linalg.norm(delta))
    if length <= 0.0:
        return None
    direction = delta / length
    angle = math.atan2(direction[1], direction[0])
    start = _outline_radius(marker_a, angle) + cfg.connector_margin_px
    stop = length - _outline_radius(marker_b, angle + math.pi) - cfg.connector_margin_px
    if stop - start < cfg.connector_min_visible_px:
        return None
    # Programs differ in the point of a triangle that sits on the data: the join may run a little beside the centre of its box.
    extra = max((cfg.connector_triangle_tol * m.scale for m in (marker_a, marker_b) if m.shape in ("triangle_up", "triangle_down")), default=0.0)
    evidence = _chord_samples(pa, direction, start, stop, ink, hidden, stroke, cfg, extra)
    if evidence is None:
        return None
    on, visible, offset = evidence
    style = _chord_style(on, visible, stroke, cfg)
    if style is None:
        return None
    # A fit line near a symbol centre misses it by the scatter of the data; a joining line goes through it.
    count = int(cfg.connector_end_samples)
    for marker, from_start in ((marker_a, True), (marker_b, False)):
        if marker.occluded or marker.truncated or marker.merged:
            continue
        miss = _end_offset(on, visible, offset, from_start, count)
        if miss is not None and abs(miss) > _end_tolerance(marker, stroke, cfg):
            return None
    n = on.size
    middle = (np.arange(n) >= n / 3.0) & (np.arange(n) <= 2.0 * n / 3.0) & on & visible
    start_miss = _end_offset(on, visible, offset, True, count)
    stop_miss = _end_offset(on, visible, offset, False, count)
    bow = 0.0
    if int(middle.sum()) >= 3 and start_miss is not None and stop_miss is not None:
        bow = float(np.median(offset[middle])) - 0.5 * (start_miss + stop_miss)
    return (style[0], style[1], bow)


def _prune_shortcuts(chords: list[_Chord], markers: list[_Marker], cfg: RasterSeriesConfig) -> list[_Chord]:
    """Drop a chord that merely runs through a third symbol joined to both its ends."""
    by_pair = {(min(c.a, c.b), max(c.a, c.b)): c for c in chords}
    neighbours: dict[int, set[int]] = {}
    for c in chords:
        neighbours.setdefault(c.a, set()).add(c.b)
        neighbours.setdefault(c.b, set()).add(c.a)
    kept: list[_Chord] = []
    for c in sorted(chords, key=lambda ch: (-math.hypot(markers[ch.a].u - markers[ch.b].u, markers[ch.a].v - markers[ch.b].v), ch.a, ch.b)):
        pa = np.array([markers[c.a].u, markers[c.a].v])
        pb = np.array([markers[c.b].u, markers[c.b].v])
        d = pb - pa
        length2 = float(d @ d)
        shortcut = False
        for mid in neighbours.get(c.a, set()) & neighbours.get(c.b, set()):
            if (min(c.a, mid), max(c.a, mid)) not in by_pair or (min(c.b, mid), max(c.b, mid)) not in by_pair:
                continue
            pm = np.array([markers[mid].u, markers[mid].v])
            t = float((pm - pa) @ d) / max(length2, 1e-9)
            if 0.0 < t < 1.0 and float(np.linalg.norm(pa + t * d - pm)) <= 0.5 * markers[mid].diameter + 2.0:
                shortcut = True
                break
        if shortcut:
            neighbours[c.a].discard(c.b)
            neighbours[c.b].discard(c.a)
            by_pair.pop((min(c.a, c.b), max(c.a, c.b)), None)
        else:
            kept.append(c)
    return kept


def _continues_past(markers: list[_Marker], leaf: int, other: int, ink: np.ndarray, hidden: np.ndarray, stroke: float, cfg: RasterSeriesConfig) -> bool:
    """Whether ink runs on beyond a chain's last symbol along the chord's direction."""
    pa = np.array([markers[other].u, markers[other].v])
    pb = np.array([markers[leaf].u, markers[leaf].v])
    delta = pb - pa
    length = float(np.linalg.norm(delta))
    if length <= 0.0:
        return False
    direction = delta / length
    angle = math.atan2(direction[1], direction[0])
    start = length + _outline_radius(markers[leaf], angle) + cfg.connector_margin_px
    stop = start + cfg.connector_extend_diam * markers[leaf].diameter
    evidence = _chord_samples(pa, direction, start, stop, ink, hidden, stroke, cfg)
    if evidence is None:
        return False
    on, visible, _ = evidence
    if int(visible.sum()) < 0.5 * visible.size:
        return False
    return float(np.mean(on[visible])) >= cfg.connector_extend_cover


def _chain_is_smooth_curve(chords: Sequence[_Chord], markers: list[_Marker], stroke: float, cfg: RasterSeriesConfig) -> bool:
    """A chain whose ink bows the same way between all its symbols is one smooth curve (a fit), not straight pieces joined at symbols."""
    if len(chords) < 2:
        return False
    # Orient the bow of every chord along the chain, as seen moving in the direction of increasing index along the chain.
    adjacency: dict[int, list[_Chord]] = {}
    for c in chords:
        adjacency.setdefault(c.a, []).append(c)
        adjacency.setdefault(c.b, []).append(c)
    start = min((i for i in adjacency if len(adjacency[i]) == 1), default=min(adjacency))
    seen: set[int] = set()
    signed: list[float] = []
    current = start
    while True:
        nexts = [c for c in adjacency[current] if id(c) not in seen]
        if not nexts:
            break
        c = nexts[0]
        seen.add(id(c))
        following = c.b if c.a == current else c.a
        signed.append(c.bow if c.a == current else -c.bow)
        current = following
    if len(signed) < 2:
        return False
    values = np.array(signed)
    limit = max(cfg.connector_bow_px, cfg.connector_bow_stroke * stroke)
    if float(np.median(np.abs(values))) < limit:
        return False
    sign = np.sign(np.median(values))
    return sign != 0.0 and float(np.mean(np.sign(values) == sign)) >= cfg.connector_bow_share


def _chord_erase_mask(chords: Sequence[_Chord], markers: list[_Marker], shape: tuple[int, int], stroke: float, cfg: RasterSeriesConfig) -> np.ndarray:
    """Pixels close enough to accepted chords to be the joining line; the corridor widens at triangles."""
    base = max(cfg.connector_erase_px, cfg.connector_erase_stroke * stroke)
    by_width: dict[float, list[_Chord]] = {}
    for c in chords:
        extra = max((cfg.connector_triangle_tol * m.scale for m in (markers[c.a], markers[c.b]) if m.shape in ("triangle_up", "triangle_down")), default=0.0)
        by_width.setdefault(round(base + extra, 1), []).append(c)
    out = np.zeros(shape, dtype=bool)
    for width, items in by_width.items():
        drawn = _draw_chords(items, markers, shape)
        out |= ndi.distance_transform_edt(~drawn) <= width
    return out


def _draw_chords(chords: Sequence[_Chord], markers: list[_Marker], shape: tuple[int, int]) -> np.ndarray:
    """Rasterize the chords as one-pixel centre lines."""
    drawn = np.zeros(shape, dtype=bool)
    for c in chords:
        pa, pb = markers[c.a], markers[c.b]
        n = int(math.ceil(math.hypot(pb.u - pa.u, pb.v - pa.v) * 2.0)) + 1
        rows = np.clip(np.rint(np.linspace(pa.v, pb.v, n)).astype(int), 0, shape[0] - 1)
        cols = np.clip(np.rint(np.linspace(pa.u, pb.u, n)).astype(int), 0, shape[1] - 1)
        drawn[rows, cols] = True
    return drawn


def _chain_has_sharp_kinks(chords: Sequence[_Chord], markers: list[_Marker], cfg: RasterSeriesConfig) -> bool:
    """Whether a chain visibly turns at its interior symbols, as a polyline joining them does."""
    adjacency: dict[int, list[_Chord]] = {}
    for c in chords:
        adjacency.setdefault(c.a, []).append(c)
        adjacency.setdefault(c.b, []).append(c)
    turns: list[float] = []
    for node, items in adjacency.items():
        if len(items) != 2:
            continue
        first, second = items[0], items[1]
        p = markers[node]
        a = markers[first.b if first.a == node else first.a]
        b = markers[second.b if second.a == node else second.a]
        turn = abs(math.remainder(math.atan2(p.v - a.v, p.u - a.u) - math.atan2(b.v - p.v, b.u - p.u), 2.0 * math.pi))
        turns.append(math.degrees(turn))
    if not turns:
        return False
    return float(np.mean(np.array(turns) >= cfg.connector_kink_deg)) >= cfg.line_kink_fraction


def _legend_says_line(layer: _Layer, legend: Sequence[_LegendEntry], cfg: RasterSeriesConfig) -> bool:
    """Whether the legend names a line of this colour that has no symbol in its key: a fit or a trace, not a join."""
    for entry in legend:
        if entry.marker_shape is None and entry.line_style is not None and _colour_distance(entry.rgb, layer.rgb) <= cfg.legend_colour_tol:
            return True
    return False


def _find_connectors(roi: _Roi, layers: Sequence[_Layer], found: dict[str, _LayerMarkers], markers: list[_Marker], legend: Sequence[_LegendEntry], cfg: RasterSeriesConfig) -> list[_Chord]:
    """Find the lines joining symbols; record them on the symbols and on their layer's ``connector`` mask."""
    for layer in layers:
        if found[layer.key].connector is None:
            found[layer.key].connector = np.zeros(roi.shape, dtype=bool)
    n = len(markers)
    accepted: list[_Chord] = []
    if n < 2:
        return accepted
    points = np.array([[m.u, m.v] for m in markers])
    symbols = np.zeros(roi.shape, dtype=bool)
    for m in markers:
        t, b, l, r = m.bbox
        symbols[t:b, l:r] |= m.mask
    near_symbols = ndi.distance_transform_edt(~symbols) <= 1.0 if symbols.any() else symbols
    limit = cfg.connector_max_frac * max(roi.shape)
    guides = roi.guides if roi.guides is not None else np.zeros(roi.shape, dtype=bool)
    # Lines of the same colour as their symbols
    for layer in layers:
        idx = [i for i, m in enumerate(markers) if m.layer == layer.key]
        if len(idx) < 2:
            continue
        stroke = found[layer.key].stroke or _ridge_width(layer.mask)
        # Ink removed as a straight guide is still ink: a near-vertical critical line may have been taken out as a guide.
        ink = layer.mask | guides
        hidden = (roi.blocked & ~guides) | (roi.ink & ~layer.mask) | near_symbols
        legend_line = _legend_says_line(layer, legend, cfg)
        chords: list[_Chord] = []
        for ia, ib in _candidate_pairs(points[idx], cfg, limit):
            verdict = _evaluate_chord(markers, idx[ia], idx[ib], ink, hidden, stroke, cfg)
            if verdict is not None:
                chords.append(_Chord(idx[ia], idx[ib], layer.key, verdict[0], verdict[1], verdict[2]))
        if not chords:
            continue
        chords = _prune_shortcuts(chords, markers, cfg)
        degree: dict[int, list[int]] = {}
        for c in chords:
            degree.setdefault(c.a, []).append(c.b)
            degree.setdefault(c.b, []).append(c.a)
        parent = {i: i for i in degree}

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for c in chords:
            parent[find(c.a)] = find(c.b)
        components: dict[int, list[int]] = {}
        for i in degree:
            components.setdefault(find(i), []).append(i)
        rejected: set[int] = set()
        for root, members in sorted(components.items()):
            leaves = [i for i in members if len(degree[i]) == 1]
            if len(leaves) >= 2 and all(_continues_past(markers, leaf, degree[leaf][0], ink, hidden, stroke, cfg) for leaf in leaves):
                rejected.add(root)
            elif _chain_is_smooth_curve([c for c in chords if find(c.a) == root], markers, stroke, cfg):
                rejected.add(root)
            elif legend_line and not _chain_has_sharp_kinks([c for c in chords if find(c.a) == root], markers, cfg):
                rejected.add(root)
        chosen = [c for c in chords if find(c.a) not in rejected]
        accepted.extend(chosen)
        if chosen:
            found[layer.key].connector |= _chord_erase_mask(chosen, markers, roi.shape, stroke, cfg) & layer.mask
    # Lines of another colour than their symbols: only chains that clearly follow a run of symbols
    joined = {(min(c.a, c.b), max(c.a, c.b)) for c in accepted}
    for layer in layers:
        idx = [i for i, m in enumerate(markers) if m.layer == layer.key]
        if len(idx) < 2:
            continue
        for ink_layer in layers:
            if ink_layer.key == layer.key:
                continue
            stroke = found[ink_layer.key].stroke or _ridge_width(ink_layer.mask)
            hidden = roi.blocked | (roi.ink & ~ink_layer.mask) | near_symbols
            cross: list[_Chord] = []
            for ia, ib in _candidate_pairs(points[idx], cfg, limit):
                a, b = idx[ia], idx[ib]
                if (min(a, b), max(a, b)) in joined:
                    continue
                verdict = _evaluate_chord(markers, a, b, ink_layer.mask, hidden, stroke, cfg)
                if verdict is not None and verdict[1] == "solid":
                    cross.append(_Chord(a, b, ink_layer.key, verdict[0], verdict[1], verdict[2]))
            if not cross:
                continue
            cross = _prune_shortcuts(cross, markers, cfg)
            parent = {i: i for c in cross for i in (c.a, c.b)}

            def find2(x: int) -> int:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            for c in cross:
                parent[find2(c.a)] = find2(c.b)
            size: dict[int, int] = {}
            for i in parent:
                size[find2(i)] = size.get(find2(i), 0) + 1
            # A line of another colour joins symbols only when it visibly turns at them; a smooth one is a fit drawn over the data.
            chains: dict[int, list[_Chord]] = {}
            for c in cross:
                chains.setdefault(find2(c.a), []).append(c)
            chosen = [
                c for root, items in sorted(chains.items()) if size[root] >= cfg.connector_min_chain_cross and _chain_has_sharp_kinks(items, markers, cfg)
                for c in items
            ]
            accepted.extend(chosen)
            if chosen:
                found[ink_layer.key].connector |= _chord_erase_mask(chosen, markers, roi.shape, stroke, cfg) & ink_layer.mask
    for c in accepted:
        angle = math.atan2(markers[c.b].v - markers[c.a].v, markers[c.b].u - markers[c.a].u)
        markers[c.a].links.append((c.b, angle, c.cover))
        markers[c.b].links.append((c.a, angle + math.pi, c.cover))
    return accepted


def _drop_duplicate_symbols(found: dict[str, _LayerMarkers], cfg: RasterSeriesConfig) -> None:
    """A symbol seen in two colour layers (a dark outline with a coloured face, for example) counts once."""
    entries = [(key, i) for key, item in sorted(found.items()) for i in range(len(item.markers))]
    if len(entries) < 2:
        return
    points = np.array([[found[k].markers[i].u, found[k].markers[i].v] for k, i in entries])
    drop: dict[str, set[int]] = {}
    for a, b in sorted(cKDTree(points).query_pairs(max(float(np.median([found[k].markers[i].diameter for k, i in entries])), 1.0))):
        ka, ia = entries[a]
        kb, ib = entries[b]
        if ka == kb or ia in drop.get(ka, set()) or ib in drop.get(kb, set()):
            continue
        ma, mb = found[ka].markers[ia], found[kb].markers[ib]
        if math.hypot(ma.u - mb.u, ma.v - mb.v) > cfg.dedup_diameter * min(ma.diameter, mb.diameter):
            continue
        quality_a = (ma.shape_trusted, ka != "neutral", float(ma.mask.sum()))
        quality_b = (mb.shape_trusted, kb != "neutral", float(mb.mask.sum()))
        loser_key, loser_i = (kb, ib) if quality_a >= quality_b else (ka, ia)
        drop.setdefault(loser_key, set()).add(loser_i)
    for key, indices in drop.items():
        found[key].markers = [m for i, m in enumerate(found[key].markers) if i not in indices]


# --- Lines against markers ----------------------------------------------------------


def _smooth_rms(u: np.ndarray, v: np.ndarray) -> float:
    """Smallest RMS of a low-order polynomial fit to a curve."""
    best = math.inf
    for degree in (1, 2, 3):
        if u.size > degree + 1:
            x = (u - u.mean()) / max(float(np.ptp(u)), 1.0)
            coeff = np.polyfit(x, v, degree)
            best = min(best, float(np.sqrt(np.mean((v - np.polyval(coeff, x)) ** 2))))
    return best


def _local_slope(u: np.ndarray, v: np.ndarray, left: float, right: float) -> Optional[float]:
    """Least-squares slope of the points with ``left <= u <= right``."""
    inside = (u >= left) & (u <= right)
    if int(inside.sum()) < 3:
        return None
    return float(np.polyfit(u[inside], v[inside], 1)[0])


def _curve_row_at(curve: _Curve, u: float) -> float:
    """Row of a curve at a column, extending the end segments linearly just beyond its span."""
    if u < curve.u[0] or u > curve.u[-1]:
        n = min(curve.u.size, 12)
        ends = (curve.u[:n], curve.v[:n]) if u < curve.u[0] else (curve.u[-n:], curve.v[-n:])
        slope = float(np.polyfit(ends[0].astype(float), ends[1], 1)[0]) if n >= 2 else 0.0
        anchor_u, anchor_v = (curve.u[0], curve.v[0]) if u < curve.u[0] else (curve.u[-1], curve.v[-1])
        return float(anchor_v + slope * (u - float(anchor_u)))
    return float(np.interp(u, curve.u, curve.v))


def _curve_distance(curve: _Curve, marker: _Marker) -> float:
    """Distance from a symbol centre to a curve: to its nearby samples, or down the column when the curve has a gap there.

    On a steep curve the vertical distance overstates how far a symbol is from the line.
    """
    near = np.abs(curve.u - marker.u) <= 3.0 * marker.diameter
    direct = float(np.min(np.hypot(curve.u[near] - marker.u, curve.v[near] - marker.v))) if near.any() else math.inf
    return min(direct, abs(_curve_row_at(curve, marker.u) - marker.v))


def _markers_on_curve(curve: _Curve, markers: list[_Marker], cfg: RasterSeriesConfig) -> list[_Marker]:
    """Markers within reach of the curve's span that the curve passes through."""
    on: list[_Marker] = []
    for m in markers:
        if not curve.u[0] - m.diameter <= m.u <= curve.u[-1] + m.diameter:
            continue
        reach = cfg.line_on_marker_radius * m.diameter / 2.0 + curve.stroke_true
        if _curve_distance(curve, m) <= reach:
            on.append(m)
    return on


def _ends_at_markers(curve: _Curve, markers: list[_Marker], cfg: RasterSeriesConfig) -> bool:
    """Whether a line starts and ends at the outermost markers it passes through."""
    first = min(markers, key=lambda m: m.u)
    last = max(markers, key=lambda m: m.u)
    margin = cfg.line_end_margin * max(first.diameter, last.diameter)
    return abs(float(curve.u[0]) - first.u) <= margin and abs(float(curve.u[-1]) - last.u) <= margin


def _has_kinks(markers: list[_Marker], u: np.ndarray, v: np.ndarray, cfg: RasterSeriesConfig) -> tuple[int, int]:
    """Count markers where the joined line turns a corner; returns (kinks, markers tested).

    A smooth curve also changes slope across a marker, so the change across the marker must
    exceed the change measured over the same distance on one side of it.
    """
    kinks = tested = 0
    for m in markers:
        radius = m.diameter / 2.0
        near_v = np.abs(v - m.v) <= 6.0 * radius
        uu, vv = u[near_v], v[near_v]
        left = _local_slope(uu, vv, m.u - 3.5 * radius, m.u - 1.2 * radius)
        right = _local_slope(uu, vv, m.u + 1.2 * radius, m.u + 3.5 * radius)
        if left is None or right is None:
            continue
        tested += 1
        across = abs(right - left)
        far_left = _local_slope(uu, vv, m.u - 6.0 * radius, m.u - 3.5 * radius)
        far_right = _local_slope(uu, vv, m.u + 3.5 * radius, m.u + 6.0 * radius)
        beside = max(abs(left - far_left) if far_left is not None else 0.0, abs(right - far_right) if far_right is not None else 0.0)
        if across >= cfg.line_kink_slope and across >= cfg.line_kink_ratio * beside:
            kinks += 1
    return kinks, tested


def _classify_lines(curves: list[_Curve], groups: list[_MarkerGroup], cfg: RasterSeriesConfig) -> list[tuple[str, bool]]:
    """Series type of every traced line given the markers around it, and whether it is uncertain.

    Lines whose symbols were joined by straight chords never get here: their ink was removed
    before tracing. What is left is judged by whether it runs through symbol centres.
    """
    results: list[tuple[str, bool]] = [("continuous_curve", False)] * len(curves)
    ordered_groups = sorted(groups, key=lambda g: (-len(g.markers), g.layer.key, g.markers[0].u))
    remaining = list(range(len(curves)))
    for group in ordered_groups:
        associated: list[tuple[int, list[_Marker]]] = []
        for ci in remaining:
            on = _markers_on_curve(curves[ci], group.markers, cfg)
            ends_there = len(on) >= 2 and _ends_at_markers(curves[ci], on, cfg)
            if ends_there and (curves[ci].layer.key == group.layer.key or len(on) >= 3):
                associated.append((ci, on))
        if not associated:
            continue
        joined: dict[int, _Marker] = {id(m): m for _, on in associated for m in on}
        union_u = np.concatenate([curves[ci].u for ci, _ in associated]).astype(float)
        union_v = np.concatenate([curves[ci].v for ci, _ in associated])
        order = np.argsort(union_u, kind="stable")
        kinks, tested = _has_kinks(list(joined.values()), union_u[order], union_v[order], cfg)
        through = np.array([_curve_row_at(curves[ci], m.u) - m.v for ci, on in associated for m in on])
        radius = float(np.median([m.diameter for m in joined.values()])) / 2.0
        exact = float(np.sqrt(np.mean(through**2))) <= max(cfg.line_exact_px, cfg.line_exact_radius * radius)
        kinked = tested >= 2 and kinks >= cfg.line_kink_fraction * tested
        straight = _smooth_rms(union_u[order], union_v[order]) <= max(cfg.line_tol_px, cfg.line_tol_stroke * max(curves[ci].stroke_true for ci, _ in associated))
        same_colour = all(curves[ci].layer.key == group.layer.key for ci, _ in associated)
        if kinked or (exact and straight and same_colour) or (tested < 2 and same_colour):
            kind, uncertain = "connecting_line", False
            group.joined_by = group.joined_by or _dominant_style([curves[ci] for ci, _ in associated])
            group.fit_uncertain = group.fit_uncertain or (exact and not kinked)
        else:
            kind, uncertain = "fitted_line", True
            group.fit_uncertain = True
        for ci, _ in associated:
            results[ci] = (kind, uncertain)
            remaining.remove(ci)
    all_markers = [m for g in groups for m in g.markers]
    for ci in remaining:
        curve = curves[ci]
        if curve.u.size < 3:
            continue
        same_layer = [m for g in groups if g.layer.key == curve.layer.key for m in g.markers]
        reference = same_layer if len(same_layer) >= cfg.marker_min_count and _symbols_near(curve, same_layer, cfg) else all_markers
        if len(reference) >= cfg.marker_min_count and _is_marker_chain_piece(curve, reference, cfg):
            results[ci] = ("connecting_line", False)
            continue
        if len(reference) >= cfg.marker_min_count and _runs_through_symbols(curve, reference, cfg):
            # Not a dense trace: a line drawn through or along the symbols. Without visible kinks it may be a fit.
            kinks, tested = _has_kinks(reference, curve.u.astype(float), curve.v, cfg)
            kinked = tested >= 2 and kinks >= cfg.line_kink_fraction * tested
            results[ci] = ("connecting_line", False) if kinked else ("fitted_line", True)
            continue
        if len(reference) >= cfg.marker_min_count and _too_short_for_trace(curve, cfg):
            results[ci] = ("connecting_line", False)
            continue
        near = [m for m in all_markers if curve.u[0] <= m.u <= curve.u[-1]]
        tol = max(cfg.line_tol_px, cfg.line_tol_stroke * curve.stroke_true)
        if len(near) >= 3 and _smooth_rms(curve.u.astype(float), curve.v) <= tol:
            results[ci] = ("fitted_line", False)
    return results


def _runs_through_symbols(curve: _Curve, markers: list[_Marker], cfg: RasterSeriesConfig) -> bool:
    """Whether a curve follows the symbols in its span, or at least most of them, rather than being an independent dense trace."""
    inside = [m for m in markers if curve.u[0] - m.diameter <= m.u <= curve.u[-1] + m.diameter]
    close = [m for m in inside if _curve_distance(curve, m) <= cfg.line_explained_reach * m.diameter]
    if len(close) < cfg.marker_min_count:
        return False
    # A smooth line through points (often hand-drawn) passes within one symbol radius, even where it misses the centre.
    on = [m for m in close if _curve_distance(curve, m) <= m.diameter / 2.0 + curve.stroke_true]
    return len(on) >= cfg.marker_min_count and len(on) >= cfg.line_explained_share * len(close)


def _symbols_near(curve: _Curve, markers: list[_Marker], cfg: RasterSeriesConfig) -> bool:
    """Whether any symbol lies close to a curve's path inside its span."""
    return any(
        curve.u[0] - m.diameter <= m.u <= curve.u[-1] + m.diameter and _curve_distance(curve, m) <= cfg.line_explained_reach * m.diameter
        for m in markers
    )


def _too_short_for_trace(curve: _Curve, cfg: RasterSeriesConfig) -> bool:
    """A line fragment too short to be a dense trace, in a plot of discrete symbols."""
    width = curve.layer.mask.shape[1]
    span = float(curve.u[-1] - curve.u[0] + 1)
    return span <= cfg.line_short_trace_frac * width


def _is_marker_chain_piece(curve: _Curve, markers: list[_Marker], cfg: RasterSeriesConfig) -> bool:
    """Whether a short line piece belongs to the lines joining symbols: both ends beside symbols, or one end if it is straight."""
    width = curve.layer.mask.shape[1]
    span = float(curve.u[-1] - curve.u[0])
    if span > cfg.line_piece_max_frac * width:
        return False
    reach = cfg.line_piece_reach * float(np.median([m.diameter for m in markers]))
    centres = np.array([[m.u, m.v] for m in markers])
    start = np.array([float(curve.u[0]), float(curve.v[0])])
    end = np.array([float(curve.u[-1]), float(curve.v[-1])])
    near_start = bool((np.linalg.norm(centres - start, axis=1) <= reach).any())
    near_end = bool((np.linalg.norm(centres - end, axis=1) <= reach).any())
    if near_start and near_end:
        return True
    if not (near_start or near_end):
        return False
    return _smooth_rms(curve.u.astype(float), curve.v) <= max(cfg.line_tol_px, cfg.line_tol_stroke * curve.stroke_true)


def _mark_joined_groups(groups: list[_MarkerGroup], chords: Sequence[_Chord], markers: list[_Marker], cfg: RasterSeriesConfig) -> None:
    """Record on each group whether its symbols are joined by a line, and in which style."""
    if not chords:
        return
    group_of = {id(m): k for k, group in enumerate(groups) for m in group.markers}
    for k, group in enumerate(groups):
        linked: set[int] = set()
        styles: dict[str, int] = {}
        for c in chords:
            if group_of.get(id(markers[c.a])) == k and group_of.get(id(markers[c.b])) == k:
                linked.update((id(markers[c.a]), id(markers[c.b])))
                styles[c.style] = styles.get(c.style, 0) + 1
        if styles and len(linked) >= cfg.connector_group_share * len(group.markers):
            group.joined_by = max(sorted(styles), key=lambda name: styles[name])


def _dominant_style(curves: list[_Curve]) -> str:
    """Line style covering most points among several curves."""
    counts: dict[str, int] = {}
    for c in curves:
        counts[c.line_style] = counts.get(c.line_style, 0) + c.u.size
    return max(sorted(counts), key=lambda k: counts[k])


# --- Legends ------------------------------------------------------------------------


def _deduplicate(tokens: Sequence[TextToken], cfg: RasterSeriesConfig) -> list[TextToken]:
    """Drop tokens that repeat a better token at nearly the same place (text-layer and OCR copies of a word)."""
    kept: list[TextToken] = []
    for token in sorted(tokens, key=lambda t: (-t.conf, t.bbox, t.text)):
        duplicate = False
        for other in kept:
            overlap_x = min(token.bbox[2], other.bbox[2]) - max(token.bbox[0], other.bbox[0])
            overlap_y = min(token.bbox[3], other.bbox[3]) - max(token.bbox[1], other.bbox[1])
            area = max((token.bbox[2] - token.bbox[0]) * (token.bbox[3] - token.bbox[1]), 1.0)
            if overlap_x > 0 and overlap_y > 0 and overlap_x * overlap_y >= cfg.token_duplicate_iou * area:
                duplicate = True
                break
        if not duplicate:
            kept.append(token)
    return kept


def _text_lines(tokens: Sequence[TextToken], cfg: RasterSeriesConfig) -> list[list[TextToken]]:
    """Group upright tokens into reading lines."""
    usable = (t for t in tokens if t.rotation == 0 and t.conf >= cfg.legend_min_conf and t.text.strip())
    items = sorted(usable, key=lambda t: (t.bbox[1] + t.bbox[3], t.bbox[0]))
    lines: list[list[TextToken]] = []
    for token in items:
        placed = False
        for line in lines:
            box = line[-1].bbox
            height = max(box[3] - box[1], token.bbox[3] - token.bbox[1])
            overlap = min(box[3], token.bbox[3]) - max(box[1], token.bbox[1])
            if overlap >= 0.5 * min(box[3] - box[1], token.bbox[3] - token.bbox[1]):
                if min(max(token.bbox[0] - t.bbox[2], t.bbox[0] - token.bbox[2]) for t in line) <= 2.0 * height:
                    line.append(token)
                    placed = True
                    break
        if not placed:
            lines.append([token])
    for line in lines:
        line.sort(key=lambda t: t.bbox[0])
    return lines


def _is_key_glyph(token: TextToken) -> bool:
    """True for OCR's reading of a legend key, such as "-a-" for a line with a marker on it."""
    text = token.text.strip()
    return len(text) >= 3 and sum(ch.isalnum() for ch in text) <= 1


def _is_real_text(line: list[TextToken], cfg: RasterSeriesConfig) -> bool:
    """Reject OCR readings of plot symbols: a legend line needs several characters or a text-layer source."""
    if any(t.source == "pdf_text" for t in line):
        return True
    characters = sum(ch.isalnum() for t in line for ch in t.text)
    return characters >= cfg.legend_min_chars and max(t.conf for t in line) >= cfg.legend_real_conf


def _panel_ink(raster: FigureRaster, cfg: RasterSeriesConfig) -> np.ndarray:
    """Whole-figure ink mask used only for inspecting legend keys."""
    rgb = raster.rgb.astype(np.float64)
    paper = np.percentile(rgb.reshape(-1, 3), 90, axis=0)
    strength = (np.clip(paper - rgb, 0.0, None) / np.maximum(paper, 1.0)).max(axis=2)
    return strength >= cfg.ink_strong


def _key_region(
    line: list[TextToken], side: str, labels: np.ndarray, slices: list[tuple[slice, slice]], cfg: RasterSeriesConfig
) -> Optional[BBox]:
    """Bounding box of a key sample beside a text line, or None. A key may lie inside a garbled OCR token."""
    x0 = line[0].bbox[0]
    x1 = line[-1].bbox[2]
    y0 = min(t.bbox[1] for t in line)
    y1 = max(t.bbox[3] for t in line)
    text_h = y1 - y0
    cy = (y0 + y1) / 2.0
    if side == "left":
        left, right = x0 - cfg.legend_key_reach * text_h, x0 + cfg.legend_key_inside * (x1 - x0)
    else:
        left, right = x1 - cfg.legend_key_inside * (x1 - x0), x1 + cfg.legend_key_reach * text_h
    r0, r1 = _clip_band(cy - 0.75 * text_h, cy + 0.75 * text_h, labels.shape[0])
    c0, c1 = _clip_band(left, right, labels.shape[1])
    if r1 <= r0 or c1 <= c0:
        return None
    window = labels[r0:r1, c0:c1]
    boxes: list[BBox] = []
    for index in np.unique(window[window > 0]):
        obj = slices[index - 1]
        if obj[0].start < cy - 1.5 * text_h or obj[0].stop > cy + 1.5 * text_h or obj[1].start < c0 or obj[1].stop > c1:
            continue
        box: BBox = (float(obj[1].start), float(obj[0].start), float(obj[1].stop), float(obj[0].stop))
        width, height = box[2] - box[0], box[3] - box[1]
        line_like = width >= cfg.legend_key_min_width * text_h and height <= cfg.legend_key_max_height * text_h
        margin = cfg.legend_text_margin * text_h
        inside_text = any(
            box[0] >= t.bbox[0] - margin and box[2] <= t.bbox[2] + margin and box[1] >= t.bbox[1] - margin and box[3] <= t.bbox[3] + margin
            for t in line
        )
        if inside_text and not line_like:
            continue
        boxes.append(box)
    if not boxes:
        return None
    limit = cfg.legend_key_gap * text_h
    if side == "left":
        ordered = sorted(boxes, key=lambda b: -b[2])
        if x0 - ordered[0][2] > limit:
            return None
        chain = [ordered[0]]
        for b in ordered[1:]:
            if chain[-1][0] - b[2] <= 0.6 * text_h:
                chain.append(b)
    else:
        ordered = sorted(boxes, key=lambda b: b[0])
        if ordered[0][0] - x1 > limit:
            return None
        chain = [ordered[0]]
        for b in ordered[1:]:
            if b[0] - chain[-1][2] <= 0.6 * text_h:
                chain.append(b)
    union: BBox = (min(b[0] for b in chain), min(b[1] for b in chain), max(b[2] for b in chain), max(b[3] for b in chain))
    if union[2] - union[0] < 0.5 * text_h:
        return None
    return union if _clear_beyond_key(labels, slices, union, side, r0, r1, text_h, cfg) else None


def _clear_beyond_key(
    labels: np.ndarray, slices: list[tuple[slice, slice]], key: BBox, side: str, r0: int, r1: int, text_h: float, cfg: RasterSeriesConfig
) -> bool:
    """Whether the strip beyond a key's far end is blank; a key is an isolated sample, not part of a long mark."""
    width = cfg.legend_key_clear * text_h
    if side == "left":
        c0, c1 = _clip_band(key[0] - width, key[0] - 1, labels.shape[1])
    else:
        c0, c1 = _clip_band(key[2], key[2] + width, labels.shape[1])
    if c1 <= c0:
        return True
    limit_v, limit_h = cfg.legend_frame_height * text_h, cfg.legend_frame_width * text_h
    for index in np.unique(labels[r0:r1, c0:c1]):
        if index == 0:
            continue
        obj = slices[index - 1]
        if obj[0].stop - obj[0].start <= limit_v and obj[1].stop - obj[1].start <= limit_h:
            return False
    return True


def _describe_key(
    raster: FigureRaster, bbox: BBox, dpi: float, cfg: RasterSeriesConfig
) -> tuple[tuple[int, int, int], Optional[str], Optional[str], Optional[bool]]:
    """Colour, line style and marker shape of a legend key sample."""
    x0, y0, x1, y1 = (int(b) for b in bbox)
    patch = raster.rgb[y0:y1, x0:x1].astype(np.float64)
    paper = np.percentile(raster.rgb.reshape(-1, 3), 90, axis=0).astype(np.float64)
    absorb = np.clip(paper - patch, 0.0, None) / np.maximum(paper, 1.0)
    strength = absorb.max(axis=2)
    mask = strength >= cfg.ink_strong
    if not mask.any():
        return ((0, 0, 0), None, None, None)
    strongest = patch[strength >= np.percentile(strength[mask], 70)]
    rgb = tuple(int(round(x)) for x in np.median(strongest, axis=0))
    heights = mask.sum(axis=0)
    line_height = float(np.median(heights[heights > 0]))
    marker_shape: Optional[str] = None
    filled: Optional[bool] = None
    tall = heights >= max(2.2 * line_height, cfg.marker_min_pt * dpi / 72.0 - 1)
    if tall.any():
        bands = _bands(tall)
        c0, c1 = max(bands, key=lambda b: b[1] - b[0])
        rows = np.flatnonzero(mask[:, c0:c1].any(axis=1))
        crop = mask[rows.min() : rows.max() + 1, c0:c1]
        filled_crop = _fill_small_holes(crop, crop.size)
        marker_shape = _classify_shape(filled_crop, cfg)[0]
        filled = float(crop.sum()) / max(float(filled_crop.sum()), 1.0) >= 0.8
    row = int(np.argmax(mask.sum(axis=1)))
    middle = mask[max(row - 1, 0) : row + 2].any(axis=0)
    gaps = len(_bands(~middle[np.flatnonzero(middle).min() : np.flatnonzero(middle).max() + 1]))
    style: Optional[str]
    if marker_shape is not None and heights[~tall].size == 0:
        style = None
    elif gaps >= 2:
        pieces = [b - a for a, b in _bands(middle)]
        style = "dotted" if float(np.median(pieces)) <= 2.5 * max(line_height, 1.0) else "dashed"
    elif marker_shape is not None and (~tall & (heights > 0)).sum() < 0.3 * heights.size:
        style = None
    else:
        style = "solid"
    return (rgb, style, marker_shape, filled)


def _find_legend(raster: FigureRaster, roi: _Roi, panel: Panel, tokens: Sequence[TextToken], cfg: RasterSeriesConfig) -> list[_LegendEntry]:
    """Find legend entries (text beside a key sample), mask them and record them on the panel."""
    region = panel.bbox if panel.bbox[2] > panel.bbox[0] else panel.plot_rect
    centre_in = lambda t: region[0] <= (t.bbox[0] + t.bbox[2]) / 2.0 <= region[2] and region[1] <= (t.bbox[1] + t.bbox[3]) / 2.0 <= region[3]
    x0, y0, x1, y1 = panel.plot_rect
    in_plot = lambda t: x0 <= t.bbox[0] and t.bbox[2] <= x1 and y0 <= t.bbox[1] and t.bbox[3] <= y1
    beside_plot = lambda t: t.bbox[0] >= x1 or t.bbox[3] <= y0  # outside the plot a legend sits to the right or above, not among axis titles
    candidates = [t for t in tokens if centre_in(t) and not _is_key_glyph(t) and (in_plot(t) or (beside_plot(t) and any(ch.isalpha() for ch in t.text)))]
    lines = [line for line in _text_lines(_deduplicate(candidates, cfg), cfg) if _is_real_text(line, cfg)]
    if not lines:
        return []
    labels, _count = ndi.label(_panel_ink(raster, cfg), structure=_EIGHT)
    slices = ndi.find_objects(labels)
    entries: list[tuple[list[TextToken], str, BBox]] = []
    for line in lines:
        for side in ("left", "right"):
            key = _key_region(line, side, labels, slices, cfg)
            if key is not None:
                entries.append((line, side, key))
                break
    groups = _group_entries(entries, cfg)
    legend: list[_LegendEntry] = []
    for group in groups:
        for line, _side, key in group:
            rgb, style, shape, filled = _describe_key(raster, key, raster.dpi, cfg)
            text = " ".join(t.text for t in line).strip(_LABEL_JUNK)
            box = (min(t.bbox[0] for t in line), min(t.bbox[1] for t in line), max(t.bbox[2] for t in line), max(t.bbox[3] for t in line))
            legend.append(_LegendEntry(text, box, key, rgb, style, shape, filled))
    if legend:
        _mask_legend(roi, legend, panel)
    return legend


def _group_entries(
    entries: list[tuple[list[TextToken], str, BBox]], cfg: RasterSeriesConfig
) -> list[list[tuple[list[TextToken], str, BBox]]]:
    """Keep entries that stack with aligned keys and regular spacing; a lone entry needs a clear line sample."""
    remaining = sorted(entries, key=lambda e: (e[2][1], e[2][0]))
    groups: list[list[tuple[list[TextToken], str, BBox]]] = []
    for entry in remaining:
        text_h = max(t.bbox[3] - t.bbox[1] for t in entry[0])
        key = entry[2]
        placed = False
        for group in groups:
            last_key = group[-1][2]
            aligned = abs((key[0] + key[2]) / 2.0 - (last_key[0] + last_key[2]) / 2.0) <= cfg.legend_row_tol * text_h
            below = 0.3 * text_h <= key[1] - last_key[3] <= cfg.legend_max_spacing * text_h
            if aligned and below:
                group.append(entry)
                placed = True
                break
        if not placed:
            groups.append([entry])
    accepted: list[list[tuple[list[TextToken], str, BBox]]] = []
    for group in groups:
        if len(group) >= 2:
            spacings = np.diff([e[2][1] for e in group])
            if spacings.size < 2 or float(spacings.max()) <= cfg.legend_spacing_ratio * float(spacings.min()) or _skips_whole_rows(spacings, cfg):
                accepted.append(group)
            continue
        text_h = max(t.bbox[3] - t.bbox[1] for t in group[0][0])
        key = group[0][2]
        if key[2] - key[0] >= cfg.legend_lone_key_width * text_h and len(" ".join(t.text for t in group[0][0])) >= 2:
            accepted.append(group)
    return accepted


def _skips_whole_rows(spacings: np.ndarray, cfg: RasterSeriesConfig) -> bool:
    """True when gaps are whole multiples of the smallest gap, as when OCR missed a row of the legend."""
    multiples = spacings / max(float(spacings.min()), 1.0)
    return bool(np.all(np.abs(multiples - np.rint(multiples)) <= cfg.legend_row_multiple_tol))


def _mask_legend(roi: _Roi, legend: list[_LegendEntry], panel: Panel) -> None:
    """Record the legend box and remove its ink from the plot area."""
    x0 = min(min(e.text_bbox[0], e.key_bbox[0]) for e in legend)
    y0 = min(min(e.text_bbox[1], e.key_bbox[1]) for e in legend)
    x1 = max(max(e.text_bbox[2], e.key_bbox[2]) for e in legend)
    y1 = max(max(e.text_bbox[3], e.key_bbox[3]) for e in legend)
    text_h = float(np.median([e.text_bbox[3] - e.text_bbox[1] for e in legend]))
    pad = 0.4 * text_h
    box: BBox = (x0 - pad, y0 - pad, x1 + pad, y1 + pad)
    panel.legend_bbox = box
    height, width = roi.shape
    r0, r1 = _clip_band(box[1] - roi.v0, box[3] - roi.v0, height)
    c0, c1 = _clip_band(box[0] - roi.u0, box[2] - roi.u0, width)
    if r1 <= r0 or c1 <= c0:
        return
    labels, count = ndi.label(roi.ink, structure=_EIGHT)
    if count == 0:
        return
    outside = labels.copy()
    outside[r0:r1, c0:c1] = 0
    extends = np.zeros(count + 1, dtype=bool)
    extends[np.unique(outside)] = True
    drop = np.zeros(count + 1, dtype=bool)
    ids = np.unique(labels[r0:r1, c0:c1])
    drop[ids] = ~extends[ids]
    drop[0] = False
    roi.block(drop[labels])


def _is_text_rule(curve: _Curve, roi: _Roi, cfg: RasterSeriesConfig) -> bool:
    """Whether a trace is a straight horizontal rule along a line of text: an underline or a table rule, not data."""
    if curve.u.size < 2 or not roi.text_rows:
        return False
    v = np.asarray(curve.v, dtype=float)
    if float(np.ptp(v)) > cfg.rule_flat_px + curve.stroke_true:
        return False
    u0, u1 = float(curve.u.min()), float(curve.u.max())
    level = float(np.median(v))
    for left, top, right, bottom, h in roi.text_rows:
        overlap = min(u1, right) - max(u0, left)
        if overlap < cfg.rule_text_overlap * (right - left):
            continue
        if -0.5 * h <= level - bottom <= cfg.rule_text_reach * h or -0.5 * h <= top - level <= cfg.rule_text_reach * h:
            return True
    return False


def _strip_frame_runs(curve: _Curve, roi: _Roi, cfg: RasterSeriesConfig) -> Optional[_Curve]:
    """Remove long straight runs of a trace that follow the top edge of the plot (a frame line out of true).

    Returns the curve without them, or None when nothing credible is left.
    """
    height, width = roi.shape
    zone = max(cfg.frame_run_zone * height, 3.0)
    v = np.asarray(curve.v, dtype=float)
    u = np.asarray(curve.u)
    near = v <= zone  # the bottom edge is the x axis, masked already; traces along it are baselines
    if not near.any():
        return curve
    keep = np.ones(u.size, dtype=bool)
    start = None
    for k in range(u.size + 1):
        inside = k < u.size and near[k] and (start is None or u[k] - u[k - 1] <= cfg.frame_run_gap_px)
        if inside and start is None:
            start = k
        elif not inside and start is not None:
            seg_u, seg_v = u[start:k], v[start:k]
            if seg_u.size >= 2 and seg_u[-1] - seg_u[0] >= cfg.frame_run_span * width:
                fit = np.polyfit(seg_u.astype(float), seg_v, 1)
                if float(np.abs(seg_v - np.polyval(fit, seg_u)).max()) <= cfg.frame_run_rms_px + curve.stroke_true:
                    keep[start:k] = False
            start = k if (k < u.size and near[k]) else None
    if keep.all():
        return curve
    if keep.sum() < max(cfg.track_min_points_px, cfg.track_min_points_frac * width):
        return None
    idx = np.flatnonzero(keep)
    curve.u, curve.v, curve.top, curve.bot = curve.u[idx], curve.v[idx], curve.top[idx], curve.bot[idx]
    curve.flags = [curve.flags[i] for i in idx]
    return curve


def _drop_column_spikes(curve: _Curve, cfg: RasterSeriesConfig) -> _Curve:
    """Remove single-column excursions far beyond both neighbouring columns (a glyph or mark touching the line).

    A drawn line at least ``spike_min_stroke`` px wide cannot rise and fall again within one column, so such a point
    measures something touching the line, not the line. The point is left out, not replaced.
    """
    if curve.u.size < 3 or curve.stroke_true < cfg.spike_min_stroke:
        return curve
    u = np.asarray(curve.u, dtype=float)
    v = np.asarray(curve.v, dtype=float)
    limit = max(cfg.spike_stroke * curve.stroke_true, cfg.spike_min_px)
    left, mid, right = v[:-2], v[1:-1], v[2:]
    adjacent = (u[1:-1] - u[:-2] == 1) & (u[2:] - u[1:-1] == 1)
    excursion = np.maximum(np.minimum(left, right) - mid, mid - np.maximum(left, right))  # beyond both neighbours
    # an apex point is moved to the edge of its ink run on purpose: only a far larger excursion is a touching mark
    apex = np.array(["apex_corrected" in f for f in curve.flags[1:-1]], dtype=bool)
    limits = np.where(apex, max(cfg.spike_apex_stroke * curve.stroke_true, limit), limit)
    up = down = excursion > limits
    calm = np.abs(left - right) <= 2.0 * excursion  # the neighbours agree far better than the point agrees with them
    spikes = np.flatnonzero(adjacent & calm & (up | down)) + 1
    if spikes.size == 0:
        return curve
    keep = np.ones(u.size, dtype=bool)
    keep[spikes] = False
    idx = np.flatnonzero(keep)
    curve.u, curve.v, curve.top, curve.bot = curve.u[idx], curve.v[idx], curve.top[idx], curve.bot[idx]
    curve.flags = [curve.flags[i] for i in idx]
    return curve


def _closed_outlines(curves: list[_Curve], cfg: RasterSeriesConfig) -> set[int]:
    """Pairs of traces that close on each other at both ends: the upper and lower arc of a drawn ellipse or loop."""
    out: set[int] = set()
    for i, a in enumerate(curves):
        for j in range(i + 1, len(curves)):
            b = curves[j]
            if _colour_distance(a.rgb, b.rgb) > cfg.legend_colour_tol:
                continue
            a0, a1, b0, b1 = float(a.u.min()), float(a.u.max()), float(b.u.min()), float(b.u.max())
            common = min(a1, b1) - max(a0, b0)
            if common < cfg.loop_span_share * max(a1 - a0, b1 - b0):
                continue
            tol = cfg.loop_close_stroke * max(a.stroke_true, b.stroke_true) + 2.0
            ends = []
            for at_start in (True, False):
                ua = a.u[0] if at_start else a.u[-1]
                ub = b.u[0] if at_start else b.u[-1]
                va = a.v[0] if at_start else a.v[-1]
                vb = b.v[0] if at_start else b.v[-1]
                ends.append(math.hypot(float(ua - ub), float(va - vb)))
            if max(ends) > tol:
                continue
            shared, ia, ib = np.intersect1d(a.u, b.u, return_indices=True)
            if shared.size < 3:
                continue
            gap = np.abs(np.asarray(a.v, float)[ia] - np.asarray(b.v, float)[ib])
            if float(gap.max()) >= 2.0 * tol:
                out.update((i, j))
    return out


def _overlaps(a: BBox, b: BBox) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _extend_legend_bbox(panel: Panel, entries: list[_LegendEntry]) -> None:
    """Grow the recorded legend box to cover entries found beside text rows."""
    boxes = [e.text_bbox for e in entries] + [e.key_bbox for e in entries]
    if panel.legend_bbox is not None:
        boxes.append(panel.legend_bbox)
    panel.legend_bbox = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def _absorption_of(rgb: tuple[int, int, int]) -> np.ndarray:
    return np.clip(255.0 - np.array(rgb, dtype=float), 0.0, None) / 255.0


def _colour_distance(a: tuple[int, int, int], b: tuple[int, int, int]) -> float:
    """Distance between two colours in absorption chromaticity, plus a darkness term for neutrals."""
    da, db = _absorption_of(a), _absorption_of(b)
    ra, ta = _chromaticity(da)
    rb, tb = _chromaticity(db)
    qa = np.array([float(ra) * math.cos(float(ta)), float(ra) * math.sin(float(ta))])
    qb = np.array([float(rb) * math.cos(float(tb)), float(rb) * math.sin(float(tb))])
    return float(np.linalg.norm(qa - qb)) + 0.3 * abs(float(da.mean() - db.mean()))


def _ambiguous_entries(legend: list[_LegendEntry], cfg: RasterSeriesConfig) -> list[bool]:
    """Entries that share colour and line style with another entry: only the symbol shape tells them apart."""
    out = []
    for i, a in enumerate(legend):
        out.append(any(
            j != i and _colour_distance(a.rgb, b.rgb) <= cfg.legend_colour_tol and a.line_style == b.line_style
            for j, b in enumerate(legend)
        ))
    return out


def _match_legend(series: list[Series], legend: list[_LegendEntry], cfg: RasterSeriesConfig) -> bool:
    """Label series from legend entries by colour, line style and marker shape; return whether a label was withheld.

    Where several entries differ only by symbol, a series takes one of their labels only when its own trusted
    shape is the entry's shape: a label must never rest on a guess.
    """
    if not series or not legend:
        return False
    ambiguous = _ambiguous_entries(legend, cfg)
    withheld = False
    costs = np.full((len(legend), len(series)), _INFEASIBLE)
    # per series, the best fit among entries withheld from it as look-alikes (repair round 6)
    withheld_fit = np.full(len(series), _INFEASIBLE)
    for i, entry in enumerate(legend):
        for j, s in enumerate(series):
            if s.color_rgb is None:
                continue
            look_alike = False
            excluded = False  # withheld because the series' own sure symbol differs from the key's (shape or fill)
            if ambiguous[i] and any(f.code == "series_identity_doubtful" for f in s.flags):
                look_alike = True
            elif ambiguous[i]:
                shape_known = entry.marker_shape not in (None, "other") and s.series_type == "measured_marker" and s.marker_shape not in (None, "other")
                fill_clash = entry.marker_filled is not None and s.marker_filled is not None and entry.marker_filled != s.marker_filled
                # a look-alike entry whose key shape is unknown could be this series as well
                rival_unknown = any(ambiguous[k] and k != i and legend[k].marker_shape in (None, "other") for k in range(len(legend)))
                # Another entry of this colour, line style and symbol shape that the series' fill does not rule out (its
                # own fill unknown, or the series' fill unknown): fill, or nothing, is all that tells the two apart, so
                # either label would be a guess (repair round 7; before, a series of unknown fill took one of a filled
                # and a hollow entry without doubt).
                same_symbol_rival = shape_known and entry.marker_shape == s.marker_shape and any(
                    k != i
                    and _colour_distance(legend[k].rgb, entry.rgb) <= cfg.legend_colour_tol
                    and legend[k].line_style == entry.line_style
                    and legend[k].marker_shape == entry.marker_shape
                    and not (legend[k].marker_filled is not None and s.marker_filled is not None and legend[k].marker_filled != s.marker_filled)
                    for k in range(len(legend))
                )
                look_alike = not shape_known or entry.marker_shape != s.marker_shape or fill_clash or rival_unknown or same_symbol_rival
                excluded = shape_known and not rival_unknown and (entry.marker_shape != s.marker_shape or fill_clash)
            cost = _entry_cost(entry, s, series, cfg)
            if look_alike:
                withheld = True
                if not excluded:
                    # Only an entry that could be this series counts as a rival below. An entry whose symbol the series'
                    # own sure symbol rules out (another shape, or filled against hollow) is no candidate: counting it
                    # withheld both labels of a filled/hollow pair of one colour and shape (repair round 6 check).
                    withheld_fit[j] = min(withheld_fit[j], cost)
                continue
            costs[i, j] = cost
    rows, cols = linear_sum_assignment(costs)
    for i, j in zip(rows, cols):
        if costs[i, j] >= cfg.legend_colour_tol * 3 + 1.0:
            continue
        if costs[i, j] >= withheld_fit[j]:
            # An entry withheld as a look-alike fits this series at least as well as the entry the assignment chose.
            # The series is then one of the look-alikes as likely as anything else, and the chosen label would be a
            # guess ([306] Fig. 7 panel a: with the right entry '10.0' withheld, the legend title 'C / (g/L) =' would
            # have named the curve). The label stays withheld (label_ambiguous).
            continue
        series[j].label = legend[i].label
        series[j].label_source = "legend"
        legend[i].series_id = series[j].series_id
    return withheld


def _entry_cost(entry: _LegendEntry, s: Series, series: list[Series], cfg: RasterSeriesConfig) -> float:
    """How badly a legend entry fits a series (colour, then line style and symbol); _INFEASIBLE when it cannot name it."""
    cost = _colour_distance(entry.rgb, s.color_rgb)
    if cost > cfg.legend_colour_tol * 3 or _is_chromatic(entry.rgb) != _is_chromatic(s.color_rgb):
        return _INFEASIBLE  # a black key never names a coloured series, nor a coloured key a grey one
    if _hue_gap_deg(entry.rgb, s.color_rgb, cfg) > cfg.legend_hue_max_deg:
        return _INFEASIBLE  # a key of another hue (red against purple) never names the series
    # among series of the key's colour the main trace is preferred: a fragment never takes its label first
    spans = [float(o.u.max() - o.u.min()) * o.u.size for o in series if o.color_rgb is not None and o.series_type == s.series_type and _colour_distance(entry.rgb, o.color_rgb) <= cfg.legend_colour_tol * 3]
    if spans:
        cost += cfg.legend_fragment_cost * (1.0 - float(s.u.max() - s.u.min()) * s.u.size / max(max(spans), 1.0))
    if s.series_type == "measured_marker":
        if entry.marker_shape is None:
            cost += 1.2 if entry.line_style is not None else 0.5
        elif s.marker_shape is not None and entry.marker_shape != s.marker_shape:
            cost += 0.3
    elif entry.marker_shape is not None and entry.line_style is None:
        cost += 0.5
    styles_known = s.series_type != "measured_marker" and entry.line_style is not None and s.line_style is not None
    if styles_known and entry.line_style != s.line_style:
        cost += 0.3
    return cost


def _flag_shape_conflicts(series: list[Series], legend: list[_LegendEntry], cfg: RasterSeriesConfig) -> None:
    """A symbol shape read on a series that no legend key of its colour shows is not reported as its shape.

    When the legend shows symbol keys of the series' colour and none of them has the shape read on the series, either
    the shape is misread or the series is a fragment of a printed series of another shape. The read shape is then
    kept in the flag details only: marker_shape becomes "other" (marker_shape_uncertain) and the series is flagged
    series_identity_doubtful. Keys of unknown shape make no claim and are ignored; a legend without keys of that
    colour says nothing.
    """
    for s in series:
        if s.series_type != "measured_marker" or s.color_rgb is None or s.marker_shape in (None, "other"):
            continue
        keys = [
            e for e in legend
            if e.marker_shape not in (None, "other") and _is_chromatic(e.rgb) == _is_chromatic(s.color_rgb)
            and _colour_distance(e.rgb, s.color_rgb) <= cfg.legend_colour_tol
        ]
        if not keys or any(e.marker_shape == s.marker_shape for e in keys):
            continue
        read = s.marker_shape
        s.marker_shape = "other"
        if not any(f.code == "marker_shape_uncertain" for f in s.flags):
            s.flags.append(make_flag("marker_shape_uncertain", scope="series", read_shape=read))
        held = next((f for f in s.flags if f.code == "series_identity_doubtful"), None)
        if held is not None:
            # the series is already doubtful (mixed sure shapes): add the legend evidence to that flag, never a second one
            held.details.update(read_shape=read, legend_shapes=sorted({e.marker_shape for e in keys}))
            continue
        s.flags.append(make_flag(
            "series_identity_doubtful", scope="series", read_shape=read, legend_shapes=sorted({e.marker_shape for e in keys}),
            message="The symbol shape read on this series matches no legend key of its colour: the shape may be misread, "
            "or these points may be a fragment of another printed series of that colour.",
        ))


# --- Assembly -----------------------------------------------------------------------


def _axis_colour(raster: FigureRaster, axis: Axis) -> tuple[int, int, int]:
    """Median colour of the ink on an axis line."""
    height, width = raster.rgb.shape[:2]
    pos = int(round(axis.line_pos))
    start = int(max(min(axis.line_start, axis.line_end), 0))
    stop = int(max(axis.line_start, axis.line_end))
    if axis.orientation == "y":
        strip = raster.rgb[start : min(stop, height), min(max(pos, 0), width - 1)]
    else:
        strip = raster.rgb[min(max(pos, 0), height - 1), start : min(stop, width)]
    if strip.size == 0:
        return (0, 0, 0)
    return tuple(int(round(x)) for x in np.median(strip.reshape(-1, 3), axis=0))


def _hue_gap_deg(a: tuple[int, int, int], b: tuple[int, int, int], cfg: RasterSeriesConfig) -> float:
    """Hue difference of two colours in degrees, or 0 when either is too close to neutral to have a hue."""
    ra, ta = _chromaticity(_absorption_of(a))
    rb, tb = _chromaticity(_absorption_of(b))
    if float(ra) < cfg.chroma_min or float(rb) < cfg.chroma_min:
        return 0.0
    return abs((math.degrees(float(ta) - float(tb)) + 180.0) % 360.0 - 180.0)


def _is_chromatic(rgb: tuple[int, int, int]) -> bool:
    return max(rgb) - min(rgb) >= 40


def _assign_y_axes(series: list[Series], raster: FigureRaster, panel: Panel, cfg: RasterSeriesConfig) -> None:
    """Choose the y axis of each series when a secondary axis exists."""
    secondary = panel.axis("y", "secondary")
    if secondary is None:
        return
    primary = panel.axis("y", "primary")
    colour_secondary = _axis_colour(raster, secondary)
    colour_primary = _axis_colour(raster, primary) if primary is not None else (0, 0, 0)
    for s in series:
        if s.color_rgb is None:
            continue
        near_secondary = _is_chromatic(colour_secondary) and _colour_distance(s.color_rgb, colour_secondary) <= cfg.secondary_colour_tol
        near_primary = _is_chromatic(colour_primary) and _colour_distance(s.color_rgb, colour_primary) <= cfg.secondary_colour_tol
        if near_secondary and not near_primary:
            s.y_axis_role = "secondary"
        elif not near_primary:
            s.flags.append(make_flag("secondary_assignment_uncertain", scope="series"))


def _calibration(panel: Panel, orientation: str) -> Optional[AxisCalibration]:
    axis = panel.axis(orientation)
    return axis.calibration if axis is not None else None


def _sampling(u: np.ndarray, v: np.ndarray, stroke: float, panel: Panel) -> dict[str, Any]:
    """Provenance of column sampling, in pixels and, where calibrated, data units.

    ``y_data_per_px`` is left None here: the y axis of a series is known only after _assign_y_axes, and
    _set_y_resolution fills it from the axis of the series' role.
    """
    x_cal = _calibration(panel, "x")
    median_dx = None
    if x_cal is not None and u.size > 1:
        median_dx = float(np.median(np.abs(np.diff(np.asarray(x_cal.px_to_value(u), dtype=float)))))
    return {
        "method": "column_centroid",
        "n_points": int(u.size),
        "column_step_px": 1,
        "median_dx_data": median_dx,
        "median_dv_px": float(np.median(np.abs(np.diff(v)))) if v.size > 1 else 0.0,
        "stroke_width_px": stroke,
        "x_data_per_px": float(x_cal.data_units_per_px(float(np.median(u)))) if x_cal is not None else None,
        "y_data_per_px": None,
        "y_axis_role": None,
    }


def _set_y_resolution(series: Sequence[Series], panel: Panel) -> None:
    """Fill ``sampling["y_data_per_px"]`` of curve series from the calibration of their own y axis (primary or
    secondary), at the median row of the series. It stays None when that axis is uncalibrated, or when the axis of the
    series is in doubt (secondary_assignment_uncertain): a resolution in the units of the wrong axis is not recorded."""
    for s in series:
        if s.sampling is None or "y_data_per_px" not in s.sampling:
            continue
        s.sampling["y_axis_role"] = s.y_axis_role
        if any(f.code == "secondary_assignment_uncertain" for f in s.flags):
            continue
        axis = panel.axis("y", s.y_axis_role)
        if axis is not None and axis.calibration is not None and s.v.size:
            s.sampling["y_data_per_px"] = float(axis.calibration.data_units_per_px(float(np.median(s.v))))


def _curve_series(curve: _Curve, series_type: str, uncertain: bool, roi: _Roi, panel: Panel, ambiguous_share: float) -> Series:
    """Build a Series from a traced curve."""
    u = curve.u.astype(float) + roi.u0
    v = curve.v + roi.v0
    point_flags = [";".join(f) for f in curve.flags]
    s = Series(
        series_id="", series_type=series_type, u=u, v=v, color_rgb=curve.rgb, line_style=curve.line_style,
        stroke_width_px=curve.stroke_true, point_flags=point_flags, sampling=_sampling(u, v, curve.stroke_true, panel),
    )
    codes = {c for f in curve.flags for c in f}
    if "overlap" in codes:
        n_overlap = sum("overlap" in f for f in curve.flags)
        s.flags.append(make_flag("overlapping_curves", scope="series", n_points=n_overlap))
        if n_overlap >= ambiguous_share * u.size:
            s.flags.append(make_flag("ambiguous_region", scope="series", n_points=n_overlap))
    if "identity_uncertain" in codes:
        n_unsure = sum("identity_uncertain" in f for f in curve.flags)
        s.flags.append(make_flag(
            "series_identity_doubtful", scope="series", n_points=n_unsure,
            message="Past a place where another curve of the same colour touches or comes close, the trace may have "
            "continued on the other curve; the points from there on are flagged identity_uncertain.",
        ))
    if curve.clipped:
        s.flags.append(make_flag("curve_clipped_at_plot_limit", scope="series", side=curve.clip_side, n_points=curve.clipped))
    if curve.n_gap_occluded:
        s.flags.append(make_flag("occlusion_gap", scope="series", n_gaps=curve.n_gap_occluded))
    if curve.line_style != "solid":
        s.flags.append(make_flag("dashed_line_gaps", scope="series", n_gaps=curve.n_gap_dash))
    if "dense_marker" in codes:
        s.flags.append(make_flag("markers_merged", scope="series", n_points=sum("dense_marker" in f for f in curve.flags)))
    if uncertain:
        s.flags.append(make_flag("fit_vs_connect_uncertain", scope="series"))
    return s


def _level_bins(markers: list[_Marker], achromatic: bool, cfg: RasterSeriesConfig) -> list[int]:
    """Darkness classes of filled symbols: in a grey figure, darkness separates series that share a shape."""
    bins = [0] * len(markers)
    if not achromatic:
        return bins
    filled = [(m.level, i) for i, m in enumerate(markers) if m.filled and not m.merged]
    if len(filled) < 2:
        return bins
    filled.sort()
    current = 0
    bins[filled[0][1]] = 0
    for (lower, _), (level, i) in zip(filled[:-1], filled[1:]):
        if level - lower >= cfg.level_gap:
            current += 1
        bins[i] = current
    return bins


def _unify_chain_shapes(markers: list[_Marker], cfg: RasterSeriesConfig) -> None:
    """Symbols joined by a line belong to one series: a doubtful or lone odd shape on a chain takes the chain's majority shape."""
    parent = list(range(len(markers)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, m in enumerate(markers):
        for partner, _, _ in m.links:
            parent[find(i)] = find(partner)
    chains: dict[int, list[int]] = {}
    for i in range(len(markers)):
        chains.setdefault(find(i), []).append(i)
    for members in chains.values():
        if len(members) < cfg.marker_min_count:
            continue
        votes: dict[str, float] = {}
        for i in members:
            m = markers[i]
            if m.shape_trusted:
                votes[m.shape] = votes.get(m.shape, 0.0) + 1.0
        if not votes:
            continue
        leader = max(sorted(votes), key=lambda k: votes[k])
        if votes[leader] < cfg.chain_shape_share * len(members) or votes[leader] < 2.0 * (sum(votes.values()) - votes[leader]):
            continue
        for i in members:
            m = markers[i]
            if m.shape != leader and m.scores is not None and m.scores.get(leader, 1.0) <= cfg.chain_shape_max_cost:
                m.shape = leader
                m.shape_trusted = True
                m.shape_iou = max(m.shape_iou, 1.0 - m.scores[leader] / cfg.shape_sig_scale)


def _chain_roots(universe: Sequence[_Marker]) -> dict[int, int]:
    """Joined chain of every symbol (by object id): symbols linked by connecting chords share a root."""
    parent = list(range(len(universe)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, m in enumerate(universe):
        for partner, _, _ in m.links:
            if 0 <= partner < len(universe):
                parent[find(i)] = find(partner)
    return {id(m): find(i) for i, m in enumerate(universe)}


def _merge_chain_fragments(groups: dict[tuple[str, bool, int], list[_Marker]], universe: Sequence[_Marker], cfg: RasterSeriesConfig) -> None:
    """A few symbols of an odd shape inside one joined chain of another shape group are a fragment of that series.

    A connecting line is drawn through the symbols of one series, so a chain of linked symbols is one series. When all
    symbols of a group smaller than ``marker_min_count`` sit in one chain, and that chain holds at least
    ``marker_min_count`` symbols of one larger group of the same colour, the odd shapes are misread symbols of that
    series (blur, a line through the symbol, a neighbour's ink), not a series of their own: the group is merged
    into the chain's group. The merged series then holds two sure shapes and is flagged series_identity_doubtful by
    _marker_series, so the doubt stays visible. Groups that are not joined to a chain are left alone.
    """
    if len(groups) < 2:
        return
    roots = _chain_roots(universe)
    for key in sorted(groups, key=lambda k: (len(groups[k]), k)):
        items = groups.get(key)
        if not items or len(items) >= cfg.marker_min_count:
            continue
        chain = {roots.get(id(m)) for m in items}
        if len(chain) != 1 or None in chain or not any(m.links for m in items):
            continue
        root = chain.pop()
        best: Optional[tuple[str, bool, int]] = None
        best_n = 0
        for other, members in groups.items():
            if other == key or len(members) <= len(items):
                continue
            n = sum(roots.get(id(m)) == root for m in members)
            if n >= cfg.marker_min_count and n > best_n:
                best, best_n = other, n
        if best is not None:
            groups[best].extend(groups.pop(key))


def _group_markers(markers: list[_Marker], achromatic: bool, cfg: RasterSeriesConfig, all_markers: Optional[list[_Marker]] = None) -> list[list[_Marker]]:
    """Split one colour's symbols by trusted shape, fill and darkness; doubtful symbols join the group they fit or are joined to."""
    groups: dict[tuple[str, bool, int], list[_Marker]] = {}
    pending: list[_Marker] = []
    bins = _level_bins(markers, achromatic, cfg)
    for m, level in zip(markers, bins):
        if (m.shape_trusted and not m.merged) or len(markers) < cfg.marker_min_count:
            groups.setdefault((m.shape, m.filled, level), []).append(m)
        else:
            pending.append(m)
    if not groups:
        return [sorted(markers, key=lambda m: (m.u, m.v))]
    largest = max(groups, key=lambda k: (len(groups[k]), k))
    minor = [k for k in groups if len(groups[k]) < cfg.marker_group_min and k != largest]
    for k in minor:
        pending.extend(groups.pop(k))
    agree: dict[tuple[str, bool, int], list[_Marker]] = {}
    for m, level in zip(markers, bins):
        if m in pending and m.scores:
            agree.setdefault((m.shape, m.filled, level), []).append(m)
    for key, items in sorted(agree.items()):
        fits_well = float(np.mean([m.shape_iou for m in items])) >= cfg.marker_consensus_iou
        if len(items) >= cfg.marker_min_count and key not in groups and fits_well:
            groups[key] = items
            pending = [m for m in pending if m not in items]
    universe = all_markers or markers
    _merge_chain_fragments(groups, universe, cfg)
    keys = sorted(groups)
    by_id = {id(m): k for k, items in groups.items() for m in items}
    # Doubtful symbols that fit a shape already present but differ clearly in size belong to a series of their own.
    size_pending: list[_Marker] = []
    for m in pending:
        same = groups.get((m.shape, m.filled, 0)) if m.scores else None
        if same and abs(m.diameter - float(np.median([x.diameter for x in same]))) >= cfg.marker_size_split * m.diameter:
            size_pending.append(m)
    if len(size_pending) >= cfg.marker_min_count:
        key = (f"{size_pending[0].shape}", size_pending[0].filled, 99)
        groups[key] = size_pending
        keys = sorted(groups)
        by_id = {id(m): k for k, items in groups.items() for m in items}
        pending = [m for m in pending if m not in size_pending]
    for m in pending:
        votes: dict[tuple[str, bool, int], int] = {}
        for partner, _, _ in m.links:
            key = by_id.get(id(universe[partner]))
            if key is not None:
                votes[key] = votes.get(key, 0) + 1
        if votes:
            target = max(sorted(votes), key=lambda k: votes[k])
        elif m.scores:
            target = min(keys, key=lambda k: (m.scores.get(k[0], 1.0) + 0.5 * abs(m.level - np.median([x.level for x in groups[k]])), k))
        else:
            target = largest
        groups[target].append(m)
    return [sorted(groups[k], key=lambda m: (m.u, m.v)) for k in sorted(groups)]


def _complete_symbols(markers: Sequence[_Marker]) -> int:
    """The largest number of whole symbols that agree in shape: outline trusted, not merged, occluded or cut by the frame."""
    counts: dict[tuple[str, bool], int] = {}
    for m in markers:
        if m.shape_trusted and not m.merged and not m.occluded and not m.truncated:
            counts[(m.shape, m.filled)] = counts.get((m.shape, m.filled), 0) + 1
    return max(counts.values(), default=0)


def _keyed_like(group: _MarkerGroup, entries: Sequence[_LegendEntry], cfg: RasterSeriesConfig) -> bool:
    """Whether a symbol key found beside a legend text row shows this group's symbols: same colour, same shape.

    The key vouches only for symbols drawn like itself. Before repair round 6 any symbol key anywhere in the panel
    exempted every marker series from the marker-evidence check, so false markers made of curve ink (peak tops,
    crossings) in a figure with a symbol legend stayed unflagged. The group's shape is the one most of its trusted
    symbols show; a group without trusted symbols, or a key of unknown shape, vouches for nothing.
    """
    shapes: dict[str, int] = {}
    for m in group.markers:
        if m.shape_trusted:
            shapes[m.shape] = shapes.get(m.shape, 0) + 1
    if not shapes:
        return False
    shape = max(sorted(shapes), key=lambda k: shapes[k])
    rgb = group.layer.rgb
    return any(
        e.marker_shape == shape and _is_chromatic(e.rgb) == _is_chromatic(rgb) and _colour_distance(e.rgb, rgb) <= cfg.legend_colour_tol
        for e in entries
    )


# The point of a symbol that a marker series reports (repair round 7, measured on generated triangles, circles, squares
# and diamonds of two sizes, filled and hollow). For every shape it is the centre of the bounding box of the fitted
# outline; for triangles _fit_symbol moves the fitted centroid there (the centroid lies a third of the half height
# towards the base). Matplotlib anchors a symbol on the centre of its path's box; the outline as drawn includes the
# edge line, whose pointed join reaches further past a triangle's apex than past its base, so with a 1.1 pt edge at
# 300 dpi the reported triangle centre lay 1.4 to 2.4 px (0.2 to 0.3 % of the axis span) towards the apex from that
# anchor, while circles, squares and diamonds lay within half a pixel. Other programs may anchor on the centroid. The
# plotting program is not guessed; the convention is stated in the series' sampling metadata.
# Checker of repair round 7: this holds for the five shapes measured, not for every shape. A 12 pt star (and a pentagon,
# read as a circle) is reported at its centroid, about 2 px from its ink-box centre at 300 dpi, and a sideways triangle
# (shape uncertain) 6 to 11 px from it; the sentence below says so instead of claiming the box centre for all shapes.
_MARKER_POSITION = (
    "For upward and downward triangles, circles, squares and diamonds each point is the centre of the bounding box of "
    "the symbol's outline as drawn (edge line included). For a triangle this is not its area centroid, and it can lie "
    "a pixel or two towards the apex from the point the plotting program anchored the symbol on (matplotlib anchors on "
    "the centre of the symbol's box without its edge line; other programs may anchor on the centroid). For a star or "
    "another symbol that is not mirror-symmetric top to bottom the point is the centroid of the symbol, which lies off "
    "its bounding-box centre (about 2 px for a 12 pt star at 300 dpi); for a symbol of uncertain shape "
    "(marker_shape_uncertain) it can be several pixels from both. The program is not guessed."
)


def _marker_series(group: _MarkerGroup, roi: _Roi, cfg: Optional[RasterSeriesConfig] = None, symbols_expected: bool = False) -> Series:
    """Build a Series from a group of symbols.

    Error bars are exported only when several symbols of the series carry them: a single bar-like mark is more
    often a join, a tick or a neighbouring symbol's stroke than a bar. A lone bar is not exported but is reported
    (error_bars_unresolved, with its pixel extents in the details and a point flag on its symbol).

    A series is typed measured_marker only on evidence that symbols are plotted. Without a legend symbol key of its
    own colour and shape (``symbols_expected``, see _keyed_like), at least ``marker_min_count`` whole symbols of one shape are required; blobs that are
    merged with lines, occluded or fit no template are just as well curve ink (peak tops, crossings, the dots of a
    dotted line). A series short of that keeps its points, all flagged low_confidence, under marker_evidence_weak.
    """
    cfg = cfg or RasterSeriesConfig()
    markers = group.markers
    lone_bars: list[dict[str, Any]] = []
    lone_index: set[int] = set()
    for axis_names in (("err_v_low", "err_v_high"), ("err_u_low", "err_u_high")):
        carriers = [i for i, m in enumerate(markers) if any(not math.isnan(getattr(m, n)) for n in axis_names)]
        if len(carriers) < cfg.bar_min_repeat:
            for i in carriers:
                lone_bars.append({"point_index": i, "direction": "y" if axis_names[0] == "err_v_low" else "x",
                                  **{n + "_px": (None if math.isnan(getattr(markers[i], n)) else round(float(getattr(markers[i], n)), 2)) for n in axis_names}})
                lone_index.add(i)
            for m in markers:
                for n in axis_names:
                    setattr(m, n, math.nan)
    weak = not symbols_expected and _complete_symbols(markers) < cfg.marker_min_count
    u = np.array([m.u for m in markers]) + roi.u0
    v = np.array([m.v for m in markers]) + roi.v0
    has_v_bars = any(not math.isnan(m.err_v_low) or not math.isnan(m.err_v_high) for m in markers)
    has_u_bars = any(not math.isnan(m.err_u_low) or not math.isnan(m.err_u_high) for m in markers)
    flags = []
    for i, m in enumerate(markers):
        f = []
        if m.merged:
            f.append("overlap")
        if m.occluded:
            f.append("occluded")
        if i in lone_index:
            f.append("error_bar_not_exported")
        if m.merged or m.occluded or m.truncated or m.outline_short or weak:
            f.append("low_confidence")
        flags.append(";".join(f))
    votes: dict[str, int] = {}
    for m in markers:
        votes[m.shape] = votes.get(m.shape, 0) + (2 if m.shape_trusted else 1)
    shape = max(sorted(votes), key=lambda k: votes[k])
    trusted = sum(m.shape_trusted for m in markers) >= 0.5 * len(markers)
    filled = sum(m.filled for m in markers) >= 0.5 * len(markers)
    s = Series(
        series_id="",
        series_type="measured_marker",
        u=u,
        v=v,
        color_rgb=group.layer.rgb,
        marker_shape=shape if trusted else "other",
        marker_filled=filled,
        line_style=group.joined_by,
        point_flags=flags,
        sampling={
            "method": "marker_centroid",
            # what point of a symbol the coordinates are (repair round 7); the method name above is kept for consumers
            "position": _MARKER_POSITION,
            "n_points": len(markers),
            "marker_diameter_px": float(np.median([m.diameter for m in markers])),
            "connected_by_line": group.joined_by is not None,
        },
    )
    if has_v_bars:
        s.err_v_low = np.array([m.err_v_low for m in markers])
        s.err_v_high = np.array([m.err_v_high for m in markers])
    if has_u_bars:
        s.err_u_low = np.array([m.err_u_low for m in markers])
        s.err_u_high = np.array([m.err_u_high for m in markers])
    if not trusted:
        s.flags.append(make_flag("marker_shape_uncertain", scope="series"))
    sure = {m.shape for m in markers if m.shape_trusted and not m.merged}
    if len(sure) >= 2:
        # symbols of different, confidently read shapes in one series: points of several printed series may be mixed
        s.flags.append(make_flag("series_identity_doubtful", scope="series", shapes=sorted(sure)))
    if any(m.merged for m in markers):
        s.flags.append(make_flag("markers_merged", scope="series", n_points=sum(m.merged for m in markers)))
    if any(m.truncated for m in markers):
        s.flags.append(make_flag("marker_cut_by_frame", scope="series", n_points=sum(bool(m.truncated) for m in markers)))
    if any(m.outline_short for m in markers):
        # the fitted outline covers only part of the ink of some symbols: their centres may be off (repair round 7)
        s.flags.append(make_flag("marker_outline_incomplete", scope="series", n_points=sum(m.outline_short for m in markers)))
    unresolved = {i for i, m in enumerate(markers) if m.bar_unresolved}
    if lone_bars:
        # one flag for both kinds of doubt (repair round 6: the series carried the code twice)
        s.flags.append(make_flag(
            "error_bars_unresolved", scope="series", n_points=len(lone_index | unresolved), lone_bars=lone_bars,
            message="One symbol of this series carries a bar-like mark that may be an error bar. A single mark is not exported "
            "as an error bar (it can be a join, a tick or another symbol's stroke); its pixel extents are in the details and "
            "its point is flagged error_bar_not_exported.",
        ))
    elif unresolved:
        s.flags.append(make_flag("error_bars_unresolved", scope="series", n_points=len(unresolved)))
    if weak:
        # the registry text says the legend shows no symbol keys; since repair round 6 a key of another colour or shape
        # does not vouch for this series, so the message states only what was checked
        s.flags.append(make_flag(
            "marker_evidence_weak", scope="series", n_complete=_complete_symbols(markers), n_points=len(markers),
            message="Fewer than three complete, well-fitted symbols support this measured_marker series, and no symbol key of "
            "its colour and shape was found beside a legend text row traced in the image (keys beside OCR-read legend text "
            "are not used for this check); its points may be curve ink (peak tops, crossings, dots of a dotted line) rather "
            "than plotted symbols. All its points are flagged low_confidence.",
        ))
    if group.fit_uncertain:
        s.flags.append(make_flag("fit_vs_connect_uncertain", scope="series"))
    return s


def _add_panel_flag(panel: Panel, code: str, message: str = "", **details: Any) -> None:
    """Attach a panel-level flag once."""
    if not any(f.code == code for f in panel.flags):
        panel.flags.append(make_flag(code, message=message, scope="panel", **details))


def _panel_level_flags(series: list[Series], panel: Panel, legend: list[_LegendEntry]) -> None:
    """Flags about the whole set of series."""
    if not series:
        _add_panel_flag(panel, "no_series_found")
        return
    curves = [s for s in series if s.series_type == "continuous_curve"]
    if any(any(f.code == "overlapping_curves" for f in s.flags) for s in series):
        _add_panel_flag(panel, "overlapping_curves")
    y_axis = panel.axis("y")
    if len(curves) >= 2 and (y_axis is None or y_axis.calibration is None) and _curves_are_stacked(curves):
        _add_panel_flag(panel, "stacked_offset_traces", n_traces=len(curves))
    if not legend:
        _add_panel_flag(panel, "legend_not_found")
    elif any(e.series_id is None for e in legend):
        _add_panel_flag(panel, "legend_label_unmatched", n_unmatched=sum(e.series_id is None for e in legend))
    if any(s.label is None for s in series):
        _add_panel_flag(panel, "series_label_missing")


def _curves_are_stacked(curves: list[Series]) -> bool:
    """Whether curve pairs never cross: every pair keeps one vertical order."""
    ordered = sorted(curves, key=lambda s: float(np.median(s.v)))
    for a, b in zip(ordered[:-1], ordered[1:]):
        common, ia, ib = np.intersect1d(a.u, b.u, return_indices=True)
        if common.size == 0:
            continue
        if float(np.mean(b.v[ib] > a.v[ia])) < 0.9:
            return False
    return True


def _record_legend(panel: Panel, legend: list[_LegendEntry]) -> None:
    """Store legend entries on the panel."""
    panel.legend_entries = [
        {
            "label": e.label,
            "text_bbox": list(e.text_bbox),
            "key_bbox": list(e.key_bbox),
            "color_rgb": list(e.rgb),
            "line_style": e.line_style,
            "marker_shape": e.marker_shape,
            "marker_filled": e.marker_filled,
            "series_id": e.series_id,
        }
        for e in legend
    ]


def extract_raster_series(
    raster: FigureRaster,
    panel: Panel,
    tokens: Sequence[TextToken],
    cfg: Optional[RasterSeriesConfig] = None,
    exclude: Optional[Sequence[BBox]] = None,
) -> list[Series]:
    """Extract pixel series from one panel of a raster figure.

    ``tokens`` are figure-level text tokens in pixels. ``exclude`` lists extra
    pixel rectangles (insets, tables, other panels) that hold no data for this
    panel. ``panel.flags``, ``panel.legend_entries`` and ``panel.legend_bbox``
    are updated in place. Series carry ``u`` and ``v`` only; the pipeline fills
    ``x`` and ``y`` through the calibration.
    """
    cfg = cfg or RasterSeriesConfig()
    roi = _make_roi(raster, panel, cfg)
    if roi is None:
        _add_panel_flag(panel, "no_series_found", message="The plot area is empty or lies outside the raster.")
        return []
    _mask_axes(roi, panel, cfg)
    roi.frame = _frame_limits(roi, cfg)
    for rect in exclude or ():
        patch = np.zeros(roi.shape, dtype=bool)
        r0, r1 = _clip_band(rect[1] - roi.v0, rect[3] - roi.v0, roi.shape[0])
        c0, c1 = _clip_band(rect[0] - roi.u0, rect[2] - roi.u0, roi.shape[1])
        patch[r0:r1, c0:c1] = True
        roi.block(patch)
    _remove_line_bands(roi, panel, cfg)
    # text rows and keyed legends found from ink come first: OCR misses words and reads keys as letters
    n_rows, ink_entries, stack_box, key_ink = _find_ink_text(raster, roi, panel, tokens, [], cfg)
    legend = _find_legend(raster, roi, panel, tokens, cfg)
    if stack_box is not None and not ink_entries and panel.legend_bbox is None:
        panel.legend_bbox = stack_box  # keys found, text unreadable: the legend is known, its labels are not
        _add_panel_flag(panel, "legend_text_unread", message="Legend keys were found beside text that could not be read; series stay unlabelled.")
    if ink_entries:
        legend = [e for e in legend if not any(_overlaps(a, b) for i in ink_entries for a in (e.text_bbox, e.key_bbox) for b in (i.text_bbox, i.key_bbox))]
        legend.extend(ink_entries)
        panel.legend_bbox = None
        _extend_legend_bbox(panel, legend)
    if _remove_text(roi, tokens, raster.dpi, cfg) or n_rows:
        _add_panel_flag(panel, "text_overlap_masked")
    _remove_boxes(roi, cfg)

    layers = _separate_colours(roi, cfg)
    all_ink = roi.ink
    # only keys found beside stacked text rows are trusted to show that symbols are plotted (OCR legends misread peak labels)
    symbol_keys = bool(key_ink.any()) and (not ink_entries or any(e.marker_shape is not None for e in ink_entries))
    found_by_layer = {layer.key: _find_markers(layer, all_ink & ~layer.mask, roi, raster.dpi, cfg, symbol_keys) for layer in layers}
    _drop_duplicate_symbols(found_by_layer, cfg)
    _drop_key_symbols(found_by_layer, layers, key_ink, roi)
    all_markers: list[_Marker] = [m for found in found_by_layer.values() for m in found.markers]
    chords = _find_connectors(roi, layers, found_by_layer, all_markers, legend, cfg)
    _unify_chain_shapes(all_markers, cfg)
    frame_lost = sum(found.frame_lost for found in found_by_layer.values())
    if frame_lost:
        _add_panel_flag(panel, "marker_cut_by_frame", message="Symbols touching the plot frame could not be fitted and were left out.", n_lost=frame_lost)
    groups: list[_MarkerGroup] = []
    for layer in layers:
        found = found_by_layer[layer.key]
        if found.markers:
            bars = _measure_error_bars(found.markers, all_ink, all_markers, cfg, own=layer.mask)
            found.footprint |= bars
            groups.extend(_MarkerGroup(group, layer) for group in _group_markers(found.markers, layer.achromatic, cfg, all_markers))
    _mark_joined_groups(groups, chords, all_markers, cfg)
    curves: list[_Curve] = []
    connector_curves: list[_Curve] = []
    for layer in layers:
        occluder = max((found.diameter for found in found_by_layer.values()), default=0.0)
        found = found_by_layer[layer.key]
        curves.extend(_trace_layer(layer, roi, all_ink & ~layer.mask, found, occluder, raster.dpi, cfg))
        if cfg.export_connecting_lines and found.connector is not None and found.connector.any():
            connector_curves.extend(_trace_layer(layer, roi, all_ink & ~layer.mask, found, occluder, raster.dpi, cfg, connectors_only=True))
    curves = _absorb_fragments(curves, cfg)
    curves = [_drop_column_spikes(c, cfg) for c in curves]
    curves = [c for c in (_strip_frame_runs(c, roi, cfg) for c in curves) if c is not None and not _is_text_rule(c, roi, cfg)]
    loops = _closed_outlines(curves, cfg)
    curves = [c for k, c in enumerate(curves) if k not in loops]
    series: list[Series] = []
    # A legend of bare symbol keys says the data are symbols: a line of a symbol colour is drawn through them
    # (a guide or a join), and a column-wise trace of it can hop between such lines, so it is not exported as a trace.
    symbol_legend = bool(legend) and all(e.marker_shape is not None and e.line_style is None for e in legend)
    symbol_colours = [g.layer.rgb for g in groups]
    for curve, (series_type, uncertain) in zip(curves, _classify_lines(curves, groups, cfg)):
        if series_type == "continuous_curve" and symbol_legend and any(_colour_distance(curve.rgb, c) <= cfg.legend_colour_tol for c in symbol_colours):
            series_type = "connecting_line"
        if series_type == "connecting_line" and not cfg.export_connecting_lines:
            continue
        series.append(_curve_series(curve, series_type, uncertain, roi, panel, cfg.ambiguous_share))
    for curve in connector_curves:
        series.append(_curve_series(curve, "connecting_line", False, roi, panel, cfg.ambiguous_share))
    # a symbol key beside a legend text row shows that symbols of its colour and shape are plotted; a marker series
    # without such a key of its own needs whole symbols
    series.extend(_marker_series(group, roi, cfg, symbol_keys and _keyed_like(group, ink_entries, cfg)) for group in groups)
    series.sort(key=lambda s: (_SERIES_ORDER[s.series_type], float(s.u[0]), float(s.v[0])))
    for index, s in enumerate(series, start=1):
        s.series_id = f"s{index}"
    logger.debug("panel %s: %d layers, %d series, %d legend entries", panel.panel_id, len(layers), len(series), len(legend))
    _assign_y_axes(series, raster, panel, cfg)
    _set_y_resolution(series, panel)
    if _match_legend(series, legend, cfg) and any(s.label is None for s in series):
        _add_panel_flag(panel, "label_ambiguous")
    _flag_shape_conflicts(series, legend, cfg)
    _record_legend(panel, legend)
    _panel_level_flags(series, panel, legend)
    return series
