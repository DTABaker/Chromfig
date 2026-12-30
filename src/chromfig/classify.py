"""Evidence rules that give a plot panel its figure type (docs/DEFINITIONS.md, section 3).

``classify_panel`` assigns axis roles from the titles (3.1), collects text evidence with
panel scope (3.2) and series evidence from calibrated coordinates (3.3), then routes through
the rule tables (R0-R16, D1-D10, U1-U9). ``uncertain`` is a real outcome: molar mass against
elution alone never yields a critical diagram, because SEC calibration curves share those axes.
A decided label rests on evidence scoped to the panel (its caption clause, its own labels, sentences
citing it); wording found elsewhere is recorded but can support ``uncertain`` only, and a panel joins
a critical-diagram sibling only on evidence of its own. When the panel letters were not read, only what the
caption says of every panel counts as the panel's own; wording of some clauses only is "unattributed": it
decides nothing and blocks the decisions that rest on its absence.

``classify_figure`` repeats this with the panels in view of each other, so that a panel without
an axis title can inherit the role of an axis it shares, and returns the figure-level summary.

``Series.x`` and ``Series.y`` are read as filled by ``pipeline.apply_calibration``. This module
never converts pixels to data; pixel coordinates serve only for tests of trace shape.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Callable, Optional, Sequence

import numpy as np

from .figures import _levenshtein
from .flags import make_flag
from .models import Axis, Classification, FigureCandidate, Panel, Series
from .textparse import parse_axis_title


@dataclass
class ClassifyConfig:
    """Thresholds of the rules; defaults are the proposals in docs/DEFINITIONS.md."""

    min_title_conf: float = 60.0  # an OCR title below this confidence counts as absent ...
    low_conf_min_match_length: int = 5  # ... unless a role pattern matched at least this many characters
    repair_max_distance: int = 2  # edit distance when repairing title words
    repair_min_word_length: int = 6
    named_critical_max_distance: int = 1  # OCR tolerance on the word "critical"
    slope_min_points: int = 3  # eligible series need this many points ...
    slope_min_decades: float = 0.3  # ... spanning this many decades of molar mass
    sec_like_slope: float = -0.02  # r = elution shift per decade as a fraction of the axis
    lac_like_slope: float = 0.02
    contrast_min_slope: float = 0.05  # max|r| required for contrast without opposite signs
    contrast_max_ratio: float = 0.2  # min|r| at most this fraction of max|r|
    # Same-sign contrast compares two series over one molar-mass range: their log M intervals must overlap by
    # at least this fraction of the longer interval. A stub of standards at the exclusion or permeation limit
    # covers only one end of a calibration series (DEFINITIONS 5).
    contrast_min_overlap: float = 0.5
    dense_min_points: int = 30  # a marker series needs this many points (count) to count as dense
    min_mz_tick: float = 100.0  # an untitled axis with only smaller ticks is not an m/z axis (DEFINITIONS 5)
    fragment_max_letters: int = 3  # a role-less title of at most this many letters is an OCR scrap (DEFINITIONS 5)
    trace_end_window: float = 0.03  # fraction of a trace's points (at least 3) whose median gives each end level
    peak_end_margin: float = 0.05  # apex must lie this far (fraction of x extent) from both ends
    peak_min_prominence: float = 0.2  # apex above both ends by this fraction of the height range
    trace_end_drop: float = 0.5  # a chromatographic trace falls back this far from the apex (fraction of its height) at both ends
    trace_max_gap: float = 0.2  # ... and has no gap along its span larger than this fraction of the span
    peak_region_level: float = 0.1  # peak region: trace above this fraction of its height
    peak_region_tolerance: float = 0.1  # M points may overrun the peak region by this fraction
    overlay_broad_decades: float = 1.0  # sparse M points spanning this much look like a calibration
    shared_extent_tolerance: float = 0.05  # axes share extents within this fraction of their length
    shared_tick_agreement: float = 0.5  # fraction of own tick values that must match a donor's
    repeated_axis_min_ticks: int = 3  # a grid axis lends its title only when its tick values repeat, at least this many
    category_min_labels: int = 3  # words (count) of a title read from bar-chart category labels, one per tick mark


# --- Section 3.1: axis roles ----------------------------------------------------------------

_E = frozenset({"EV", "ET"})
_TIME = frozenset({"TIME"})
_R = frozenset({"R"})
_M = frozenset({"M"})
_NONE = frozenset({"NONE"})
_UNK = frozenset({"UNK"})
_UNREADABLE = _NONE | _UNK
_CONV = frozenset({"CONV"})
_PPM = frozenset({"PPM"})
_WN = frozenset({"WN"})
_W = frozenset({"W"})
_N = frozenset({"N"})
_K = frozenset({"K"})
_COMP = frozenset({"COMP"})
_DISP = frozenset({"DISP"})
_TEMP = frozenset({"TEMP"})

# Tested in this order; case matters unless marked (?i), so symbols such as M and t_e are exact.
_ROLE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (name, re.compile(pattern))
    for name, pattern in (
        ("MZ", r"(?i:\bm\s*[/fI|]\s*z\b)|\bmz\b"),  # OCR drops the slash of m/z; lower case only, because Mz is an average molar mass
        ("PPM", r"(?i)\bppm\b|δ|chemical shift"),
        ("WN", r"(?i)wave\s*numbers?|cm\s*-?\s*-?1\b"),
        ("W", r"(?i)\bw\s*i\b|d\s*w\s*/\s*d|\bw\s*\(\s*log|weight fraction|mass fraction"),
        (
            "EV",
            r"(?i:(elution|retention|elut\.?|ret\.?)\s*vol)|\b(?:V[eErRv]|E[vV]|R[vV])\b"
            r"|(?i:^\s*(?:elution|retention)\s*$|^\s*volume\s*[\[(/]?\s*m[lL]\b)"  # fragments of a split title
            r"|(?<![A-Za-z])V\s*[.,]?\s*[(\[/,]?\s*m[lL]\b",  # V_e with the subscript lost: "V (mL)", "V. (mL)"
        ),
        ("ET", r"(?i:(elution|retention)\b.{0,12}?\b(?:time|min(?:utes?)?|sec(?:onds?)?)\b)|\bt\s*[eErR]\b|\bR[tT]\b|\bR,\s*\(?\s*(?:min|sec)"),
        ("DISP", r"\bM[wW]\s*/\s*M[nN]\b|\bPDI\b|Đ|(?i:dispersity)"),
        ("CONV", r"(?i:conversion)|\bln\s*\(?\s*\["),
        (
            "M",
            r"(?i:molar\s*mass|molecular\s*(weight|mass)|mol\.\s*w|\bg\s*/?\s*mol|\bkg\s*/?\s*mol|\bk?Da\b)"
            r"|\b[Ll]og\s*\(?\s*M\b|\b[Ll]ogM|\b[Ll]g\s*M\b|\b[Ll]og10|(?<!\[)\bM[wnpzvWNPZ]?\b(?!\s*(?:/\s*[zZ]|\+))"
            r"|\b[Il]V[Il]\b",  # OCR of an italic M
        ),
        (
            "R",
            # Misspelt words ("resonse", "adsorbance") are reached through the word repair of title_role.
            r"(?i)detector|response|signal|intens|absorbance|transmittance"
            r"|\bA\s*\d{3}\b|\bUV\d*\b|\bELSD?\b|\bd?RI\b|\bLS\b|\bmV\b|a\.\s*u\.",
        ),
        # A volume ratio such as V_THF / V_total (subscripts removed by normalise_title) is a volume fraction.
        ("COMP", r"(?i)%|\bwt\b|\bvol\b|v/v|content|composition|fraction|(?-i:\bV\s*[A-Za-z]{2,}\s*/\s*V)"),
        ("TIME", r"(?i)\btime\b|\bmin(?:utes?)?\b|\bsec(?:onds?)?\b"),
        (
            "K",
            r"^\s*K\s*$|(?i:partition coefficient|distribution coefficient|retention factor|capacity factor)"
            r"|\blog\s*k\b|\bln\s*k\b",
        ),
        ("N", r"^\s*[Nnm]\s*$|\bDP\b|(?i:chain length|degree of polymeri[sz]ation|number of (repeat|monomer))"),
        ("TEMP", r"(?i:temperature|°\s*c)"),
    )
)

_REPAIR_VOCABULARY = (
    "absorbance", "detector", "elution", "intensity", "mass", "molar", "molecular", "response", "retention",
    "signal", "volume", "weight",
)  # fmt: skip
# Correctly spelled words within edit distance 2 of the vocabulary, which must never be "repaired".
_REPAIR_BLOCKED = frozenset({"dilution", "detection", "detention", "evolution", "relation", "solution"})

_WEAK_ROLES = frozenset({"UNK", "TIME", "COMP"})  # catch-all matches that a repaired word may refine
_STRONG_ROLES = _E | frozenset({"M", "R"})

_DASHES = "‐‑‒–—―−﹣－"
_TITLE_TRANSLATION = str.maketrans({**{c: "-" for c in _DASHES}, "_": None, "{": None, "}": None, "^": None})
_WORD = re.compile(r"[^\W_]+")
# A number with at most a short word after it is a peak or tick label read as a title, not a title ("1309.78 ln").
_NUMBER_AS_TITLE = re.compile(r"^\s*[-+]?(?:\d+[.,]\d+|\d{3,})(?:\s*[A-Za-z]{1,3})?\s*$")
_HOURS_UNIT = re.compile(r"(?i)[(\[]\s*h(?:rs?|ours?)?\s*[)\]]|/\s*h(?:rs?|ours?)?\b|\bhours?\b|\bhrs?\b")  # hours: reaction time, not elution
# "Concentration (M)": the symbol M is the molar-concentration unit (mol/L), not a molar mass.
_CONCENTRATION_WORD = re.compile(r"(?i)concentration|\bconc\b")
_MOLAR_CONCENTRATION_UNIT = re.compile(r"[(\[/]\s*[mµμn]?M\s*[)\]]?\s*$")
_GREEK = re.compile(r"[Ͱ-Ͽ]")


def normalise_title(raw: str) -> str:
    """Normalise an axis title: NFKC, plain dashes, no ``_{}^``, single spaces, no printed multiplier."""
    multiplier = parse_axis_title(raw).multiplier
    text = raw.replace(multiplier, " ", 1) if multiplier else raw
    return " ".join(unicodedata.normalize("NFKC", text).translate(_TITLE_TRANSLATION).split())


def _role_match(text: str) -> tuple[str, int]:
    """The first matching role of a normalised title and the length of the match; ``UNK``, 0 if none."""
    for name, pattern in _ROLE_PATTERNS:
        match = pattern.search(text)
        if match is not None:
            return name, len(match.group(0).strip())
    return "UNK", 0


def _repair_words(text: str, cfg: ClassifyConfig) -> str:
    """Replace long garbled words by the nearest vocabulary word within the allowed edit distance."""

    def nearest(match: re.Match[str]) -> str:
        word = match.group(0)
        lowered = word.lower()
        if len(word) < cfg.repair_min_word_length or lowered in _REPAIR_BLOCKED or sum(c.isalpha() for c in word) < 4:
            return word
        distance, closest = min((_levenshtein(lowered, v, cfg.repair_max_distance), v) for v in _REPAIR_VOCABULARY)
        return closest if distance <= cfg.repair_max_distance else word

    return _WORD.sub(nearest, text)


def title_role(raw: Optional[str], conf: Optional[float] = None, cfg: Optional[ClassifyConfig] = None) -> tuple[str, bool]:
    """Return ``(role, repaired)`` for an axis title; ``repaired`` is True after an OCR-word repair.

    A missing title has the role ``NONE``, and so does a title with OCR confidence below
    ``cfg.min_title_conf``, unless a role pattern matched a long, distinctive stretch of it: the
    confidence is the mean over the title's words, and junk does not spell "elution volume". A title
    that matches no pattern has the role ``UNK``.
    """
    cfg = cfg or ClassifyConfig()
    if raw is None or not raw.strip():
        return "NONE", False
    text = normalise_title(raw)
    role, match_length = _role_match(text)
    if conf is not None and conf < cfg.min_title_conf and match_length < cfg.low_conf_min_match_length:
        return "NONE", False
    if role == "UNK" and _NUMBER_AS_TITLE.match(text):
        return "NONE", False
    if role == "M" and _CONCENTRATION_WORD.search(text) and _MOLAR_CONCENTRATION_UNIT.search(text):
        return "UNK", False  # a molar concentration: the quantity is outside the role vocabulary
    if role not in _WEAK_ROLES:
        return role, False
    # A garbled word can leave only the weak match ("Retentlon time" -> TIME), so retry those too.
    repaired, _ = _role_match(_repair_words(text, cfg))
    if repaired != role and (role == "UNK" or repaired in _STRONG_ROLES):
        return repaired, True
    return role, False


@dataclass(frozen=True)
class _AxisRead:
    """The role of one axis and how it was obtained."""

    role: str
    axis: Optional[Axis]  # this panel's own axis
    source: Optional[Axis]  # the axis the role came from (own axis, or a donor's when inherited)
    note: str
    donor: Optional[str] = None  # panel id the role was borrowed from (section 3.6); None for the panel's own title
    ticks_confirm: bool = False  # a borrowed role whose axis this panel prints with the donor's own tick values


def _title_text(axis: Optional[Axis]) -> Optional[str]:
    """The title as printed, or the parsed quantity and unit if only those are known."""
    if axis is None:
        return None
    raw = (axis.title_raw or "").strip()
    if raw:
        return raw
    return " ".join(part for part in (axis.quantity, axis.unit) if part) or None


def _axis_title_role(axis: Optional[Axis], cfg: ClassifyConfig) -> tuple[str, bool, bool]:
    """``(role, repaired, from_quantity)`` of an axis title.

    The title text decides. Only a title that names no role (``UNK``) is read again through the
    quantity that ``textparse`` parsed from it, which maps OCR readings of the m/z symbol ('miz',
    'm1z', 'mz') to 'm/z'; a title already matched (for example ``Mz``, a z-average molar mass) keeps
    its role.
    """
    if axis is None:
        return "NONE", False, False
    role, repaired = title_role(_title_text(axis), axis.title_conf, cfg)
    if role == "UNK" and (axis.quantity or "").strip().lower() == "m/z":
        return "MZ", False, True
    return role, repaired, False


def _numeric_tick_values(axis: Optional[Axis]) -> list[float]:
    return [] if axis is None else [t.value for t in axis.ticks if t.value is not None]


def _shares_with(axis: Axis, other: Axis, cfg: ClassifyConfig) -> bool:
    """Decide whether two axes are one shared axis or segments of one broken axis."""
    length = abs(axis.line_end - axis.line_start)
    if length <= 0.0:
        return False
    tol = cfg.shared_extent_tolerance * length
    broken = any(f.code == "broken_axis" for f in (*axis.flags, *other.flags))
    if broken and abs(axis.line_pos - other.line_pos) <= tol:
        return True
    if abs(axis.line_start - other.line_start) > tol or abs(axis.line_end - other.line_end) > tol:
        return False
    own = _numeric_tick_values(axis)
    theirs = _numeric_tick_values(other)
    if not own or not theirs:
        return True
    return float(np.mean([any(abs(v - t) <= 1e-9 * max(1.0, abs(t)) for t in theirs) for v in own])) >= cfg.shared_tick_agreement


def _repeats_in_grid(axis: Axis, other: Axis, cfg: ClassifyConfig) -> bool:
    """True if two panels of a grid print the same axis: same column (or row) and identical numeric ticks."""
    length = abs(axis.line_end - axis.line_start)
    if length <= 0.0 or abs(axis.line_pos - other.line_pos) > cfg.shared_extent_tolerance * length:
        return False
    own = _numeric_tick_values(axis)
    theirs = _numeric_tick_values(other)
    if len(own) < cfg.repeated_axis_min_ticks or len(own) != len(theirs):
        return False
    return all(any(abs(v - t) <= 1e-9 * max(1.0, abs(t)) for t in theirs) for v in own)


def _usable_role(axis: Optional[Axis], cfg: ClassifyConfig) -> Optional[str]:
    """The role of an axis whose title can be used, or None if its title carries no role to lend."""
    if axis is None:
        return None
    role, _, _ = _axis_title_role(axis, cfg)
    return None if role in ("NONE", "UNK") else role


def _donor(
    panel: Panel, axis: Optional[Axis], orientation: str, siblings: Sequence[Panel], cfg: ClassifyConfig
) -> Optional[tuple[str, Axis, str]]:
    """Find a sibling axis with a readable title that this axis may use (section 3.6), or None."""
    others = [p for p in siblings if p is not panel]
    named: list[str] = []
    if panel.inset_of is not None:
        named.append(panel.inset_of)
    if axis is not None:
        named.extend(str(f.details.get("source_panel")) for f in axis.flags if f.code == "shared_axis_calibration")
    for wanted in named:
        for other in others:
            if other.panel_id == wanted:
                role = _usable_role(other.axis(orientation), cfg)
                if role is not None:
                    return other.panel_id, other.axis(orientation), role
    if axis is None:
        return None
    aligned: list[tuple[bool, bool, float, str, Axis, str]] = []
    for other in others:
        candidate = other.axis(orientation)
        if candidate is None:
            continue
        role, _, _ = _axis_title_role(candidate, cfg)
        shares = _shares_with(axis, candidate, cfg)
        repeats = _repeats_in_grid(axis, candidate, cfg)
        # A grid axis repeats its neighbour even if the neighbour's title names no known role.
        if role == "NONE" or not (repeats or (shares and role != "UNK")):
            continue
        aligned.append((not shares, role == "UNK", abs(axis.line_pos - candidate.line_pos), other.panel_id, candidate, role))
    if not aligned:
        return None
    _, _, _, panel_id, candidate, role = min(aligned, key=lambda item: item[:4])
    return panel_id, candidate, role


def _ticks_confirm(axis: Optional[Axis], donor: Optional[Axis], cfg: ClassifyConfig) -> bool:
    """True if this panel prints the donor's tick values on its own axis: at least ``repeated_axis_min_ticks`` of them, and at
    least ``shared_tick_agreement`` of its own numeric ticks.

    The same numbers printed at the same place are the panel's own evidence that its axis is the donor's quantity. One or two
    matching values (0 and 100, say) are common to unrelated axes, hence the same minimum as a grid repeat; an axis without
    numeric ticks, or a segment of a broken axis (which continues the donor's range), confirms nothing.
    """
    own, theirs = _numeric_tick_values(axis), _numeric_tick_values(donor)
    if not own or not theirs:
        return False
    matched = sum(any(abs(v - t) <= 1e-9 * max(1.0, abs(t)) for t in theirs) for v in own)
    return matched >= cfg.repeated_axis_min_ticks and matched / len(own) >= cfg.shared_tick_agreement


def _read_axis(panel: Panel, orientation: str, axis_role: str, siblings: Sequence[Panel], cfg: ClassifyConfig) -> _AxisRead:
    """Assign one axis its role, inheriting from a shared axis when its own title is absent."""
    axis = panel.axis(orientation, axis_role)
    name = f"{orientation}2" if axis_role == "secondary" else orientation
    title = _title_text(axis)
    conf = None if axis is None else axis.title_conf
    role, repaired, from_quantity = _axis_title_role(axis, cfg)
    if role != "NONE":
        how = "(repaired)" if repaired else "(quantity m/z)" if from_quantity else ""
        return _AxisRead(role, axis, axis, f"{name}_title:{title!r}->{role}{how}{_inherited_title_note(axis, name)}")
    if axis_role == "primary":
        donor = _donor(panel, axis, orientation, siblings, cfg)
        if donor is not None:
            panel_id, source, inherited = donor
            return _AxisRead(
                inherited, axis, source, f"inherited_axis_role:{name}={inherited} from panel {panel_id}", panel_id, _ticks_confirm(axis, source, cfg)
            )
    if title is None:
        return _AxisRead("NONE", axis, axis, f"{name}_title:missing")
    reason = "a number, not a title" if conf is None or conf >= cfg.min_title_conf else f"below confidence ({conf:.0f})"
    return _AxisRead("NONE", axis, axis, f"{name}_title:{title!r} {reason}")


def _inherited_title_note(axis: Optional[Axis], name: str) -> str:
    """Note for a title that axes.py inherited from an aligned panel (title_source "inherited")."""
    if axis is None or axis.title_source != "inherited":
        return ""
    source_panel = next((f.details.get("source_panel") for f in axis.flags if f.code == "axis_title_inherited"), None)
    return f" (inherited_axis_title:{name} from panel {source_panel})" if source_panel else " (inherited_axis_title)"


# --- Section 3.2: text evidence --------------------------------------------------------------

_NAMED_CD_WORD = re.compile(r"(?i)\b([a-z]{6,10})\s+(?:conditions?\s+)?diagrams?\b")
_NAMED_CAL = re.compile(r"(?i)\bcalibration\b(?!\s+(?:standards?|kit|samples?))")
_CT = re.compile(
    r"(?i)critical\s+(?:conditions?|points?|compositions?|range|adsorption|eluent|temperature|solvent)"
    r"|\b(?-i:CAPs?|CPA|CCP)\b|\bLCCC\b|\bLC[- ]?CC\b|\bLC[- ]?CAP\b|\bLACCC\b|T\s*(?-i:CAP)"
    r"|exclusion[- ]adsorption\s+transition|critical\s+curve"
)
_MMD = re.compile(r"(?i)molar\s+mass\s+distributions?|molecular\s+weight\s+distributions?|mass\s+distributions?|\bMMDs?\b|\bMWDs?\b")
_CHROM = re.compile(r"(?i)chromatograms?|elugrams?|\btraces?\b|elution\s+profiles?|chemigrams?")
_CONTOUR = re.compile(r"(?i)contour|\b2D\b|two[- ]dimensional|\bLC\s*[x×]\s*SEC|\bLC\s*/\s*SEC|\bLCCC\s*[x×]\s*SEC|on-?flow")
_COSY = re.compile(r"(?i)COSY|\b2D\b")
_MS = re.compile(r"(?i)MALDI|\bESI\b|mass\s+spectr|(?-i:\bMS\b)")
_KIN = re.compile(r"(?i)kinetic|conversion|polymeri[sz]ation\s+time|reaction\s+time|propagation")
# Wording of a reaction followed in time. It does not name a kinetics plot, but a bare time axis beside it can be
# reaction time, so it blocks reading that axis as elution (3.4) without deciding "kinetics".
_REACTION_CONTEXT = re.compile(
    r"(?i)polymeri[sz](?:ation|ed|ing)|\bmonomers?\b|\binitiat|\b(?:ATRP|RAFT|NMP|ROP|ROMP)\b"
    r"|\b(?:evolution|growth|increase|decrease|development|change)\b.{0,60}?\b(?:with|over|versus|vs\.?|against)\s+(?:the\s+)?(?:reaction\s+)?time\b"
    r"|\b(?:with|over)\s+(?:the\s+)?(?:reaction\s+)?time\b|\btime\s+course\b|\baliquots?\b"
)
_OVERLAY = re.compile(r"(?i)\b(?:MALS|MALLS|LALLS|RALLS|viscometr|light[- ]scattering|triple detection)|overlaid|overlay")
_GRADIENT = re.compile(r"(?i)gradient")
# Elution or retention named in words, or by its symbol (t_e, t_R, V_e, V_R as printed in a caption).
_ELUTION_WORDS = re.compile(
    r"(?i)\belut(?:ion|ed|ing|es)\b|\belugrams?\b|\bretention\s+(?:times?|volumes?)\b|\bretained\b"
    r"|(?-i:\bt_?[eER]\b|\bV_?[eR]\b)"
)
_VC_CAP = re.compile(
    r"(?i)(?:different|various|varying|several)\s+(?:[a-z-]+\s+){0,3}(?:compositions?|temperatures?|eluents?|solvent\s+mixtures?)"
    r"|as\s+a\s+function\s+of\s+.{0,40}(?:composition|temperature)"
)
_NUMBER = r"\d+(?:[.,]\d+)?"
# A pair of numbers followed by a molar-mass unit ("PS 1-3 kDa", "2-5 kg/mol") is a mass range of the standards, not
# a condition; the lookahead also stops the second number from being cut short ("1-30 kDa" read as "1-3").
_MASS_UNIT_AFTER = r"(?!\d|[.,]\d|\s*(?:k?Da\b|g\s*/?\s*mol|kg\s*/?\s*mol))"
_COND = re.compile(rf"({_NUMBER})\s*[:/\-–]\s*({_NUMBER}){_MASS_UNIT_AFTER}|({_NUMBER})\s*%|({_NUMBER})\s*°?\s*C\b")
_BARE_NUMBER = re.compile(rf"^\s*{_NUMBER}\s*$")
_CONDITION_HEADER = re.compile(r"(?i)%|v/v|\bvol\b|wt|composition|eluent")
_CAPTION_MAPPING = re.compile(
    r"(?i)(?:numbers?|figures?|values?|labels?)\b.{0,40}\b(?:denote|indicate|refer|represent|correspond|give)"
    r"|(?:vol(?:ume)?\.?|wt\.?|weight)\s*-?%|\d\s*%\s*(?:v/v|by\s+vol|w/w)"
)
_ADDITIVE = re.compile(r"(?i)\badditive\b|\bsalt\b|\bTEA\b|triethylamine|\bLi(?:Br|Cl)\b|\bNaCl\b|\bTFA\b|formic acid|acetic acid")
# Whole names of the elution modes only: a word such as "interaction" or "exclusion" in a free-text label
# (a column name, "excluded standards") does not say that the series was run in that mode.
_MODE_PATTERNS = (
    ("SEC", re.compile(r"(?i)\bSEC\b|\bGPC\b|size[- ]exclusion")),
    ("LAC", re.compile(r"(?i)\bLAC\b|\bLC\s*-?\s*AD\b|liquid\s+adsorption|adsorption\s+(?:mode|chromatography|conditions?)|interaction\s+chromatography")),
    ("CC", re.compile(r"(?i)\bLCCC\b|\bLC\s*-?\s*CC\b|critical\s+(?:conditions?|point|mode|adsorption)|^\s*critical\s*$|\b(?-i:CAP)\b")),
)
_PANEL_MARKER = re.compile(r"(?<![A-Za-z0-9])\(?([a-hA-H])\)\s*[=:.,]?\s*")
_LONE_LETTER = re.compile(r"(?<![A-Za-z0-9])([a-hA-H])(?![A-Za-z0-9])")


@dataclass
class _Text:
    """Text evidence for one panel."""

    caption_available: bool = False
    clause: str = ""  # the caption text that applies to this panel
    clause_scope: str = "caption"
    scoped: list[str] = field(default_factory=list)  # citing sentences that apply to this panel
    labels: list[str] = field(default_factory=list)
    named_cd: Optional[str] = None  # where it was found, or None
    named_cal: Optional[str] = None
    ct: Optional[str] = None  # critical wording in the clause, the panel's labels or a scoped sentence: where, or None
    vc: Optional[str] = None  # varied condition in the panel's labels, clause or a scoped sentence: where, or None
    ct_elsewhere: Optional[str] = None  # critical wording only outside the panel's scope (may support "uncertain" only)
    vc_elsewhere: Optional[str] = None  # varied-condition wording only outside the panel's scope (likewise)
    varied: str = "composition"
    mode_text: bool = False
    mmd: bool = False
    chrom: bool = False  # CHROM in the clause
    contour: bool = False
    cosy: bool = False
    ms: bool = False  # MS wording in the clause
    ms_cited: bool = False  # MS wording in a sentence citing the panel (blocks a chromatogram; decides nothing)
    kin: bool = False
    reaction: bool = False  # reaction-in-time wording in the clause or scoped sentences (blocks time-as-elution with M)
    overlay: bool = False
    gradient: bool = False
    time_context: Optional[str] = None  # explicit elution wording in the clause or scoped sentences, or None
    # Caption wording that could not be attributed to this panel: the panel letters were not read and the wording
    # stands in some panel clauses but not in all (3.2). It is recorded and can support "uncertain" only.
    unattributed: list[str] = field(default_factory=list)


def _names_critical_diagram(text: str, cfg: ClassifyConfig) -> bool:
    """True if the text says "critical (conditions) diagram", tolerating OCR errors in "critical"."""
    return any(
        _levenshtein(m.group(1).lower(), "critical", cfg.named_critical_max_distance) <= cfg.named_critical_max_distance
        for m in _NAMED_CD_WORD.finditer(text)
    )


def _maybe(t: _Text, name: str) -> bool:
    """Wording that may apply to the panel: in its scope, or in the caption but not attributable to any panel.

    Unattributed wording decides nothing, but it blocks a decision that rests on that wording being absent (3.2).
    """
    return bool(getattr(t, name)) or name in t.unattributed or (name == "ms" and t.ms_cited)


def _caption_segments(caption: str) -> tuple[str, dict[str, str]]:
    """Split a caption at panel markers running in order from ``a`` (at least two markers).

    Returns the text before the first marker and each panel's segment. Without such markers the
    segments are empty and the prefix is the whole caption.
    """
    expected = "a"
    chosen: list[re.Match[str]] = []
    for match in _PANEL_MARKER.finditer(caption):
        if match.group(1).lower() == expected:
            chosen.append(match)
            expected = chr(ord(expected) + 1)
    if len(chosen) < 2:
        return caption, {}
    segments: dict[str, str] = {}
    for index, match in enumerate(chosen):
        end = chosen[index + 1].start() if index + 1 < len(chosen) else len(caption)
        segments[match.group(1).lower()] = caption[match.end() : end]
    return caption[: chosen[0].start()], segments


def _panel_letters(panel: Panel) -> set[str]:
    """Lower-case panel letters a-h from the printed label or panel id ("(a)", "A", "B,C")."""
    for text in (panel.printed_label, panel.panel_id):
        if text:
            letters = {m.group(1).lower() for m in _LONE_LETTER.finditer(text)}
            if letters:
                return letters
    return set()


def _is_single_panel(panel: Panel) -> bool:
    return panel.panel_id == "main"


def _letters_in_reference(text: str) -> set[str]:
    """Expand the letters of a reference such as "a-d", "(a) and (c)" or "b, c"."""
    letters: set[str] = set()
    # Any printed dash counts as a range mark, the minus sign (U+2212) of many PDF text layers included.
    tokens = re.finditer(rf"(?<![A-Za-z])([a-hA-H])(?![A-Za-z])|([-{_DASHES}]|\bto\b)", text)
    previous: Optional[str] = None
    pending_range = False
    for token in tokens:
        letter = token.group(1)
        if letter is None:
            pending_range = previous is not None
            continue
        letter = letter.lower()
        if pending_range and previous is not None:
            letters.update(chr(c) for c in range(ord(previous), ord(letter) + 1))
        letters.add(letter)
        previous = letter
        pending_range = False
    return letters


def _sentence_letters(sentence: str, number: str) -> set[str]:
    """Panel letters that a citing sentence attaches to figure ``number``."""
    letter = r"\(?[a-hA-H]\)?"
    join = rf"\s*(?:[-{_DASHES},&]|and\b|to\b)\s*"
    first = rf"(?:(?<=\d)[a-hA-H](?![A-Za-z0-9])|\s*\([a-hA-H]\)|\s+[a-hA-H](?=\s*(?:[,;:.)\-{_DASHES}]|and\b|&)))"
    pattern = re.compile(rf"(?<![\d.]){re.escape(number)}({first}(?:{join}{letter}(?![A-Za-z0-9]))*)")
    found: set[str] = set()
    for match in pattern.finditer(sentence):
        found |= _letters_in_reference(match.group(1))
    return found


def _scoped_sentences(panel: Panel, cand: FigureCandidate, letters: set[str]) -> list[str]:
    """Citing sentences applying to this panel; an unscoped one cannot name a panel of a multi-panel figure."""
    if _is_single_panel(panel):
        return list(cand.mentions)
    if not letters or not cand.figure_number:
        return []
    return [s for s in cand.mentions if _sentence_letters(s, cand.figure_number) & letters]


def _series_labels(panel: Panel) -> list[str]:
    """Series and legend labels in order, without duplicates."""
    labels = [s.label for s in panel.series] + [str(e.get("label") or "") for e in panel.legend_entries]
    return list(dict.fromkeys(label.strip() for label in labels if label and label.strip()))


def _condition_key(match: re.Match[str]) -> tuple[str, ...]:
    """Normalised numbers of a COND match, so that 92:8 and 92/8 compare equal."""
    return tuple(g.replace(",", ".") for g in match.groups() if g)


def _varied_condition(labels: list[str], mapping: Callable[[], bool]) -> tuple[bool, str]:
    """Whether series labels carry a varied condition, and which kind of parameter it is.

    Bare numbers ("100", "75") say what they are only through a header among the labels or a mapping phrase in
    the panel's text ("numbers denote vol.-% MEK"). ``mapping`` answers whether such a phrase applies to this panel;
    it is asked only when the labels need it, so a phrase that cannot be attributed is recorded only where it
    would have mattered."""
    values = {_condition_key(m) for m in (_COND.search(label) for label in labels) if m}
    bare = sum(1 for label in labels if _BARE_NUMBER.match(label))
    header = any(_CONDITION_HEADER.search(label) and not _BARE_NUMBER.match(label) for label in labels)
    if bare >= 2 and (header or mapping()):
        return True, "composition"
    if len(values) < 2:
        return False, "composition"
    temperatures = {m.group(4) for m in (_COND.search(label) for label in labels) if m and m.group(4)}
    if len(temperatures) >= 2:
        return True, "temperature"
    if sum(1 for label in labels if _ADDITIVE.search(label)) * 2 > len(labels):
        return True, "additive"
    return True, "composition"


def _text_evidence(panel: Panel, cand: FigureCandidate, cfg: ClassifyConfig) -> _Text:
    """Collect the text evidence that applies to this panel."""
    caption = cand.caption or ""
    letters = _panel_letters(panel)
    prefix, segments = _caption_segments(caption)
    if _is_single_panel(panel) or not segments:
        clause, scope = caption, "caption"
    elif letters:
        clause = " ".join([prefix, *(segments.get(letter, "") for letter in sorted(letters))])
        scope = "panel:" + ",".join(sorted(letters))
    else:
        clause, scope = caption, "caption_unresolved_panel"
    unresolved = scope == "caption_unresolved_panel"
    scoped = _scoped_sentences(panel, cand, letters)
    labels = _series_labels(panel)
    joined_labels = " | ".join(labels)
    scoped_text = " ".join(scoped)
    unattributed: list[str] = []

    def in_clause(name: str, found: Callable[[str], object]) -> bool:
        """Wording in the panel's clause. With the panel letters unread, the whole caption stands in for the clause,
        and wording counts only where the caption says it of every panel: in the text before the first panel marker,
        or in every panel's clause alike. Wording in some clauses only describes some panel, and which one is unknown."""
        if not unresolved:
            return bool(found(clause))
        if found(prefix) or all(found(segment) for segment in segments.values()):
            return True
        if found(caption):
            unattributed.append(name)
        return False

    text = _Text(caption_available=bool(caption.strip()), clause=clause, clause_scope=scope, scoped=scoped, labels=labels)
    if in_clause("named_cd", lambda body: _names_critical_diagram(body, cfg)):
        text.named_cd = "caption"
    elif _names_critical_diagram(scoped_text, cfg):
        text.named_cd = "sentence"
    text.named_cal = "caption" if in_clause("named_cal", _NAMED_CAL.search) else "sentence" if _NAMED_CAL.search(scoped_text) else None
    # Evidence that decides a label is read with the panel's scope (3.2): its clause, its own labels and the
    # sentences citing it. The same wording elsewhere in the caption or in other citing sentences is kept apart.
    all_mentions = " ".join(cand.mentions)
    if in_clause("ct", _CT.search):
        text.ct = "caption"
    else:
        text.ct = next((where for where, body in (("legend", joined_labels), ("sentence", scoped_text)) if _CT.search(body)), None)
    if text.ct is None:
        text.ct_elsewhere = next((where for where, body in (("caption", caption), ("sentence", all_mentions)) if _CT.search(body)), None)

    # A caption mapping phrase goes through the same attribution as other wording (3.2): with the panel letters
    # unread, a phrase about another panel's numbers does not turn this panel's bare numbers into a condition.
    label_vc, varied = _varied_condition(labels, lambda: in_clause("vc_mapping", _CAPTION_MAPPING.search))
    clause_vc = _VC_CAP.search(clause) if in_clause("vc", _VC_CAP.search) else None
    sentence_vc = _VC_CAP.search(scoped_text)
    if label_vc:
        text.vc, text.varied = "legend", varied
    elif clause_vc or sentence_vc:
        match = clause_vc or sentence_vc
        text.vc = "caption" if clause_vc else "sentence"
        text.varied = "temperature" if "temperature" in match.group(0).lower() else "composition"
    else:
        text.vc_elsewhere = next((where for where, body in (("caption", caption), ("sentence", all_mentions)) if _VC_CAP.search(body)), None)
    named_modes = {name for name, pattern in _MODE_PATTERNS for label in labels if pattern.search(label)}
    text.mode_text = len(named_modes) >= 2

    text.mmd = in_clause("mmd", _MMD.search)
    text.chrom = in_clause("chrom", _CHROM.search)
    text.contour = in_clause("contour", _CONTOUR.search)
    text.cosy = in_clause("cosy", _COSY.search)
    text.ms = in_clause("ms", _MS.search)
    # Mass-spectrometry wording in a sentence citing the panel: a caption often says only "spectrum" and the text
    # names the instrument. It blocks a chromatogram but decides no mass spectrum, since a chromatogram's text can
    # mention MS analysis of its fractions.
    text.ms_cited = _MS.search(scoped_text) is not None
    text.kin = in_clause("kin", _KIN.search) or _KIN.search(scoped_text) is not None
    text.reaction = in_clause("reaction", _REACTION_CONTEXT.search) or _REACTION_CONTEXT.search(scoped_text) is not None
    text.overlay = in_clause("overlay", _OVERLAY.search) or _OVERLAY.search(scoped_text) is not None
    text.gradient = in_clause("gradient", _GRADIENT.search) or _GRADIENT.search(scoped_text) is not None
    # Only explicit elution or retention wording says what a bare time axis measures; critical wording does not
    # (a kinetics plot of samples later analysed by LCCC has the word nearby).
    elution_words = in_clause("elution_wording", _ELUTION_WORDS.search) or _ELUTION_WORDS.search(scoped_text) is not None
    text.time_context = "elution_wording" if elution_words else None
    text.unattributed = list(dict.fromkeys(unattributed))
    return text


# --- Section 3.3: series evidence ------------------------------------------------------------


@dataclass
class _Slopes:
    """Elution shift per decade of molar mass for each eligible series, as a fraction of the axis."""

    values: list[float] = field(default_factory=list)
    ranges: list[tuple[float, float]] = field(default_factory=list)  # log10 M interval of each eligible series
    sec_only: bool = False
    contrast: bool = False


def _is_dense(series: Series, cfg: ClassifyConfig) -> bool:
    """A continuous line or many points (a chromatogram drawn with symbols, or every vertex of a vector trace).

    Shape is not tested here: a line of 30 or more markers through a critical diagram is dense too, and
    is told apart from a trace by ``_is_trace``. Lines fitted to markers do not count.
    """
    return series.series_type == "continuous_curve" or (series.series_type == "measured_marker" and len(series.u) >= cfg.dense_min_points)


def _has_peak(series: Series, cfg: ClassifyConfig) -> bool:
    """True if a trace rises to an apex away from both ends of its extent (pixel test of shape)."""
    u, v = np.asarray(series.u, dtype=float), np.asarray(series.v, dtype=float)
    keep = np.isfinite(u) & np.isfinite(v)
    if int(keep.sum()) < 5:
        return False
    u, v = u[keep], v[keep]
    order = np.argsort(u, kind="stable")
    u, v = u[order], v[order]
    span = float(u[-1] - u[0])
    height = float(v.max() - v.min())
    if span <= 0.0 or height <= 0.0:
        return False
    apex = int(np.argmin(v))
    position = float(u[apex] - u[0]) / span
    if not cfg.peak_end_margin < position < 1.0 - cfg.peak_end_margin:
        return False
    return float(min(v[0], v[-1]) - v[apex]) >= cfg.peak_min_prominence * height


def _is_trace(series: Series, cfg: ClassifyConfig) -> bool:
    """A chromatographic trace: a dense line that rises to a peak and falls back toward its baseline on both sides.

    This separates a chromatogram trace from the other dense lines found on a molar-mass axis: curves drawn
    by hand through data points, polynomial fits and connecting lines rise or fall across the plot and never
    return to a baseline, and a crowd of markers is not dense. A series without pixel coordinates (the census
    simulation) cannot be tested, so a continuous curve is then taken as a trace by its type alone.
    """
    if not _is_dense(series, cfg):
        return False
    u, v = np.asarray(series.u, dtype=float), np.asarray(series.v, dtype=float)
    keep = np.isfinite(u) & np.isfinite(v)
    if not keep.any():
        return series.series_type == "continuous_curve"
    if not _has_peak(series, cfg):
        return False
    u, v = u[keep], v[keep]
    order = np.argsort(u, kind="stable")
    u, v = u[order], v[order]
    span = float(u[-1] - u[0])
    if float(np.max(np.diff(u))) > cfg.trace_max_gap * span:
        return False
    height = float(v.max() - v.min())
    apex = float(v.min())
    n_ends = max(3, int(round(cfg.trace_end_window * u.size)))
    return min(float(np.median(v[:n_ends])) - apex, float(np.median(v[-n_ends:])) - apex) >= cfg.trace_end_drop * height


def _peak_region(series: Series, cfg: ClassifyConfig) -> Optional[tuple[float, float]]:
    """Pixel extent along the x axis where a trace stands above its baseline, or None."""
    u, v = np.asarray(series.u, dtype=float), np.asarray(series.v, dtype=float)
    keep = np.isfinite(u) & np.isfinite(v)
    if int(keep.sum()) < 5:
        return None
    u, v = u[keep], v[keep]
    baseline, apex = float(np.percentile(v, 90)), float(v.min())
    if baseline <= apex:
        return None
    high = u[v <= baseline - cfg.peak_region_level * (baseline - apex)]
    return (float(high.min()), float(high.max())) if high.size else None


def _axis_span(read: _AxisRead) -> Optional[float]:
    """Absolute data span of an axis, taken from its limits or its calibration."""
    for axis in (read.axis, read.source):
        if axis is None:
            continue
        if axis.limits is not None:
            return abs(float(axis.limits[1]) - float(axis.limits[0]))
        if axis.calibration is not None and axis.line_end != axis.line_start:
            return abs(float(axis.calibration.px_to_value(axis.line_end)) - float(axis.calibration.px_to_value(axis.line_start)))
    return None


def _log_molar_mass(values: np.ndarray, read: _AxisRead) -> np.ndarray:
    """log10 M. A log-quantity title on a linear axis already plots log M; a log10 scale plots M."""
    axis = read.axis or read.source
    calibration = None if axis is None else axis.calibration or (read.source.calibration if read.source else None)
    if axis is not None and axis.is_log_quantity and (calibration is None or calibration.scale == "linear"):
        return values
    out = np.full(values.shape, np.nan)
    positive = values > 0.0
    out[positive] = np.log10(values[positive])
    return out


def _slope_evidence(panel: Panel, elution: _AxisRead, molar: _AxisRead, elution_is_x: bool, cfg: ClassifyConfig) -> _Slopes:
    """Compute section 3.3 slopes; empty when axes or calibrated series are unavailable."""
    width = _axis_span(elution)
    if width is None or width <= 0.0:
        return _Slopes()
    # Without a molar-mass calibration series.y holds fractions of the plot height, not molar masses.
    if molar.axis is None or molar.axis.calibration is None:
        return _Slopes()
    usable = [s for s in panel.series if s.y_axis_role == "primary" and s.x is not None and s.y is not None]
    pool = [s for s in usable if s.series_type == "measured_marker"]
    if not pool:
        pool = [s for s in usable if s.series_type in ("fitted_line", "connecting_line")]
    values: list[float] = []
    ranges: list[tuple[float, float]] = []
    for series in pool:
        elu = np.asarray(series.x if elution_is_x else series.y, dtype=float)
        mass = np.asarray(series.y if elution_is_x else series.x, dtype=float)
        log_m = _log_molar_mass(mass, molar)
        keep = np.isfinite(elu) & np.isfinite(log_m)
        if int(keep.sum()) < cfg.slope_min_points:
            continue
        elu, log_m = elu[keep], log_m[keep]
        decades = float(log_m.max() - log_m.min())
        if decades < cfg.slope_min_decades:
            continue
        values.append(float(elu[int(np.argmax(log_m))] - elu[int(np.argmin(log_m))]) / decades / width)
        ranges.append((float(log_m.min()), float(log_m.max())))
    if not values:
        return _Slopes()
    contrast = _mode_contrast(values, ranges, cfg)
    # SEC-only: every series SEC-like and none near-vertical relative to the others over the same mass range
    # (a series at -0.02 beside one at -0.17 is a critical line drawn slightly tilted, not an SEC calibration).
    sec_only = all(r <= cfg.sec_like_slope for r in values) and not contrast
    return _Slopes(values=values, ranges=ranges, sec_only=sec_only, contrast=contrast)


def _shared_fraction(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Overlap of two log M intervals as a fraction of the longer one."""
    longer = max(a[1] - a[0], b[1] - b[0])
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0])) / longer if longer > 0.0 else 0.0


def _mode_contrast(values: Sequence[float], ranges: Sequence[tuple[float, float]], cfg: ClassifyConfig) -> bool:
    """Slope contrast: the series show a change of elution mode (3.3).

    Either an SEC-like and an adsorption-like series coexist (opposite signs), or a steep series and a
    near-vertical one are compared over the same molar-mass range. A near-vertical stub that covers only
    one end of a steep series is what standards beyond the exclusion limit (or below total permeation) of
    an SEC column look like: they elute at one volume whatever their mass, without any change of mode.
    The same range requirement holds for opposite signs: such a stub, whose few points scatter, can show a
    slightly positive slope, so an SEC-like and an adsorption-like series count only over a shared range.
    Every series compared spans at least ``slope_min_decades`` (``_slope_evidence``).
    """
    if len(values) < 2:
        return False
    sec = [i for i, r in enumerate(values) if r <= cfg.sec_like_slope]
    lac = [i for i, r in enumerate(values) if r >= cfg.lac_like_slope]
    if any(_shared_fraction(ranges[i], ranges[j]) >= cfg.contrast_min_overlap for i in sec for j in lac):
        return True
    top = max(abs(r) for r in values)
    if top < cfg.contrast_min_slope:
        return False
    steep = [i for i, r in enumerate(values) if abs(r) >= cfg.contrast_min_slope]
    flat = [i for i, r in enumerate(values) if abs(r) <= cfg.contrast_max_ratio * top]
    return any(_shared_fraction(ranges[i], ranges[j]) >= cfg.contrast_min_overlap for i in steep for j in flat if i != j)


# --- Sections 3.4-3.7: routing ---------------------------------------------------------------

_NOT_DECIDING = frozenset({"K", "COMP", "NONE", "UNK"})
_AXIS_DECISIVE_RULES = frozenset({"R0", "R1", "R2", "R4", "R5", "R7", "R8", "R9"})
_UNCERTAIN_REASONS = {
    "U1": "molar mass against elution without decisive evidence for a critical diagram or a calibration",
    "U2": "molar mass against elution with a dense trace that is not an accepted overlay",
    "U3": "varied condition and slope contrast, with calibration wording for the panel",
    "U4": "molar mass axis with detector response or no y title, without distribution wording or a chromatogram trace with its wording",
    "U5": "bare time axis with molar mass, or with response and kinetic wording",
    # A curve plotted against the composition axis may pass the trace shape test (evidence
    # peak_shaped_curve_on_composition_axis) and is still the program or a profile; the reason names what is missing.
    "U6": "elution against chain length without calibration wording, or composition against elution without a detector "
    "trace on a response axis (a curve plotted against the composition axis is not counted as one, whatever its shape)",
    "U7": "an axis role is unreadable or missing and no rule resolved it",
    "U8": "the text names a figure type the axes cannot confirm",
    "U9": "an axis role taken from another panel would decide the panel, and the panel shows no evidence of its own for that "
    "decision (for a chromatogram: no continuous trace of its own)",
}
_UNSUPPORTED_SUBTYPES = frozenset({"contour_2d", "bar_chart", "schematic", "scheme"})
_CLASSIFICATION_FLAGS = frozenset({"classification_low_evidence", "classification_conflict", "unsupported_plot_type"})


@dataclass
class _Decision:
    label: str
    subtype: Optional[str]
    rule: str
    notes: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    text: bool = False  # text evidence supports this outcome


@dataclass
class _Facts:
    panel: Panel
    cand: FigureCandidate
    x: _AxisRead
    y: _AxisRead
    secondary: Optional[_AxisRead]
    text: _Text
    slopes: _Slopes
    cfg: ClassifyConfig


def _uncertain(code: str, rule: Optional[str] = None, notes: Sequence[str] = ()) -> _Decision:
    return _Decision("uncertain", code, rule or code, list(notes) + [f"reason:{_UNCERTAIN_REASONS[code]}"])


def _has_printed_labels(axis: Optional[Axis]) -> bool:
    """True if the axis has tick labels; labels that could not be read still count as printed."""
    if axis is None:
        return False
    if any(t.value is not None or (t.label or "").strip() for t in axis.ticks) or any(f.code == "tick_labels_unreadable" for f in axis.flags):
        return True
    return len(axis.ticks) >= 2  # tick marks with no label read: the labels are unreadable rather than absent


def _ticks_below(read: _AxisRead, limit: float) -> bool:
    """True if the axis has numeric ticks and all of them are below ``limit``."""
    values = _numeric_tick_values(read.axis)
    return bool(values) and max(abs(v) for v in values) < limit


def _has_numeric_ticks(read: _AxisRead) -> bool:
    return bool(_numeric_tick_values(read.axis)) or bool(_numeric_tick_values(read.source))


def _two_numeric_dimensions(f: _Facts) -> bool:
    """R1: a genuine map prints numeric tick labels on both axes; one title alone can be a neighbour's, misread."""
    return _has_numeric_ticks(f.x) and _has_numeric_ticks(f.y)


def _is_fragment_title(read: _AxisRead, cfg: ClassifyConfig) -> bool:
    """A scrap read as a title (at most three letters), which carries no information about the axis.

    A short title that names a quantity is not a scrap: one printed as a symbol with a unit ("λ (nm)"), as
    parsed by ``textparse``, or one containing a Greek letter, which is a deliberate quantity symbol (λ, η, ν).
    """
    title = _title_text(read.source)
    if title is None or sum(c.isalpha() for c in title) > cfg.fragment_max_letters:
        return False
    if _GREEK.search(title):
        return False
    if _non_elution_unit_title(read) is not None:
        return False
    parsed = parse_axis_title(title)
    return not (parsed.quantity and parsed.unit)


# Units an elution axis is printed in: volume or time. A title that is a unit alone keeps its dimension even when the
# quantity symbol was lost (OCR missing "λ" in "λ (nm)"), and any other unit rules elution out. Volumes are also
# printed in cm³ ("V_e (cm3)", older SEC literature).
_ELUTION_UNIT = re.compile(r"(?i)^\s*[(\[]?\s*(?:[mµμu]?l|cm(?:\^?3|³)|min|s|sec|h|hrs?)\s*[)\]]?\s*$")


def _non_elution_unit_title(read: _AxisRead) -> Optional[str]:
    """The unit, if the axis title is a unit alone (no quantity) and not a unit of volume or time, else None."""
    title = _title_text(read.source)
    if title is None:
        return None
    parsed = parse_axis_title(title)
    if parsed.quantity or not parsed.unit or _ELUTION_UNIT.match(parsed.unit):
        return None
    return parsed.unit


def _labels_non_numeric(axis: Optional[Axis]) -> bool:
    if axis is None:
        return False
    labelled = [t for t in axis.ticks if (t.label or "").strip()]
    return bool(labelled) and all(t.value is None for t in labelled)


def _category_labels_as_title(read: _AxisRead, cfg: ClassifyConfig) -> bool:
    """R16: category labels read as the axis title ("PS-1 PS-2 PS-3 ..."), one word per tick mark.

    A row of category names under a bar chart has no numeric tick value, and when the labels are
    assembled into one line they arrive as a title that names no role, with as many words as there
    are tick marks (one more or one less when the marks bound the categories).
    """
    axis = read.axis
    if read.role != "UNK" or axis is None or _numeric_tick_values(axis):
        return False
    words = (_title_text(axis) or "").split()
    return len(words) >= cfg.category_min_labels and abs(len(words) - len(axis.ticks)) <= 1


def _family_subtype(varied: str) -> str:
    return f"{varied}_family"


def _secondary_molar_mass(f: _Facts) -> tuple[Optional[str], list[str]]:
    """Subtype of an (E,R) chromatogram with a molar-mass axis on the right, and any conflict."""
    series = [s for s in f.panel.series if s.y_axis_role == "secondary"]
    dense = [s for s in series if _is_dense(s, f.cfg)]
    traces = [s for s in f.panel.series if s.y_axis_role == "primary" and s.series_type == "continuous_curve"]
    region = next((r for r in (_peak_region(s, f.cfg) for s in traces) if r is not None), None)
    if f.text.named_cal:
        return "calibration_overlay", []
    confined = False
    if dense and region is not None:
        margin = f.cfg.peak_region_tolerance * (region[1] - region[0])
        confined = all(region[0] - margin <= float(np.min(s.u)) and float(np.max(s.u)) <= region[1] + margin for s in dense)
    if f.text.overlay or confined:
        return "molar_mass_overlay", []
    for s in series:
        if _is_dense(s, f.cfg) or s.y is None:
            continue
        values = np.asarray(s.y, dtype=float)
        values = values[np.isfinite(values) & (values > 0.0)]
        if values.size >= 2 and float(np.log10(values.max() / values.min())) >= f.cfg.overlay_broad_decades:
            return "calibration_overlay", []
    return None, ["secondary molar-mass axis without overlay or calibration evidence"]


def _chromatogram(f: _Facts, rule: str, swapped: bool, subtype: Optional[str] = None) -> _Decision:
    """A chromatogram row: axes decide, and contrary caption wording becomes a conflict."""
    notes = ["axes_swapped"] if swapped else []
    conflicts: list[str] = []
    if f.secondary is not None:
        notes.append(f"secondary:{f.secondary.role}")
        if f.secondary.role == "M":
            subtype, secondary_conflicts = _secondary_molar_mass(f)
            conflicts.extend(secondary_conflicts)
        elif f.secondary.role == "COMP":
            subtype = "gradient_overlay" if f.text.gradient else "composition_overlay"
    if f.text.named_cd:
        conflicts.append(f"named_cd:{f.text.named_cd} but the axes are those of a chromatogram")
    if subtype == "molar_mass_overlay" and f.text.overlay:
        notes.append("overlay_wording")
    return _Decision("chromatogram", subtype, rule, notes, conflicts, text=f.text.chrom or f.text.gradient or f.text.overlay)


def _elution_inferred(f: _Facts) -> bool:
    """True if the elution role of the panel was read from a bare time axis (3.4), not printed."""
    return any(read.role in _E and "time_axis_read_as_elution" in read.note for read in (f.x, f.y))


def _route_molar_mass_elution(f: _Facts) -> _Decision:
    """Section 3.5: molar mass against elution.

    A decided critical diagram needs the authors' name for it, or evidence scoped to this panel (its clause,
    its labels, sentences citing it) together with series that show a change of elution mode. Calibration
    wording for the panel rules a critical diagram out, and so do SEC-like slopes alone.
    """
    t, cfg, panel = f.text, f.cfg, f.panel
    swapped = f.x.role == "M"
    base = ["axes_swapped"] if swapped else []
    if any(_is_trace(s, cfg) for s in panel.series) and (t.overlay or (f.secondary is not None and f.secondary.role == "R")):
        subtype = "calibration_overlay" if t.named_cal else "molar_mass_overlay"
        conflicts = [f"named_cd:{t.named_cd} but a chromatographic trace carries the molar masses"] if t.named_cd else []
        return _Decision("chromatogram", subtype, "D1", [*base, "peak_trace"], conflicts, text=t.overlay)
    if any(_is_trace(s, cfg) for s in panel.series):
        return _uncertain("U2", "D2", [*base, "chromatographic_trace"])
    slopes = f.slopes
    mc = slopes.contrast or t.mode_text
    mc_notes = [*(["slope_contrast"] if slopes.contrast else []), *(["mode_text:labels"] if t.mode_text else [])]
    vc_notes = [f"vc:{t.vc}"] if t.vc else []
    ct_notes = [f"ct:{t.ct}"] if t.ct else []
    elsewhere = [*([f"ct_outside_panel:{t.ct_elsewhere}"] if t.ct_elsewhere else []), *([f"vc_outside_panel:{t.vc_elsewhere}"] if t.vc_elsewhere else [])]
    family = _family_subtype(t.varied)
    # With the panel letters unread, caption wording said of every panel decides only where the panel's own series
    # do not contradict it (3.2): a name "critical diagram" over series that are all SEC-like, or "calibration" over
    # series that show a change of elution mode, may belong to another panel of the figure.
    figure_wide = t.clause_scope == "caption_unresolved_panel"
    if figure_wide and t.named_cd == "caption" and not t.named_cal and slopes.sec_only:
        decision = _uncertain("U1", "D3", [*base, f"named_cd:{t.named_cd}", "sec_only", *vc_notes, *ct_notes, *elsewhere])
        decision.conflicts.append("figure-wide critical-diagram wording, but the panel's series are all SEC-like")
        return decision
    if figure_wide and t.named_cal == "caption" and not t.named_cd and mc:
        decision = _uncertain("U1", "D7", [*base, f"named_cal:{t.named_cal}", *mc_notes, *vc_notes, *ct_notes, *elsewhere])
        decision.conflicts.append("figure-wide calibration wording, but the panel's series show a change of elution mode")
        return decision
    if t.named_cd and t.named_cal:
        # The panel's own text names it both ways (a calibration measured at critical conditions, or a
        # caption covering two plots in one clause): the name cannot decide, and a calibration is never a
        # critical diagram, so neither label is forced.
        decision = _uncertain("U1", "D3", [*base, f"named_cd:{t.named_cd}", f"named_cal:{t.named_cal}", *vc_notes, *ct_notes, *mc_notes])
        decision.conflicts.append(f"named_cd:{t.named_cd} and named_cal:{t.named_cal} for the same panel")
        return decision
    if t.named_cd and "named_cal" in t.unattributed:
        return _uncertain("U1", "D3", [*base, f"named_cd:{t.named_cd}", "named_cal_unattributed", *vc_notes, *ct_notes, *mc_notes])
    if t.named_cd:
        subtype = family if t.vc else "named"
        return _Decision("critical_diagram", subtype, "D3", [*base, f"named_cd:{t.named_cd}", *vc_notes, *ct_notes, *mc_notes], text=True)
    if t.named_cal and t.vc and mc:
        return _uncertain("U3", "D4", [*base, *vc_notes, *mc_notes, *ct_notes, f"named_cal:{t.named_cal}"])
    # A name in the caption that cannot be attributed to the panel (3.2) decides nothing, but the panel may be the
    # plot it names, so it blocks the opposite decision: a calibration name blocks an unnamed critical diagram
    # (D5, D6, D8) and a critical-diagram name blocks a calibration (D7, D9).
    unattributed_names = [f"{name}_unattributed" for name in ("named_cd", "named_cal") if name in t.unattributed]
    if t.named_cal and "named_cd" in t.unattributed:
        return _uncertain("U1", "D7", [*base, f"named_cal:{t.named_cal}", *unattributed_names, *mc_notes, *ct_notes])
    if t.named_cal:
        conflicts = [f"named_cal:{t.named_cal} but the series show mode contrast"] if mc else []
        return _Decision("other", "calibration_curve", "D7", [*base, f"named_cal:{t.named_cal}", *mc_notes, *ct_notes], conflicts, text=True)
    if _elution_inferred(f):
        # A bare time axis read as elution is itself an inference; it cannot carry an unnamed decision.
        return _uncertain("U1", "D10", [*base, "elution_role_inferred", *vc_notes, *ct_notes, *mc_notes, *elsewhere])
    if slopes.sec_only:
        # A mapping phrase that may describe this panel's bare-number labels is a possible varied condition, like
        # condition wording elsewhere in the caption: it blocks the unnamed calibration (D9) without deciding anything.
        possible_vc = t.vc_elsewhere or "vc_mapping" in t.unattributed
        if t.vc or t.ct or t.mode_text or t.ct_elsewhere or possible_vc or "named_cd" in t.unattributed or not t.caption_available:
            return _uncertain("U1", "D10", [*base, "sec_only", *vc_notes, *ct_notes, *mc_notes, *elsewhere])
        return _Decision("other", "calibration_curve", "D9", [*base, "sec_only"])
    if "named_cal" in t.unattributed and ((t.vc and mc) or (t.vc and t.ct) or (mc and t.ct)):
        return _uncertain("U1", "D10", [*base, *vc_notes, *mc_notes, *ct_notes, *unattributed_names])
    if t.vc and mc:
        return _Decision("critical_diagram", family, "D5", [*base, *vc_notes, *mc_notes, *ct_notes], text=True)
    if t.vc and t.ct:
        return _Decision("critical_diagram", family, "D6", [*base, *vc_notes, *ct_notes], text=True)
    if mc and t.ct:
        return _Decision("critical_diagram", "two_series_contrast", "D8", [*base, *mc_notes, *ct_notes], text=True)
    return _uncertain("U1", "D10", [*base, *vc_notes, *ct_notes, *mc_notes, *elsewhere])


def _wording_sources(t: _Text, name: str) -> str:
    """Where wording of one kind was found, in words a reader can check: the panel's own text, a citing sentence,
    or caption wording that cannot be attributed to the panel and may describe another one (3.2)."""
    sources = []
    if getattr(t, name):
        if t.clause_scope.startswith("panel:"):
            sources.append("the panel's caption clause")
        elif t.clause_scope == "caption_unresolved_panel":
            sources.append("caption wording said of every panel")
        else:
            sources.append("the caption")
    if name == "ms" and t.ms_cited:
        sources.append("a sentence citing the panel")
    if name in t.unattributed:
        sources.append("caption wording that may describe another panel")
    return " and in ".join(sources) or "no text"


def _route(f: _Facts) -> _Decision:
    """Section 3.4 routing table; the first matching row wins."""
    x, y = f.x.role, f.y.role
    t, panel = f.text, f.panel

    def pair(first: frozenset[str], second: frozenset[str]) -> bool:
        return (x in first and y in second) or (x in second and y in first)

    if not panel.axes or f.cand.is_scheme:
        return _Decision("other", "scheme", "R0", ["no_axes" if not panel.axes else "scheme_caption"])
    if not _has_printed_labels(f.x.axis) and not _has_printed_labels(f.y.axis):
        return _Decision("other", "schematic", "R0", ["no_tick_labels"])
    if (pair(_E | _TIME, _E | _TIME) or pair(_PPM, _E | _TIME | _PPM) or pair(_WN, _E | _TIME)) and _two_numeric_dimensions(f):
        return _Decision("other", "contour_2d", "R1", text=t.contour)
    if pair(_M, _E) and (t.contour and not any(s.series_type != "other_line" for s in panel.series)):
        return _Decision("other", "contour_2d", "R2", ["contour_wording"], text=True)
    if pair(_PPM, _NONE) and t.cosy:
        return _Decision("other", "contour_2d", "R2", ["2d_nmr_wording"], text=True)
    if {x, y} <= _UNREADABLE and (t.contour or t.cosy) and not _maybe(t, "chrom") and (_has_numeric_ticks(f.x) or _has_numeric_ticks(f.y)):
        return _Decision("other", "contour_2d", "R2", ["2d_wording_on_unreadable_axes"], text=True)
    if x == "MZ" or (x == "NONE" and y in {"COMP", "R", "NONE"} and t.ms and not _ticks_below(f.x, f.cfg.min_mz_tick)):
        return _Decision("other", "mass_spectrum", "R3", text=t.ms)
    if x == "PPM":
        return _Decision("other", "nmr", "R4")
    if x == "WN":
        return _Decision("other", "ftir", "R4")
    if pair(_M, _W):
        return _Decision("other", "mwd", "R5", text=t.mmd)
    if pair(_M, _R | _NONE) and _has_numeric_ticks(f.x if x == "M" else f.y):
        if t.mmd:
            return _Decision("other", "mwd", "R6", ["mmd_wording"], text=True)
        if _maybe(t, "ms") and _maybe(t, "chrom") and (t.ms or t.chrom):
            decision = _uncertain("U4", "R6", ["ms_wording", "chrom_wording"])
            decision.conflicts.append(
                f"mass-spectrometry wording in {_wording_sources(t, 'ms')}; chromatogram wording in {_wording_sources(t, 'chrom')}; "
                "neither decides the panel"
            )
            return decision
        if t.ms:
            return _Decision("other", "mass_spectrum", "R6", ["ms_wording"], text=True)
        if t.chrom and "mmd" in t.unattributed:
            return _uncertain("U4", "R6", ["chrom_wording", "mmd_wording_unattributed"])
        if t.chrom:
            response = f.y if x == "M" else f.x
            dense_unscaled = not _has_numeric_ticks(response) and any(_is_dense(s, f.cfg) for s in panel.series)
            if any(_is_trace(s, f.cfg) for s in panel.series) or dense_unscaled:
                return _Decision("chromatogram", "calibrated_x", "R6", ["chrom_wording"], text=True)
            return _uncertain("U4", "R6", ["chrom_wording", "no_chromatographic_trace"])
        return _uncertain("U4", "R6")
    if (
        pair(_M, _UNK)
        and t.mmd
        and _has_numeric_ticks(f.x if x == "M" else f.y)
        and _is_fragment_title(f.y if x == "M" else f.x, f.cfg)
        and any(_is_trace(s, f.cfg) for s in panel.series)
    ):
        return _Decision("other", "mwd", "R6", ["mmd_wording", "ordinate_title_unread"], text=True)
    if pair(_E | _TIME, _R):
        if _TIME & {x, y} and _maybe(t, "kin"):
            return _uncertain("U5", "R7", ["kinetic_wording"])
        return _chromatogram(f, "R7", y in _E | _TIME)
    if pair(_E, _UNREADABLE):
        untitled = f.y if y in _UNREADABLE else f.x
        if untitled.role == "NONE" or _is_fragment_title(untitled, f.cfg) or t.chrom:
            if any(_is_trace(s, f.cfg) for s in panel.series) or (
                not _has_numeric_ticks(untitled) and any(_is_dense(s, f.cfg) for s in panel.series)
            ):
                return _chromatogram(f, "R8", y in _E)
            return _uncertain("U7", "R8")
    if x == "UNK" and y in {"R", "NONE"} and (unit := _non_elution_unit_title(f.x)) is not None:
        # The x title is a unit that no elution axis carries (a wavelength in nm, say): not a chromatogram, but
        # with the quantity unread nothing names the plot either.
        return _uncertain("U7", "R9", [f"unit_only_title:{unit}"])
    if (x == "NONE" or (x == "UNK" and _is_fragment_title(f.x, f.cfg))) and y in {"R", "NONE"}:
        # The x axis is not known to be elution, so the series itself must look like a chromatogram: a peak
        # trace, or (as in R8) a dense line under an ordinate without numbers. Two untitled numeric axes
        # could as well be a contour plot, so a bare (NONE,NONE) never decides on wording alone.
        unscaled_dense = not _has_numeric_ticks(f.y) and any(_is_dense(s, f.cfg) for s in panel.series)
        decided = (
            _has_numeric_ticks(f.x)
            and t.chrom
            and not _maybe(t, "ms")
            and (unscaled_dense or (y == "R" and any(_is_trace(s, f.cfg) for s in panel.series)))
        )
        if decided:
            return _chromatogram(f, "R9", False)
        if x == "NONE":
            return _uncertain("U7", "R9")
    if x in _E and y == "COMP":
        # A composition axis against elution is a chromatogram only with a detector trace on a response axis (a
        # secondary y axis read as detector response); a gradient program or a composition profile alone is not one
        # (3.6). A curve read against the composition axis is the program, whatever its shape: a program that
        # returns to its starting composition (re-equilibration) rises and falls like a peak.
        on_response = f.secondary is not None and f.secondary.role == "R"
        if on_response and any(_is_trace(s, f.cfg) for s in panel.series if s.y_axis_role == "secondary"):
            return _chromatogram(f, "R10", False, "composition_overlay")
        notes = ["gradient_wording"] if t.gradient else []
        if any(_is_trace(s, f.cfg) for s in panel.series if s.y_axis_role != "secondary"):
            notes.append("peak_shaped_curve_on_composition_axis")
        return _uncertain("U6", "R10", notes)
    if pair(_E, _M):
        return _route_molar_mass_elution(f)
    if pair(_E, _N):
        if t.named_cal:
            return _Decision("other", "calibration_curve", "R12", [f"named_cal:{t.named_cal}"], text=True)
        return _uncertain("U6", "R12")
    if pair(_TIME, _CONV) or pair(_CONV, _M) or pair(_CONV, _DISP):
        return _Decision("other", "kinetics", "R13", text=t.kin)
    if pair(_TIME, _M):
        if t.kin:
            return _Decision("other", "kinetics", "R13", ["kinetic_wording"], text=True)
        return _uncertain("U5", "R13")
    if (x == "COMP" and y in _E | _K | _M) or (y == "COMP" and x in _K | _M):
        return _Decision("other", "retention_vs_composition", "R14")
    if pair(_TEMP, _E | _K):
        return _Decision("other", "retention_vs_temperature", "R14")
    if pair(_TEMP, _COMP):
        return _Decision("other", "condition_map", "R14")
    if pair(_K, _N | _M):
        return _Decision("other", "retention_vs_chain_length", "R15")
    if _labels_non_numeric(f.x.axis) and x not in _E | _M:
        return _Decision("other", "bar_chart", "R16")
    if _category_labels_as_title(f.x, f.cfg):
        return _Decision("other", "bar_chart", "R16", ["category_labels_read_as_title"])
    if "NONE" not in (x, y) and not ({x, y} & (_E | _M)):
        return _Decision("other", "xy", "R16")
    return _uncertain("U7", "R16")


def _text_cannot_confirm(decision: _Decision, f: _Facts) -> bool:
    """U8: named wording that the axes cannot confirm, where the axes do not decide.

    A name found in the caption but not attributable to the panel (3.2) counts here: it cannot decide, but where the
    axes do not decide either, the panel may be the one it names.
    """
    if not (_maybe(f.text, "named_cd") or _maybe(f.text, "named_cal")) or decision.rule in _AXIS_DECISIVE_RULES:
        return False
    if (decision.rule == "R3" and f.x.role == "MZ") or (decision.rule == "R6" and decision.label != "uncertain"):
        return False
    return bool({f.x.role, f.y.role} & _NOT_DECIDING)


# Plot types that draw a detector signal (or a distribution) as a line against the axis: like a chromatogram, a
# continuous trace of the panel's own shows that it plots the same kind of signal as the panel it borrowed a role from.
_SIGNAL_SUBTYPES = frozenset({"mass_spectrum", "mwd", "nmr", "ftir"})


def _borrowed_role_check(decision: _Decision, f: _Facts) -> _Decision:
    """A role borrowed from another panel (3.6) may support a decision but never be the only thing that makes it.

    The decision stands if the panel's own roles (borrowed roles set aside) route to the same class and subtype. Otherwise the
    panel must show evidence of its own for the decision: for a chromatogram, a continuous trace (a chromatogram is a
    detector-response trace; markers or chromatogram wording alone do not show one); for a spectrum or distribution,
    such a trace or wording that supports the decision; for any other class, wording that supports the decision,
    category labels printed on its own axis (bar chart), or its own tick values repeating the donor's on every
    borrowed axis. Without it the panel is uncertain (U9), and the evidence names the borrowed role and what is missing.
    """
    borrowed = [(name, read) for name, read in (("x", f.x), ("y", f.y)) if read.donor is not None]
    if decision.label == "uncertain" or not borrowed:
        return decision
    own = _route(_panel_facts(f.panel, f.cand, f.cfg, ()))
    if (own.label, own.subtype) == (decision.label, decision.subtype):
        # The subtype is compared too: a borrowed role that changes only the subtype (other/retention_vs_chain_length
        # where the panel's own roles give other/mwd) still decides what the panel is said to show.
        return decision
    own_trace = any(s.series_type == "continuous_curve" for s in f.panel.series)
    if decision.label == "chromatogram":
        if own_trace:
            return decision
        missing = "no_own_trace"
    else:
        if (
            decision.text
            or decision.subtype == "bar_chart"
            or (decision.subtype in _SIGNAL_SUBTYPES and own_trace)
            or all(read.ticks_confirm for _, read in borrowed)
        ):
            return decision
        missing = "no_own_evidence"
    blocked = decision.label + (f"/{decision.subtype}" if decision.subtype else "")
    notes = [f"inherited_role_unconfirmed:{name}={read.role} from panel {read.donor}" for name, read in borrowed]
    return _uncertain("U9", decision.rule, [*notes, f"blocked:{blocked}", missing])


def _collapse_role(role: str) -> str:
    return "E" if role in _E else role


def _corroboration(f: _Facts) -> list[str]:
    """Units and log scale that support a molar-mass role; they never assign one."""
    notes: list[str] = []
    for read, name in ((f.x, "x"), (f.y, "y")):
        axis = read.source
        if read.role != "M" or axis is None:
            continue
        if axis.calibration is not None and axis.calibration.scale == "log10":
            notes.append(f"{name}_scale:log10")
        if axis.unit:
            notes.append(f"{name}_unit:{axis.unit}")
    return notes


def _finish(decision: _Decision, f: _Facts) -> Classification:
    """Assemble the evidence strings and the ordinal score."""
    t = f.text
    roles = f"roles:{_collapse_role(f.x.role)},{_collapse_role(f.y.role)}"
    evidence = [f"rule:{decision.rule}", roles, f.x.note, f.y.note]
    if f.secondary is not None:
        evidence.append(f.secondary.note)
    evidence.extend(_corroboration(f))
    evidence.extend(decision.notes)
    conflicts = list(decision.conflicts)
    if t.clause_scope != "caption":
        evidence.append(f"clause:{t.clause_scope}")
    if t.unattributed:
        evidence.append("caption_wording_unattributed:" + ",".join(t.unattributed))
    readable = "NONE" not in (f.x.role, f.y.role) and "UNK" not in (f.x.role, f.y.role)
    has_series = bool(f.slopes.values) or any(_is_dense(s, f.cfg) for s in f.panel.series)
    if f.panel.series:
        kinds = Counter(s.series_type for s in f.panel.series)
        evidence.append("series:" + ",".join(f"{name}={kinds[name]}" for name in sorted(kinds)))
    if f.slopes.values:
        evidence.append("slopes:" + ",".join(f"{r:+.3f}" for r in f.slopes.values))
        near_vertical = sum(abs(r) < f.cfg.lac_like_slope for r in f.slopes.values)
        if near_vertical:
            evidence.append(f"near_vertical_series:{near_vertical}")
    n_types = int(readable) + int(decision.text) + int(has_series)
    return Classification(decision.label, decision.subtype, n_types / 3.0, evidence, conflicts)


def _set_panel_flags(panel: Panel, result: Classification) -> None:
    """Record the classification flags on the panel, replacing those of any earlier call.

    An ``unsupported_plot_type`` flag with a subtype this module never assigns (the pipeline's
    ``stick_spectrum`` or ``perspective_3d`` gates) is not ours to withdraw and is kept.
    """
    panel.flags = [
        flag
        for flag in panel.flags
        if flag.code not in _CLASSIFICATION_FLAGS
        or (flag.code == "unsupported_plot_type" and flag.details.get("subtype") not in _UNSUPPORTED_SUBTYPES)
    ]
    if result.subtype in {"U7", "U8", "U9"} or result.score <= 1.0 / 3.0 + 1e-9:
        panel.flags.append(make_flag("classification_low_evidence", scope="panel", rule=result.subtype or result.label))
    if result.conflicts:
        panel.flags.append(make_flag("classification_conflict", "; ".join(result.conflicts), scope="panel"))
    if result.subtype in _UNSUPPORTED_SUBTYPES and not any(flag.code == "unsupported_plot_type" for flag in panel.flags):
        panel.flags.append(make_flag("unsupported_plot_type", scope="panel", subtype=result.subtype))


def _panel_facts(panel: Panel, cand: FigureCandidate, cfg: ClassifyConfig, siblings: Sequence[Panel]) -> _Facts:
    """Axis roles, text evidence and series evidence of one panel (3.1-3.4)."""
    x = _read_axis(panel, "x", "primary", siblings, cfg)
    y = _read_axis(panel, "y", "primary", siblings, cfg)
    secondary = _read_axis(panel, "y", "secondary", siblings, cfg) if panel.axis("y", "secondary") is not None else None
    text = _text_evidence(panel, cand, cfg)
    x, y = _read_time_as_elution(x, y, text)
    if x.role in _E and y.role in _M:
        slopes = _slope_evidence(panel, x, y, True, cfg)
    elif y.role in _E and x.role in _M:
        slopes = _slope_evidence(panel, y, x, False, cfg)
    else:
        slopes = _Slopes()
    return _Facts(panel, cand, x, y, secondary, text, slopes, cfg)


def classify_panel(
    panel: Panel,
    cand: FigureCandidate,
    cfg: Optional[ClassifyConfig] = None,
    siblings: Sequence[Panel] = (),
) -> Classification:
    """Classify one panel; ``siblings`` are the panels of the same figure, for shared-axis roles.

    The classification flags are written to ``panel.flags``, replacing those of an earlier call.
    """
    cfg = cfg or ClassifyConfig()
    facts = _panel_facts(panel, cand, cfg, siblings)
    decision = _route(facts)
    if _text_cannot_confirm(decision, facts):
        named = [f"{name}:{where}" for name, where in (("named_cd", facts.text.named_cd), ("named_cal", facts.text.named_cal)) if where]
        decision = _uncertain("U8", notes=named)
        decision.text = True
    decision = _borrowed_role_check(decision, facts)
    result = _finish(decision, facts)
    _set_panel_flags(panel, result)
    return result


def _read_time_as_elution(x: _AxisRead, y: _AxisRead, text: _Text) -> tuple[_AxisRead, _AxisRead]:
    """Read a bare time axis (role TIME) as an elution axis when the panel's own text settles it.

    Applies to a time axis paired with molar mass or with an unreadable (or absent) title: explicit elution
    or retention wording (or its symbol) in the panel's clause or scoped sentences, a named critical diagram
    or calibration, and for the unreadable case also chromatogram wording, settles it. Critical wording does
    not. Kinetic wording, or a time axis in hours, leaves the role alone, so a molar-mass plot against
    reaction time stays with R13; beside a molar-mass axis, wording of a reaction followed in time
    (polymerization, monomer, "evolution with time") leaves it alone too unless the figure is named.
    The reading is an inference: §3.5 decides no unnamed critical diagram or SEC calibration on it.
    """
    if "TIME" not in (x.role, y.role) or (x.role == "TIME" and y.role == "TIME") or _maybe(text, "kin"):
        return x, y
    time_axis, partner = (x, y) if x.role == "TIME" else (y, x)
    if partner.role not in _M | _UNREADABLE or _HOURS_UNIT.search(_title_text(time_axis.source) or ""):
        return x, y
    if partner.role in _M and _maybe(text, "reaction") and not (text.named_cd or text.named_cal):
        return x, y
    context = text.time_context
    if context is None and (text.named_cd or text.named_cal):
        context = "named_diagram_wording"
    if context is None and partner.role in _UNREADABLE and text.chrom:
        context = "chromatogram_wording"
    if context is None:
        return x, y
    read = replace(time_axis, role="ET", note=f"{time_axis.note}; time_axis_read_as_elution:{context}")
    return (read, y) if time_axis is x else (x, read)


_PRECEDENCE = ("critical_diagram", "chromatogram", "other", "uncertain")


def _names_something_else(t: _Text) -> bool:
    """True if the panel's clause names another plot type (blocks promotion to a family member)."""
    return any(_maybe(t, name) for name in ("named_cal", "mmd", "chrom", "contour", "kin"))


def _may_join_family(f: _Facts) -> bool:
    """A U1 panel may join a critical-diagram sibling only on evidence of its own (3.7).

    It needs critical or varied-condition wording scoped to itself (its clause, labels or citing sentences),
    or a change of elution mode in its own series (slope contrast, or labels naming two modes), together
    with printed elution and molar-mass axes and series that are not all SEC-like. The axes alone, an SEC
    calibration beside a critical diagram, or wording about another panel are not enough.
    """
    own = f.text.ct or f.text.vc or f.slopes.contrast or f.text.mode_text
    return bool(own) and not f.slopes.sec_only and not _elution_inferred(f) and not _names_something_else(f.text)


def _promote_family_panels(panels: Sequence[Panel], cand: FigureCandidate, cfg: ClassifyConfig) -> None:
    """Promote panels left at U1 when another panel of the figure is a critical diagram and their own evidence allows it.

    A promoted panel always carries ``classification_low_evidence``: part of its label rests on another panel.
    """
    if not any(p.classification.label == "critical_diagram" for p in panels):
        return
    for panel in panels:
        c = panel.classification
        if c.subtype != "U1" or not _may_join_family(_panel_facts(panel, cand, cfg, panels)):
            continue
        panel.classification = Classification(
            "critical_diagram", "panel_of_family", c.score, [*c.evidence, "promoted:another panel is a critical diagram"], c.conflicts
        )
        _set_panel_flags(panel, panel.classification)
        if not any(flag.code == "classification_low_evidence" for flag in panel.flags):
            panel.flags.append(make_flag("classification_low_evidence", scope="panel", rule="panel_of_family"))


def _summary(panels: Sequence[Panel]) -> Classification:
    """Figure-level label: critical_diagram > chromatogram > other (all) > uncertain."""
    results = [p.classification for p in panels]
    counts = Counter(c.label for c in results)
    if len(counts) == 1:
        label = results[0].label
    elif counts["critical_diagram"] or counts["chromatogram"]:
        label = next(name for name in _PRECEDENCE if counts[name])
    else:
        label = "uncertain"
    winners = [c for c in results if c.label == label]
    if len(counts) > 1:
        subtype = "mixed"
    else:
        subtypes = {c.subtype for c in results}
        subtype = next(iter(subtypes)) if len(subtypes) == 1 else None
    evidence = [f"panels:{len(results)}"]
    if len(counts) > 1:
        evidence.append("mixed:" + ",".join(f"{name}={counts[name]}" for name in _PRECEDENCE if counts[name]))
    for panel in panels:
        c = panel.classification
        evidence.append(f"panel:{panel.panel_id}={c.label}" + (f"/{c.subtype}" if c.subtype else ""))
    conflicts = [f"panel {p.panel_id}: {item}" for p in panels for item in p.classification.conflicts]
    return Classification(label, subtype, float(np.mean([c.score for c in winners])), evidence, conflicts)


def classify_figure(panels: Sequence[Panel], cand: FigureCandidate, cfg: Optional[ClassifyConfig] = None) -> Classification:
    """Classify every panel in view of the others, store the results on them, and summarise the figure.

    The summary follows docs/DEFINITIONS.md: critical_diagram if any panel is one, otherwise
    chromatogram if any panel is one, otherwise other if all panels are other, otherwise uncertain.
    A figure whose panels differ has subtype ``mixed`` and an evidence entry with the counts.
    """
    if not panels:
        return Classification("other", "scheme", 0.0, ["rule:R0", "no_axes"])
    cfg = cfg or ClassifyConfig()
    for panel in panels:
        panel.classification = classify_panel(panel, cand, cfg, siblings=panels)
    _promote_family_panels(panels, cand, cfg)
    return _summary(panels)
