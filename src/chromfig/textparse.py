"""Parse printed tick labels and axis titles, including common OCR noise.

Both parsers work on text as read from a figure. ``parse_tick_label`` returns
``None`` for anything that is not recognisably a number, and reports every
plausible reading of an ambiguous token so that calibration can choose.
``parse_axis_title`` records a printed scale factor but never applies it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

FORM_PLAIN = "plain"
FORM_DECIMAL_COMMA = "decimal_comma"
FORM_THOUSANDS = "thousands"
FORM_SCI = "sci"
FORM_POWER_OF_TEN = "power_of_ten"
FORM_K_SUFFIX = "k_suffix"


@dataclass
class ParsedNumber:
    """A numeric tick label; ``alternatives`` holds every plausible reading, ``value`` first."""

    value: float
    alternatives: list[float]
    form: str  # one of the FORM_* constants
    raw: str


@dataclass
class ParsedMultiplier:
    """A printed scale factor, as printed, with what it says about the printed numbers.

    ``factor`` is the number printed in the multiplier (1e-3 for "x 10^-3", 1e3 for
    "/ 10^3"), or None when the print does not name one number ("x103" may be 103 or
    10^3; "10E3" may be meant as 10^3 or read as 10 x 10^3). ``value_factor`` is the
    number by which a printed tick value must be multiplied to give the quantity; it is
    given only for forms whose direction is fixed by how they are written (``ratio``,
    ``unit``, ``offset``) and is None for every other form. Nothing here is ever applied
    to exported values.

    Forms: ``product`` (a power printed with the quantity, "M x 10^-3 (g/mol)",
    "10^-3 M", "Intensity x 10^3"; authors print it both for quantity x factor = printed
    value and for printed values in units of the factor, so no direction is given),
    ``ratio`` ("Intensity / 10^4": printed value = quantity / factor), ``unit`` (the
    prefixed-unit notation: a power with a positive exponent printed directly before the
    unit inside the unit bracket without a times sign, "(10^3 g/mol)", read literally),
    ``bracket`` (a factor alone in brackets with no unit, "(x1000)", or any other power in
    the unit bracket: "(x10^3 g/mol)", "(g/mol x10^-3)", "(10^-3 g/mol)"; read like a
    product, no direction), ``offset`` (a times-sign factor printed at the end of an axis, as
    plotting programs print it, "x10^3": value = printed value x factor),
    ``end_bracket`` (a bracketed power without a times sign at the end of an axis,
    "(10^3)"; no direction), ``trailing`` (a power printed after the unit bracket, whose
    direction cannot be told) and ``end_ratio`` (a slash form at the end of an axis,
    likewise undecided).
    """

    text: str
    form: str
    factor: Optional[float]
    value_factor: Optional[float]
    meaning: str


@dataclass
class ParsedTitle:
    """An axis title split into printed parts; ``multiplier`` is never applied to values.

    ``multiplier_detail`` describes the printed multiplier (see ``ParsedMultiplier``).
    ``multiplier_suspected`` is True when a power of ten is still printed in the quantity
    or unit after the multiplier (if any) was taken out: a scale factor may be present
    that the grammar did not recognise.
    """

    raw: str
    quantity: Optional[str] = None
    unit: Optional[str] = None
    multiplier: Optional[str] = None
    is_log: bool = False
    multiplier_detail: Optional[ParsedMultiplier] = None
    multiplier_suspected: bool = False


# --- tick labels ------------------------------------------------------------

_DASHES = "‐‑‒–—―−﹣－"
_SPACES = "            　"
_SUPERSCRIPT_CHARS = "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻"
_MULTIPLICATION_SIGNS = "×·⋅∙•*"

_CHAR_MAP = str.maketrans({**{c: "-" for c in _DASHES}, **{c: " " for c in _SPACES}})
_SUPERSCRIPT_MAP = str.maketrans(_SUPERSCRIPT_CHARS, "0123456789+-")
_SUPERSCRIPT_RUN = re.compile(f"[{_SUPERSCRIPT_CHARS}]+")
_TIMES_BEFORE_TEN = re.compile(rf"\s*[{re.escape(_MULTIPLICATION_SIGNS)}]\s*(?=10)")

# Marks that OCR fuses onto a label: tick marks become "-", "_" or "=", specks become quotes.
_LEADING_NOISE = " '\"`~_=:;"
_TRAILING_NOISE = " '\"`~_=:;-.,%"

_CONFUSIONS = str.maketrans({"O": "0", "l": "1", "I": "1", "|": "1", "S": "5"})

_SIGN = r"(?P<sign>[+-]?)\s*"
_MANTISSA = r"(?P<mantissa>\d+(?:[.,]\d*)?|[.,]\d+)"
_RAISED = r"(?:\^|\*\*)\s*[({]?\s*(?P<raised>[+-]?\d{1,2})\s*[)}]?"
# An integer part with at most one leading zero; "000" or "0500" is a truncated read.
_INTEGER = r"(?:0\d?|[1-9]\d*)"

_POWER = re.compile(rf"{_SIGN}10\s*{_RAISED}")
_POWER_FLAT = re.compile(rf"{_SIGN}10\s*(?:-\s*(?P<negative>\d)|\s+(?P<positive>\d{{1,2}}))")
_SCI_TIMES = re.compile(rf"{_SIGN}{_MANTISSA}\s*x\s*10\s*(?:{_RAISED}|(?P<flat>[+-]?\d{{1,2}}))?", re.I)
_SCI_E = re.compile(rf"{_SIGN}{_MANTISSA}\s*e\s*(?P<raised>[+-]?\d{{1,2}})", re.I)
_K_SUFFIX = re.compile(rf"{_SIGN}{_MANTISSA}\s*k", re.I)
_GROUPED = {
    ",": re.compile(rf"{_SIGN}(?P<groups>[1-9]\d{{0,2}}(?:,\d{{3}})+)(?P<fraction>\.\d+)?"),
    ".": re.compile(rf"{_SIGN}(?P<groups>[1-9]\d{{0,2}}(?:\.\d{{3}})+)(?P<fraction>,\d+)?"),
    " ": re.compile(rf"{_SIGN}(?P<groups>[1-9]\d{{0,2}}(?: \d{{3}})+)(?P<fraction>[.,]\d+)?"),
}
_DECIMAL_COMMA = re.compile(rf"{_SIGN}(?P<integer>{_INTEGER})?,(?P<fraction>\d+)")
_PLAIN = re.compile(rf"{_SIGN}(?P<number>{_INTEGER}(?:\.\d*)?|\.\d+)")
_SINGLE_DOT_GROUP = re.compile(r"[1-9]\d{0,2}\.\d{3}")
_FLATTENED_POWER = re.compile(r"10(?P<exponent>[1-9]\d?|0)")

_Reading = tuple[list[float], str]


def _exponent_number(sign: str, mantissa: str, exponent: int | str) -> float:
    """Build a float from decimal text, so that 1.1 x 10^3 is exactly 1100.0."""
    return float(f"{sign}{mantissa.replace(',', '.')}e{int(exponent)}")


def _read_grouped(text: str) -> Optional[_Reading]:
    """Read digit-grouped forms such as 10,000 or 1.000,5 or 10 000."""
    for separator, pattern in _GROUPED.items():
        match = pattern.fullmatch(text)
        if match is None:
            continue
        groups = match["groups"].split(separator)
        fraction = (match["fraction"] or "").replace(",", ".")
        if separator == "." and len(groups) == 2 and not fraction:
            continue  # "1.000" is an ordinary decimal first; see _read_plain
        readings = [float(f"{match['sign']}{''.join(groups)}{fraction}")]
        if separator == "," and len(groups) == 2 and not fraction:
            readings.append(float(f"{match['sign']}{groups[0]}.{groups[1]}"))
        return readings, FORM_THOUSANDS
    return None


def _read_plain(text: str) -> Optional[_Reading]:
    """Read an ordinary decimal and add the readings its digits leave open."""
    match = _PLAIN.fullmatch(text)
    if match is None:
        return None
    sign, number = match["sign"], match["number"]
    readings = [float(f"{sign}{number}")]
    if _SINGLE_DOT_GROUP.fullmatch(number):
        readings.append(float(f"{sign}{number.replace('.', '')}"))  # European grouping
    flattened = _FLATTENED_POWER.fullmatch(number)
    if flattened is not None:
        readings.append(_exponent_number(sign, "1", flattened["exponent"]))  # 10 with a raised digit
    return readings, FORM_PLAIN


def _read_clean(text: str) -> Optional[_Reading]:
    """Parse a normalised token into its readings and form, or return None."""
    if (match := _POWER.fullmatch(text)) is not None:
        return [_exponent_number(match["sign"], "1", match["raised"])], FORM_POWER_OF_TEN
    if (match := _POWER_FLAT.fullmatch(text)) is not None:
        exponent = f"-{match['negative']}" if match["negative"] else match["positive"]
        return [_exponent_number(match["sign"], "1", exponent)], FORM_POWER_OF_TEN
    if (match := _SCI_TIMES.fullmatch(text)) is not None:
        exponent = match["raised"] or match["flat"] or "1"
        return [_exponent_number(match["sign"], match["mantissa"], exponent)], FORM_SCI
    if (match := _SCI_E.fullmatch(text)) is not None:
        return [_exponent_number(match["sign"], match["mantissa"], match["raised"])], FORM_SCI
    if (match := _K_SUFFIX.fullmatch(text)) is not None:
        return [_exponent_number(match["sign"], match["mantissa"], 3)], FORM_K_SUFFIX
    if (reading := _read_grouped(text)) is not None:
        return reading
    if (match := _DECIMAL_COMMA.fullmatch(text)) is not None:
        number = f"{match['sign']}{match['integer'] or '0'}.{match['fraction']}"
        return [float(number)], FORM_DECIMAL_COMMA
    return _read_plain(text)


def _normalise_number(raw: str) -> str:
    """Map typographic variants to ASCII and strip marks fused onto the label."""
    text = raw.translate(_CHAR_MAP)
    text = _SUPERSCRIPT_RUN.sub(lambda m: "^" + m.group(0).translate(_SUPERSCRIPT_MAP), text)
    text = _TIMES_BEFORE_TEN.sub("x", text).replace("·", ".")
    return text.lstrip(_LEADING_NOISE).rstrip(_TRAILING_NOISE)


def parse_tick_label(raw: str) -> Optional[ParsedNumber]:
    """Parse one printed tick label; return None when the token is not a number.

    Letters are read as digits (O as 0; l, I and | as 1; S as 5) only when the
    token also holds a real digit and the substitution makes all of it numeric.
    """
    text = _normalise_number(raw or "")
    if re.search(r"[0-9]", text) is None:
        return None
    reading = _read_clean(text)
    if reading is None:
        reading = _read_clean(text.translate(_CONFUSIONS))
        if reading is not None and "|" in (text[0], text[-1]):
            without_pipe = _read_clean(text.strip("|"))  # a stray rule rather than a 1
            if without_pipe is not None:
                reading = reading[0] + without_pipe[0], reading[1]
    if reading is None:
        return None
    values, form = reading
    if re.match(r"-\s", text):
        values = values + [abs(values[0])]  # a spaced dash may be a tick mark, not a minus
    unique = list(dict.fromkeys(v + 0.0 for v in values))  # adding 0.0 turns -0.0 into 0.0
    return ParsedNumber(value=unique[0], alternatives=unique, form=form, raw=raw)


# --- decimal mark -----------------------------------------------------------

# One separator followed by exactly three digits, after one to three leading digits: "1,250",
# "10.000". Such a label is a decimal with three places if the mark is the decimal mark of the
# figure, and a grouped integer if it is the thousands separator. Nothing in the label decides.
_ONE_GROUP = re.compile(r"(?P<sign>[+-]?)\s*(?P<head>[1-9]\d{0,2})(?P<mark>[.,])(?P<tail>\d{3})")
# Forms that show which mark is the decimal mark (the value is that mark):
_DECIMAL_MARK_EVIDENCE = (
    # a fraction of other than three digits ("2,5", "0.25", "1,2500") or after a lone zero ("0,250")
    (re.compile(r"[+-]?\s*(?:\d+(?P<m1>[.,])(?:\d{1,2}|\d{4,})|0(?P<m2>[.,])\d+|(?P<m3>[.,])\d+)"), None),
    # four or more digits before the mark: never a thousands group ("1250,5")
    (re.compile(r"[+-]?\s*\d{4,}(?P<m1>[.,])\d+"), None),
    # two or more groups of three: the mark is the thousands separator, so the other one is decimal
    (re.compile(r"[+-]?\s*[1-9]\d{0,2}(?:(?P<g1>[.,])\d{3}){2,}"), "other"),
    # a group followed by the other mark and a fraction ("1,000.5", "1.000,5"); the last mark is decimal
    (re.compile(r"[+-]?\s*[1-9]\d{0,2}(?:[.,]\d{3})+(?P<m1>[.,])\d+"), None),
)


def separator_readings(raw: str) -> Optional[dict[str, float]]:
    """For a label such as "1,250" or "10.000": its value for each choice of the figure's decimal mark.

    Returns ``{decimal mark: value}`` with both marks as keys, or None when the label
    does not have this ambiguity. "1,250" gives {",": 1.25, ".": 1250.0}.
    """
    text = _normalise_number(raw or "")
    match = _ONE_GROUP.fullmatch(text)
    if match is None:
        return None
    sign, head, mark, tail = match["sign"], match["head"], match["mark"], match["tail"]
    other = "," if mark == "." else "."
    return {mark: float(f"{sign}{head}.{tail}") + 0.0, other: float(f"{sign}{head}{tail}") + 0.0}


def decimal_mark_evidence(raw: str) -> Optional[str]:
    """The decimal mark (',' or '.') that a printed number shows unambiguously, or None.

    "2,5", "0,250" and "1.000,5" show a decimal comma; "0.25", "1,000,000" and
    "1,000.5" show a decimal point. "1,250" and "10.000" show nothing.
    """
    text = _normalise_number(raw or "")
    if separator_readings(text) is not None:
        return None
    for pattern, rule in _DECIMAL_MARK_EVIDENCE:
        match = pattern.fullmatch(text)
        if match is None:
            continue
        marks = [value for key, value in match.groupdict().items() if value]
        if not marks:
            continue
        if rule == "other":
            return "," if marks[0] == "." else "."
        return marks[0]
    return None


# --- axis titles ------------------------------------------------------------

_OPENERS = "([{"
_CLOSERS = ")]}"
_QUANTITY_EDGE_NOISE = " ,;:/-"

_MINUS = rf"-{_DASHES}"
_RAISED_CHARS = f"[{_SUPERSCRIPT_CHARS}]+"
_SIGNED_DIGITS = rf"[+{_MINUS}]?\s*\d{{1,2}}"
_EXPONENT_MARK = rf"(?:\^|\*\*)\s*(?:\(\s*{_SIGNED_DIGITS}\s*\)|\{{\s*{_SIGNED_DIGITS}\s*\}}|{_SIGNED_DIGITS})"
_POWER_WITH_EXPONENT = rf"10\s*(?:{_EXPONENT_MARK}|[{_MINUS}+]\s*\d{{1,2}}|{_RAISED_CHARS})"
_TIMES_SIGN = rf"(?:(?<![A-Za-z0-9])[xX]|[×*·⋅∙•])"
_E_POWER = rf"10?[eE][+{_MINUS}]?\d{{1,2}}"  # 1E3, and 10E3 (which authors write for 10^3)
# A power of ten that stands as its own word with an explicit exponent mark: "10^-3", "10⁴", "1E3".
_STRICT_POWER = rf"(?:10\s*(?:{_EXPONENT_MARK}|{_RAISED_CHARS})|{_E_POWER})"
# (pattern, form). The first pattern that matches wins; see ``ParsedMultiplier`` for the forms.
# A "product" or "unit" match inside an open bracket is reclassified in ``_take_multiplier``: "unit" only for
# the prefixed unit "(10^3 g/mol)", "bracket" otherwise.
_MULTIPLIER_PATTERNS = (
    (re.compile(rf"{_TIMES_SIGN}\s*(?:{_POWER_WITH_EXPONENT}|10\d{{0,2}}(?!\d)|1[eE][-+]?\d{{1,2}}|1000+)"), "product"),
    (re.compile(rf"(?:/|÷)\s*(?:{_POWER_WITH_EXPONENT}|1000+)(?!\d)"), "ratio"),
    (re.compile(rf"^\s*(?:{_POWER_WITH_EXPONENT}|{_E_POWER})(?:\s*[xX×*·⋅]\s*|\s+)"), "product"),
    (re.compile(rf"(?<=[({re.escape('[')}{{])\s*(?:{_POWER_WITH_EXPONENT}|{_E_POWER})(?=[\s)\]}}])\s*"), "unit"),
    # A power written after the quantity without a times sign ("Mw 10^-3 (g/mol)"), or after the unit
    # bracket ("Molar mass (g mol^-1) 10^3"). Only explicit exponents count, never a bare number.
    (re.compile(rf"(?<![\w.^/\\]){_STRICT_POWER}(?![\w^])"), "product"),
)
_EMPTY_BRACKETS = re.compile(r"[(\[{]\s*[)\]}]")
# A power of ten left in the quantity or unit after the multiplier was taken out.
_RESIDUAL_POWER = re.compile(rf"10\s*(?:\^|\*\*|{_RAISED_CHARS})|(?<![\w.]){_E_POWER}(?!\w)")

# Axis-end multipliers: a times sign, a slash, or brackets around an explicit power. A bare
# number ("1000", "10^3", "103") is never one: it is as likely a tick label of a neighbouring axis.
# Exponent marks as in titles: "10^3", "10^(-3)", "10^{-3}" (TeX braces), "10**3".
_END_RAISED = r"(?:\^(?:\([-+]?\d{1,2}\)|\{[-+]?\d{1,2}\}|[-+]?\d{1,2})|\*\*[-+]?\d{1,2})"
_END_POWER = rf"(?:10(?:{_END_RAISED}|-\d{{1,2}}|\d{{0,2}})|1[eE][-+]?\d{{1,2}}|[1-9]0{{2,}})"
_END_EXPLICIT_POWER = rf"(?:10{_END_RAISED}|1[eE][-+]?\d{{1,2}})"
_END_MULTIPLIER_FORMS = (
    (re.compile(rf"[(\[]?[xX×*·⋅∙]{_END_POWER}[)\]]?"), "offset"),
    (re.compile(rf"[(\[]{_END_EXPLICIT_POWER}[)\]]"), "end_bracket"),
    (re.compile(rf"[(\[]?[/÷]{_END_POWER}[)\]]?"), "end_ratio"),
)
# A word that looks like an axis-end factor although the grammar above cannot read it: a times sign or
# slash before "10" or "1e", a bracket round a power, or e-notation as plotting programs print an offset
# ("1e3", and the additive "+1e3", whose meaning the grammar does not cover). Bare "10^3" or "1000" are not
# included: they are as likely a tick label of a neighbouring axis (see ``parse_axis_end_multiplier``).
_END_LOOKALIKE = (
    re.compile(r"[xX×*·⋅∙/÷]\(?(?:10|1[eE])"),
    re.compile(r"[(\[]10(?:\^|\*\*)"),
    re.compile(r"^[(\[]?[+-]?\d+(?:[.,]\d+)?[eE][+-]?\d{1,2}[)\]]?$"),
)
# Longest word (spaces removed) taken for an unread factor: the longest factor form, "(x10^{-12})",
# has 11 characters; a longer word is text, not an offset.
_END_LOOKALIKE_MAX_CHARS = 12


def _multiplier_factor(printed: str) -> Optional[float]:
    """The number a printed multiplier names, or None when the print names no single number."""
    core = re.sub(r"\s+", "", printed).replace("**", "^")
    core = re.sub(r"[()\[\]{}xX×*·⋅∙•/÷]", "", core)
    if re.fullmatch(r"10[eE].*", core):
        return None  # "10E3": 10^3 as meant by many authors, or 10 x 10^3 as written
    if core == "10":
        # "x10" with no exponent: a scale factor of ten is printed as 10^1 or not at all, and a
        # raised exponent is the glyph a reader most often drops ("x10³" read as "x10").
        return None
    parsed = parse_tick_label(core)
    if parsed is None or len(parsed.alternatives) != 1 or parsed.value <= 0.0:
        return None  # "103" is 103 or a flattened 10^3
    return parsed.value


def _describe_multiplier(text: str, form: str, unit_doubts: Optional[list[str]] = None) -> ParsedMultiplier:
    """Attach the printed factor and its meaning for the reader to a multiplier found in ``form``.

    ``unit_doubts`` is given for a ``bracket`` factor that shares its bracket with a unit ("(x10^3 g/mol)"):
    the reasons why its direction is not fixed (see ``_unit_bracket_doubts``).
    """
    factor = _multiplier_factor(text)
    if factor is None:
        return ParsedMultiplier(text, form, None, None, f"The printed factor '{text}' does not name one number unambiguously; the printed values were not rescaled.")
    f = f"{factor:g}"
    if form in ("product", "bracket", "end_bracket"):
        # Lead's decision (repair round 6): "M x 10^-3 (g/mol)" is printed for M x 10^-3 = printed value
        # (quantity calculus) and "D x 10^-7 (cm2/s)" for printed values in units of 10^-7 cm2/s; both
        # usages occur for either sign of the exponent, so no direction is claimed. A factor alone in
        # brackets ("Counts (x1000)") or a bracketed power at an axis end ("(10^3)") is the same print,
        # and so (round 7) is every power inside the unit bracket other than the prefixed unit "(10^3 g/mol)".
        if form == "bracket" and unit_doubts:
            where = (
                f"The factor {f} is printed inside the unit bracket ('{text}'), but {', '.join(unit_doubts[:-1]) + ' and ' if len(unit_doubts) > 1 else ''}{unit_doubts[-1]}, "
                f"so it is not the prefixed-unit notation '(10^n unit)'"
            )
        else:
            where = {
                "product": f"The title prints the quantity with the factor {f} ('{text}')",
                "bracket": f"The title prints the factor {f} in brackets without a unit ('{text}')",
                "end_bracket": f"The factor {f} is printed in brackets at the end of the axis without a times sign ('{text}')",
            }[form]
        return ParsedMultiplier(
            text, form, factor, None,
            f"{where}. Authors use this print in two senses: the quantity times {f} is printed "
            f"(quantity = printed value x {1.0 / factor:g}), or the printed values are in units of {f} "
            f"(quantity = printed value x {f}). The package cannot tell which; decide from the magnitude the "
            f"quantity should have. The printed values were not rescaled.",
        )
    if form == "ratio":
        return ParsedMultiplier(text, form, factor, factor, f"The title names the printed numbers as the quantity divided by {f} ('{text}'): quantity = printed value x {f}.")
    if form == "unit":
        # The prefixed unit ("(10^3 g/mol)"): the printed number counts units of 10^3 g/mol. Read literally by
        # assumption (see ``_unit_bracket_doubts``); the reader is told so.
        return ParsedMultiplier(
            text, form, factor, factor,
            f"The factor '{text}' is printed directly before the unit without a times sign (prefixed-unit notation) "
            f"and is read literally: the printed values are in units of {f} times the printed unit, quantity = printed "
            f"value x {f}. This reading is assumed from the notation, not checked against the magnitude of the quantity. "
            f"The printed values were not rescaled.",
        )
    if form == "offset":
        # A times-sign factor at the end of an axis is the offset text of plotting programs (Origin and
        # matplotlib print "x10^3"), which means that the tick values are to be multiplied by it.
        return ParsedMultiplier(text, form, factor, factor, f"The factor '{text}' is printed at the end of the axis (offset notation): value = printed value x {f}.")
    return ParsedMultiplier(
        text, form, factor, None,
        f"The factor '{text}' ({f}) is printed where it cannot be told whether the printed values are to be multiplied or divided by it.",
    )


def parse_axis_end_multiplier(raw: str) -> Optional[ParsedMultiplier]:
    """Parse a word printed at the end of an axis as a scale factor ("x10^3", "(×10⁻³)", "/10^3").

    Uses the same notation as titles (Unicode superscripts, flattened "10-3", "1E3"), but
    requires a times sign, a slash, or brackets round an explicit power.
    """
    text = (raw or "").translate(_CHAR_MAP)
    text = _SUPERSCRIPT_RUN.sub(lambda m: "^" + m.group(0).translate(_SUPERSCRIPT_MAP), text)
    compact = re.sub(r"\s+", "", text)
    for pattern, form in _END_MULTIPLIER_FORMS:
        if pattern.fullmatch(compact):
            return _describe_multiplier(raw.strip(), form)
    return None


def looks_like_end_multiplier(raw: str) -> bool:
    """True for a word that looks like a factor printed at an axis end but that ``parse_axis_end_multiplier`` cannot read.

    Examples: "×10^{-2" (a brace lost), "+1e3" (an additive offset), "1e3" (an offset printed without
    a times sign). A word the grammar reads, a bare number or a bare power is never "looks like".
    """
    text = (raw or "").translate(_CHAR_MAP)
    text = _SUPERSCRIPT_RUN.sub(lambda m: "^" + m.group(0).translate(_SUPERSCRIPT_MAP), text)
    compact = re.sub(r"\s+", "", text)
    if not compact or len(compact) > _END_LOOKALIKE_MAX_CHARS or parse_axis_end_multiplier(raw) is not None:
        return False
    if re.search(r"[A-DF-WYZa-df-wyz]", compact):
        return False  # letters other than the times sign x and the e of e-notation: a word, not a factor
    return any(pattern.search(compact) for pattern in _END_LOOKALIKE)

_EXPONENT = r"(?:\^?[-−–⁻]?[0-9¹²³]+)?"
_UNIT_ATOM = (
    r"(?:(?i:minutes?|mins?|seconds?|secs?|hours?|hrs?|ml|nl|[uµμ]l|mg|kg|ng|[uµμ]g"
    r"|[km]?mol|[uµμ]mol|[km]?da|mau|a\.\s?u\.?|arb\.?\s*units?|arbitrary\s+units?|au|riu|lsu|rfu|cps"
    r"|[km]pa|bar|psi|atm|nm|[uµμ]m|mm|cm|ppm|wt\.?\s?%|vol\.?\s?%|mol\s?%|[°º]c)\.?"
    r"|v/v|w/w|%|m[Vv]|[uµμ]V|kV|mA|nA|Pa|[shgLlmVAK])"
)
# A number written in the denominator of a unit belongs to the unit ("g/1000 mL", "g/100 g", "mg/10^3 L").
_UNIT_COUNT = rf"(?:\d+(?:[.,]\d+)?|10\s*\^\s*[-+]?\d{{1,2}}|10{_RAISED_CHARS})\s*"
_UNIT_COUNT_AFTER_SLASH = re.compile(rf"/\s*{_UNIT_COUNT}(?=[A-Za-zµμ°%])")
_KNOWN_UNIT = re.compile(
    rf"{_UNIT_ATOM}{_EXPONENT}(?:(?:\s*/\s*(?:{_UNIT_COUNT})?|\s*[·.*∙⋅]\s*|\s+){_UNIT_ATOM}{_EXPONENT})*"
)

_NOT_A_UNIT = re.compile(r"\b(?:log|scale|axis|offset|normali[sz]ed)\b", re.I)
_SPLIT_POINT = re.compile(r"(?P<separator>\s*/\s*|\s*[,;:]\s+|\s+in\s+|\s+[-–]\s+)|\s+")
_LOG_WORD = rf"(?:[Ll][Oo][Gg]|Iog|1og|l0g)(?:10|₁₀|_\{{?10\}}?)?|[Ll][Gg]|[Ll][Nn]"
_LOG_OF_RATIO = re.compile(rf"(?P<log>{_LOG_WORD})\s*\(\s*(?P<argument>.+?)\s*/\s*(?P<unit>.+?)\s*\)")
_BARE_LOG_WORD = re.compile(rf"(?:{_LOG_WORD}|Ig|1g)")

_DIFFERENTIAL_OF_LOG = re.compile(r"\bd\s*\w*\s*/\s*d\s*\(?\s*(?:log|lg|ln)", re.I)
_LOG_SCALE_NOTE = re.compile(r"\blog(?:arithmic)?[\s-]*(?:scale|axis)\b|[(\[{]\s*log\s*[)\]}]", re.I)
_NAMES_LOG = re.compile(rf"(?<![A-Za-z0-9/])(?:{_LOG_WORD})(?=[\s(\[{{_]|[A-Z])|(?<![A-Za-z])[Ll]ogarithm\b")
_OCR_LG_AT_START = re.compile(r"[I1]g(?=\s)")


_AXIS_WORDS = frozenset({
    "time", "retention", "elution", "volume", "intensity", "signal", "response", "detector", "mass", "molar",
    "molecular", "weight", "concentration", "conc", "absorbance", "abs", "temperature", "temp", "conversion",
    "fraction", "ratio", "area", "yield", "height", "transmittance", "wavelength", "wavenumber", "wavenumbers",
    "frequency", "pressure", "flow", "rate", "number", "amount", "percent", "relative", "normalized", "normalised",
    "norm", "rel", "mn", "mw", "mp", "mv", "log", "lg", "ln", "min", "mins", "minute", "minutes", "sec", "seconds",
    "hour", "hours", "ml", "mg", "kg", "mol", "kda", "ppm", "au", "nm", "uv", "ri", "elsd", "dri", "mals", "wt",
    "vol", "elution", "chemical", "shift", "dp", "degree", "polymerization", "polymerisation", "scattering",
    "viscosity", "density", "dw", "dlogm", "cps", "counts", "kev", "ev", "mz",
})


def axis_vocabulary_hits(text: str) -> int:
    """Number of words of a title reading that belong to the vocabulary of axis titles."""
    words = re.findall(r"[A-Za-z]+", (text or "").lower())
    return sum(word in _AXIS_WORDS for word in words)


def _names_logarithm(text: str) -> bool:
    """Return True when the plotted quantity itself is a logarithm, as in "log M"."""
    if _DIFFERENTIAL_OF_LOG.search(text) or _LOG_SCALE_NOTE.search(text):
        return False
    return _NAMES_LOG.search(text) is not None or _OCR_LG_AT_START.match(text) is not None


def _inside_open_bracket(text: str, index: int) -> bool:
    """True when position ``index`` of ``text`` lies inside a bracket opened before it."""
    depth = 0
    for char in text[:index]:
        if char in _OPENERS:
            depth += 1
        elif char in _CLOSERS and depth > 0:
            depth -= 1
    return depth > 0


_STARTS_WITH_UNIT_LETTER = re.compile(r"\s*[A-Za-zµμ°%]")
_ENDS_WITH_UNIT_ATOM = re.compile(rf"(?<![A-Za-z]){_UNIT_ATOM}$")


def _counts_a_unit(text: str, match: re.Match) -> bool:
    """True for a number in the denominator of a unit ("g/1000 mL", "(mg/ 10^3 L)"), which is part of the unit.

    The number follows a slash and is itself followed by a unit, and the slash either stands inside a
    bracket or directly after a unit symbol. A slash after the quantity outside a bracket ("Mw / 10^3
    g/mol") is the quantity-calculus ratio and stays a multiplier.
    """
    printed = match.group(0)
    lead = len(printed) - len(printed.lstrip())
    if printed.lstrip()[:1] in ("/", "÷"):
        slash = match.start() + lead
    else:
        head = text[: match.start()].rstrip()
        if head[-1:] not in ("/", "÷"):
            return False
        slash = len(head) - 1
    if _STARTS_WITH_UNIT_LETTER.match(text[match.end() :]) is None:
        return False
    return _inside_open_bracket(text, slash) or _ENDS_WITH_UNIT_ATOM.search(text[:slash]) is not None


def _bracket_has_unit(text: str, start: int, end: int) -> bool:
    """True when the bracket that holds ``text[start:end]`` holds letters besides the factor ("(x10^3 g/mol)")."""
    opener = max(text.rfind(c, 0, start) for c in _OPENERS)
    closers = [i for i in (text.find(c, end) for c in _CLOSERS) if i >= 0]
    inside = text[opener + 1 : start] + text[end : min(closers) if closers else len(text)]
    return re.search(r"[A-Za-zµμ°%]", inside) is not None


_HAS_TIMES_SIGN = re.compile(_TIMES_SIGN)
_HAS_MINUS = re.compile(rf"[{_MINUS}⁻]")


def _unit_bracket_doubts(text: str, start: int, end: int, printed: str) -> list[str]:
    """Why a power inside a unit bracket does not fix its direction; empty for the prefixed unit "(10^3 g/mol)".

    The prefixed unit is a power with a positive exponent, no times sign, first in the bracket, before the unit.

    Lead's decision (repair round 7). Authors print a power of ten inside the unit bracket in two senses:
    the unit sense (the printed numbers count units of 10^n unit) and the product sense (the printed numbers
    are quantity x 10^n). Which one is meant can only be told from the magnitude of the quantity: for a
    negative exponent on a molar-mass axis the literal unit reading is absurd, on a concentration axis it is
    the right one. So only the prefixed-unit notation is read literally: a bare power with a positive
    exponent written directly before the unit, without a times sign ("(10^3 g/mol)", "[10^4 Da]"). This is
    an assumption (a careless "(10^7 cm2/s)" meaning 10^-7 would be read the wrong way); the axis carries
    axis_multiplier_not_applied in any case. A times sign before the factor ("(x10^3 g/mol)"), a factor after
    the unit ("(g/mol x10^-3)"), a factor set off by a comma, and any negative exponent are left undecided.
    """
    doubts = []
    if _HAS_TIMES_SIGN.search(printed.replace("**", "^")):  # "10**3": "**" is an exponent mark, not a times sign
        doubts.append("it has a times sign")
    if _HAS_MINUS.search(printed):
        doubts.append("its exponent is negative")
    opener = max(text.rfind(c, 0, start) for c in _OPENERS)
    before = text[opener + 1 : start].strip(" ,;")
    if before:
        # "(g/mol x10^3)": after the unit; "(in 10^3 g/mol)": after a word that is not a unit
        doubts.append("it is printed after the unit" if _KNOWN_UNIT.fullmatch(before) else "it is printed after other text in the bracket")
    elif _STARTS_WITH_UNIT_LETTER.match(text[end:]) is None:
        doubts.append("it is not printed directly before the unit")  # "(10^3, g/mol)"
    return doubts


def _take_multiplier(text: str) -> tuple[str, Optional[str], Optional[ParsedMultiplier]]:
    """Remove a printed scale factor from a title and return it as printed, with its description."""
    for pattern, form in _MULTIPLIER_PATTERNS:
        for match in pattern.finditer(text):
            if _counts_a_unit(text, match):
                continue  # "g/1000 mL": the number belongs to the unit, which is kept as printed
            printed = match.group(0).strip()
            if form in ("product", "unit") and _inside_open_bracket(text, match.start()):
                # Inside a bracket: "(10^3 g/mol)" is the prefixed unit (direction fixed); every other power in
                # the bracket ("(x10^3 g/mol)", "(g/mol x10^-3)", "(10^-3 g/mol)", "(x1000)") is undecided.
                doubts = None  # a factor alone in brackets: no unit to share the bracket with
                if _bracket_has_unit(text, match.start(), match.end()):
                    doubts = _unit_bracket_doubts(text, match.start(), match.end(), printed)
                form = "unit" if doubts == [] else "bracket"
                return f"{text[: match.start()]} {text[match.end() :]}", printed, _describe_multiplier(printed, form, doubts)
            elif form == "product" and text[: match.start()].rstrip()[-1:] in _CLOSERS and not text[match.end() :].strip():
                form = "trailing"  # "Molar mass (g mol^-1) 10^3"
            return f"{text[: match.start()]} {text[match.end() :]}", printed, _describe_multiplier(printed, form)
    return text, None, None


def _final_bracket(text: str) -> Optional[tuple[str, str]]:
    """Split off a bracketed group that ends the title, tolerating unbalanced OCR output."""
    trimmed = text.rstrip(" .;:,")
    if trimmed and trimmed[-1] in _CLOSERS:
        depth = 0
        for index in range(len(trimmed) - 1, -1, -1):
            if trimmed[index] in _CLOSERS:
                depth += 1
            elif trimmed[index] in _OPENERS:
                depth -= 1
                if depth == 0:
                    return trimmed[:index], trimmed[index + 1 : -1]
        head, _, last = trimmed[:-1].rstrip().rpartition(" ")
        return head, last
    opener = max(text.rfind(c) for c in _OPENERS)
    if opener >= 0 and not any(c in text[opener:] for c in _CLOSERS):
        return text[:opener], text[opener + 1 :]
    return None


def _bracket_holds_unit(inside: str) -> bool:
    """Decide whether bracketed text is a unit rather than a note such as "254 nm" or "THF"."""
    if not inside or inside[0].isdigit() or _NOT_A_UNIT.search(inside):
        return False
    if _KNOWN_UNIT.fullmatch(inside):
        return True
    letters = [c for c in inside if c.isalpha()]
    all_capitals = bool(letters) and all(c.isupper() for c in letters)
    return len(inside.split()) == 1 and not all_capitals and not any(c.isdigit() for c in inside)


def _clean_quantity(text: str) -> Optional[str]:
    """Trim separators left behind by the split, and any stray opening bracket."""
    cleaned = text.strip(_QUANTITY_EDGE_NOISE)
    if cleaned and cleaned[0] in _OPENERS and not any(c in cleaned for c in _CLOSERS):
        cleaned = cleaned[1:].strip(_QUANTITY_EDGE_NOISE)
    return cleaned or None


def _split_quantity_unit(text: str) -> tuple[Optional[str], Optional[str]]:
    """Split a title without its multiplier into quantity and unit."""
    ratio = _LOG_OF_RATIO.fullmatch(text)
    if ratio is not None and _KNOWN_UNIT.fullmatch(ratio["unit"].strip("()[]{} ")):
        return f"{ratio['log']}({ratio['argument']})", ratio["unit"].strip("()[]{} ")
    bracket = _final_bracket(text)
    if bracket is not None:
        before, inside = bracket[0].strip(), bracket[1].strip()
        if _bracket_holds_unit(inside) and not _BARE_LOG_WORD.fullmatch(before):
            return _clean_quantity(before), inside
    if len(text) > 1 and _KNOWN_UNIT.fullmatch(text) and not _UNIT_COUNT_AFTER_SLASH.search(text):
        # A whole title with a count in a denominator ("h / 100 cm") is not taken for a unit alone: it reads as
        # the unit "hours per 100 cm" or, in quantity calculus, as the symbol h divided by 100 cm, and the text
        # cannot tell which. Such a title is kept whole as the quantity below, unsplit (round 7).
        return None, text
    for point in _SPLIT_POINT.finditer(text):  # left to right, so the longest unit wins
        left, right = text[: point.start()], text[point.end() :]
        after_plain_space = point["separator"] is None
        if not left or (after_plain_space and (len(right) == 1 or left[-1].isdigit())):
            continue  # a lone letter or a number before a unit ("UV 254 nm") is not a split
        if _KNOWN_UNIT.fullmatch(right):
            return _clean_quantity(left), right
    return _clean_quantity(text), None


# OCR readings of the mass-to-charge symbol m/z: the slash is lost or read as i, l, 1, I, |, f or t.
# With nothing between the two letters only a lower-case "m" counts: "Mz" and "MZ" are how a
# z-average molar mass (M with a subscript z) reads, and that title must stay as printed.
_MZ_READING = re.compile(r"(?i:m\s*[/\\il1|ft]\s*z)|m\s*z")


def parse_axis_title(raw: str) -> ParsedTitle:
    """Split an axis title into quantity, unit and multiplier, keeping the text as printed.

    ``is_log`` is True when the title names a logarithm ("log M"), not for a
    derivative ("dw/dlogM") or a note about the scale ("Molar mass (log scale)").
    """
    text = " ".join((raw or "").split())
    if not text:
        return ParsedTitle(raw=raw or "")
    body, multiplier, detail = _take_multiplier(text)
    quantity, unit = _split_quantity_unit(" ".join(_EMPTY_BRACKETS.sub("", body).split()))
    if quantity is None and detail is not None and detail.form == "ratio":
        # Quantity calculus "V / 1000 mL" is V / (1000 mL): what stands before the slash is the quantity. Without
        # this, a one-letter symbol that is also a unit symbol (V, m, A, h) is glued into the unit ("V mL").
        head, _, tail = text.partition(multiplier)
        if head.strip() and not _inside_open_bracket(text, len(head)) and _KNOWN_UNIT.fullmatch(tail.strip()):
            quantity, unit = _clean_quantity(head), tail.strip()
    if quantity is not None and _MZ_READING.fullmatch(quantity.strip()):
        quantity = "m/z"  # the whole quantity is a reading of m/z ('miz', 'mz', 'm/z')
    # A power left in a part is no doubt when that whole part is read by the unit grammar: there it can only be
    # the count in the denominator of a unit ratio ("mg/10^3 L", milligrams per 10^3 litres), which belongs to
    # the unit just as "g/1000 mL" does (round 7).
    suspected = any(
        _RESIDUAL_POWER.search(part) is not None and _KNOWN_UNIT.fullmatch(part) is None
        for part in (quantity, unit) if part
    )
    return ParsedTitle(
        raw=raw, quantity=quantity, unit=unit, multiplier=multiplier, is_log=_names_logarithm(text),
        multiplier_detail=detail, multiplier_suspected=suspected,
    )
