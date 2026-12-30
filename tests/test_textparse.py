"""Tests for tick-label and axis-title parsing: known answers, invariants and corpus forms."""

import math
import random

import pytest

from chromfig.textparse import ParsedTitle, parse_axis_title, parse_tick_label


def _values(raw):
    parsed = parse_tick_label(raw)
    assert parsed is not None, f"{raw!r} should parse"
    return parsed.value, parsed.alternatives, parsed.form


@pytest.mark.parametrize(
    "raw, value, alternatives, form",
    [
        # plain numbers
        ("0", 0.0, [0.0], "plain"),
        ("2.8", 2.8, [2.8], "plain"),
        ("0.25", 0.25, [0.25], "plain"),
        (".5", 0.5, [0.5], "plain"),
        ("-.5", -0.5, [-0.5], "plain"),
        ("+5", 5.0, [5.0], "plain"),
        ("350", 350.0, [350.0], "plain"),
        ("10000", 10000.0, [10000.0], "plain"),
        ("05", 5.0, [5.0], "plain"),
        # decimal comma
        ("2,8", 2.8, [2.8], "decimal_comma"),
        ("0,250", 0.25, [0.25], "decimal_comma"),
        ("1,25", 1.25, [1.25], "decimal_comma"),
        ("1,2500", 1.25, [1.25], "decimal_comma"),
        ("1000,5", 1000.5, [1000.5], "decimal_comma"),
        (",5", 0.5, [0.5], "decimal_comma"),
        # digit grouping: a lone group of three after a comma keeps the decimal reading
        ("10,000", 10000.0, [10000.0, 10.0], "thousands"),
        ("2,500", 2500.0, [2500.0, 2.5], "thousands"),
        ("100,000", 100000.0, [100000.0, 100.0], "thousands"),
        ("1,000,000", 1000000.0, [1000000.0], "thousands"),
        ("1,000.5", 1000.5, [1000.5], "thousands"),
        ("1.000,5", 1000.5, [1000.5], "thousands"),
        ("1.000.000", 1000000.0, [1000000.0], "thousands"),
        ("10 000", 10000.0, [10000.0], "thousands"),
        ("100 000", 100000.0, [100000.0], "thousands"),
        ("1 000", 1000.0, [1000.0], "thousands"),
        # a dot then three digits is a decimal first, European grouping second
        ("1.000", 1.0, [1.0, 1000.0], "plain"),
        ("10.000", 10.0, [10.0, 10000.0], "plain"),
        ("0.250", 0.25, [0.25], "plain"),
        # scientific forms
        ("1E5", 100000.0, [100000.0], "sci"),
        ("1e+05", 100000.0, [100000.0], "sci"),
        ("1.5E-3", 0.0015, [0.0015], "sci"),
        ("1,5E3", 1500.0, [1500.0], "sci"),
        ("2.0x10^4", 20000.0, [20000.0], "sci"),
        ("2.0×10^4", 20000.0, [20000.0], "sci"),
        ("2.0 x 10^4", 20000.0, [20000.0], "sci"),
        ("2 x 10⁴", 20000.0, [20000.0], "sci"),
        ("1.0*10^5", 100000.0, [100000.0], "sci"),
        ("2.0x104", 20000.0, [20000.0], "sci"),  # the exponent lost its superscript
        ("1.1x10^3", 1100.0, [1100.0], "sci"),  # exact decimal arithmetic
        # powers of ten
        ("10^4", 10000.0, [10000.0], "power_of_ten"),
        ("10⁴", 10000.0, [10000.0], "power_of_ten"),
        ("10^-3", 0.001, [0.001], "power_of_ten"),
        ("10⁻³", 0.001, [0.001], "power_of_ten"),
        ("10**4", 10000.0, [10000.0], "power_of_ten"),
        ("10^(4)", 10000.0, [10000.0], "power_of_ten"),
        ("10^{4}", 10000.0, [10000.0], "power_of_ten"),
        ("10-3", 0.001, [0.001], "power_of_ten"),  # the exponent lost its superscript
        ("10 4", 10000.0, [10000.0], "power_of_ten"),
        ("-10-3", -0.001, [-0.001], "power_of_ten"),
        # trailing k
        ("10k", 10000.0, [10000.0], "k_suffix"),
        ("2.5k", 2500.0, [2500.0], "k_suffix"),
        ("100K", 100000.0, [100000.0], "k_suffix"),
        ("2,5k", 2500.0, [2500.0], "k_suffix"),
        # a raised exponent flattened by OCR: both readings survive
        ("104", 104.0, [104.0, 10000.0], "plain"),
        ("105", 105.0, [105.0, 100000.0], "plain"),
        ("106", 106.0, [106.0, 1000000.0], "plain"),
        ("100", 100.0, [100.0, 1.0], "plain"),
        ("-104", -104.0, [-104.0, -10000.0], "plain"),
        ("1010", 1010.0, [1010.0, 1e10], "plain"),
        # "10" followed by a leading zero is an ordinary integer
        ("1000", 1000.0, [1000.0], "plain"),
        ("1005", 1005.0, [1005.0], "plain"),
        # OCR confusions, only when the rest is numeric
        ("I000", 1000.0, [1000.0], "plain"),
        ("1O", 10.0, [10.0], "plain"),
        ("5O", 50.0, [50.0], "plain"),
        ("S0", 50.0, [50.0], "plain"),
        ("l.5", 1.5, [1.5], "plain"),
        ("1.O", 1.0, [1.0], "plain"),
        ("O.5", 0.5, [0.5], "plain"),
        ("IE5", 100000.0, [100000.0], "sci"),
        ("1OOk", 100000.0, [100000.0], "k_suffix"),
        ("1O4", 104.0, [104.0, 10000.0], "plain"),
        ("|000", 1000.0, [1000.0], "plain"),
        # a stray rule next to a number keeps both readings
        ("|1000", 11000.0, [11000.0, 1000.0], "plain"),
        # Unicode minus and dashes
        ("−5", -5.0, [-5.0], "plain"),
        ("–0.5", -0.5, [-0.5], "plain"),
        ("— 2.5", -2.5, [-2.5, 2.5], "plain"),  # a spaced dash may be a tick mark
        ("- 5", -5.0, [-5.0, 5.0], "plain"),
        # marks fused on by OCR, as observed on real figures
        ("30-", 30.0, [30.0], "plain"),
        ("10_", 10.0, [10.0], "plain"),
        ("10=", 10.0, [10.0], "plain"),
        ("3.0.", 3.0, [3.0], "plain"),
        ("1000'", 1000.0, [1000.0], "plain"),
        ("10%", 10.0, [10.0], "plain"),
    ],
)
def test_known_tick_labels(raw, value, alternatives, form):
    assert _values(raw) == (value, alternatives, form)


@pytest.mark.parametrize(
    "raw",
    [
        "", "   ", "-", "---", "%", ".", ",", "a", "A", "(a)", "a)", "(1)", "1)", "mL", "min", "Fig", "PS", "h-PS",
        "Mp=19640", "96/4", "95.5/4.5", "50/50", "1:1", "2-3", "1.2.3", "12:30", "3D", "1st", "x10^3", "×10³",
        "5x", "x5", "1..5", "--5", "12,34,567", "1,000,5", "1.5.5", "2 5", "1 0",
        # letters are not digits without a real digit in the token
        "O", "S", "I", "l", "|", "OS", "IO", "lOO", "Il",
        # ranges and labels on categorical axes, from the corpus
        "11-14", "9-12", "13-16", "19-21", "10-20", "SBC-1", "PPOs",
        # truncated reads
        "000", "007", "0500",
        # raised exponents read as a symbol: the exponent is unknown, so no number is invented
        "10°", "10?", "10*",
        # out of range rather than infinite
        "1E999", "10^400",
    ],
)
def test_non_numbers_are_rejected(raw):
    assert parse_tick_label(raw) is None


def test_value_is_a_float_and_the_raw_text_is_kept():
    parsed = parse_tick_label(" 10 000 ")
    assert isinstance(parsed.value, float)
    assert parsed.raw == " 10 000 "


def test_negative_zero_is_normalised():
    assert math.copysign(1.0, parse_tick_label("-0").value) == 1.0


@pytest.mark.parametrize("raw", ["104", "2,500", "10,000", "1.000", "|1000", "- 5", "I000", "10k", "1E5", "10^4", "2,8", "100"])
def test_alternatives_invariants(raw):
    parsed = parse_tick_label(raw)
    assert parsed.alternatives[0] == parsed.value
    assert len(parsed.alternatives) == len(set(parsed.alternatives))
    assert all(isinstance(v, float) and math.isfinite(v) for v in parsed.alternatives)
    assert parsed.form in {"plain", "decimal_comma", "thousands", "sci", "power_of_ten", "k_suffix"}


def test_formatted_numbers_round_trip():
    """Every printed form of a number parses back to that number."""
    rng = random.Random(20240501)
    for _ in range(300):
        mantissa = round(rng.uniform(1.0, 9.99), 2)
        exponent = rng.randint(-6, 8)
        for text in (f"{mantissa}E{exponent}", f"{mantissa}e{exponent:+03d}", f"{mantissa}x10^{exponent}", f"{mantissa} × 10^{exponent}"):
            assert parse_tick_label(text).value == pytest.approx(float(f"{mantissa}e{exponent}"), rel=1e-12), text
        integer = rng.randrange(1000, 10**9)
        assert parse_tick_label(f"{integer:,}").value == integer
        if integer % 1000 != 0 or integer >= 10**6:
            assert parse_tick_label(f"{integer:,}".replace(",", " ")).value == integer
        decimal = round(rng.uniform(0.01, 99.9), 2)
        if len(f"{decimal}".split(".")[1]) != 3:
            assert parse_tick_label(f"{decimal}".replace(".", ",")).value == decimal
            assert parse_tick_label(f"−{decimal}").value == -decimal


# --- axis titles ------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, quantity, unit, multiplier, is_log",
    [
        # forms named in the design
        ("Retention volume (mL)", "Retention volume", "mL", None, False),
        ("Molar mass [g/mol]", "Molar mass", "g/mol", None, False),
        ("M_p [kg/mol]", "M_p", "kg/mol", None, False),
        ("t_e / min", "t_e", "min", None, False),
        ("RI Signal (a.u.)", "RI Signal", "a.u.", None, False),
        ("M x 10^-3 (g/mol)", "M", "g/mol", "x 10^-3", False),
        ("log M", "log M", None, None, True),
        ("lg M", "lg M", None, None, True),
        # OCR noise and spelling variants from the task
        ("Retention volume (mL", "Retention volume", "mL", None, False),
        ("Elution time [min]", "Elution time", "min", None, False),
        ("Retention Volume (ml)", "Retention Volume", "ml", None, False),
        ("RT (sec)", "RT", "sec", None, False),
        ("log(M)", "log(M)", None, None, True),
        ("Log MW", "Log MW", None, None, True),
        ("Molar mass (g mol-1)", "Molar mass", "g mol-1", None, False),
        ("MW x 10-3", "MW", None, "x 10-3", False),
        ("dw/dlogM", "dw/dlogM", None, None, False),
        # more unbalanced brackets
        ("Retention volume mL)", "Retention volume", "mL", None, False),
        ("Molar mass [g/mol", "Molar mass", "g/mol", None, False),
        ("Retention volume (mL}", "Retention volume", "mL", None, False),
        ("Retention volume (mL).", "Retention volume", "mL", None, False),
        # multiplier positions; units stay as printed
        ("M × 10⁻³ (g/mol)", "M", "g/mol", "× 10⁻³", False),
        ("M·10⁻³ (g/mol)", "M", "g/mol", "·10⁻³", False),
        ("10^-3 x M (g/mol)", "M", "g/mol", "10^-3 x", False),
        ("10-3 M (g/mol)", "M", "g/mol", "10-3", False),
        ("M/10^3 (g/mol)", "M", "g/mol", "/10^3", False),
        ("M (10^3 g/mol)", "M", "g/mol", "10^3", False),
        ("M (x10^3 g/mol)", "M", "g/mol", "x10^3", False),
        ("Mp x 10^3 [g/mol]", "Mp", "g/mol", "x 10^3", False),
        ("M x 10^3 g/mol", "M", "g/mol", "x 10^3", False),
        ("Intensity (x10^3)", "Intensity", None, "x10^3", False),
        ("Counts (x1000)", "Counts", None, "x1000", False),
        ("Intensity x 10^3", "Intensity", None, "x 10^3", False),
        # logarithms
        ("log M [g/mol]", "log M", "g/mol", None, True),
        ("log (M/g mol-1)", "log(M)", "g mol-1", None, True),
        ("log(M / (g/mol))", "log(M)", "g/mol", None, True),
        ("lgM", "lgM", None, None, True),
        ("logM", "logM", None, None, True),
        ("LOG M", "LOG M", None, None, True),
        ("log10 M", "log10 M", None, None, True),
        ("ln M", "ln M", None, None, True),
        ("Ig M", "Ig M", None, None, True),
        ("1g M", "1g M", None, None, True),
        ("Logarithm of M", "Logarithm of M", None, None, True),
        # derivatives and notes about the scale are not logarithmic quantities
        ("dW/dlogM (a.u.)", "dW/dlogM", "a.u.", None, False),
        ("dw/d log M", "dw/d log M", None, None, False),
        ("Molar mass (log scale)", "Molar mass (log scale)", None, None, False),
        ("Molar mass (log)", "Molar mass (log)", None, None, False),
        ("IgG concentration", "IgG concentration", None, None, False),
        # separators, which need a recognisable unit
        ("Time/min", "Time", "min", None, False),
        ("Ve/mL", "Ve", "mL", None, False),
        ("Time, min", "Time", "min", None, False),
        ("Elution volume, mL", "Elution volume", "mL", None, False),
        ("Elution volume in mL", "Elution volume", "mL", None, False),
        ("Flow rate, mL/min", "Flow rate", "mL/min", None, False),
        ("t / s", "t", "s", None, False),
        ("M, g/mol", "M", "g/mol", None, False),
        ("Temperature (°C)", "Temperature", "°C", None, False),
        ("T, °C", "T", "°C", None, False),
        ("Molar mass (g·mol⁻¹)", "Molar mass", "g·mol⁻¹", None, False),
        # text that is not a unit stays in the quantity
        ("UV (254 nm)", "UV (254 nm)", None, None, False),
        ("UV 254 nm", "UV 254 nm", None, None, False),
        ("Retention volume (THF)", "Retention volume (THF)", None, None, False),
        ("m/z", "m/z", None, None, False),
        ("m / z", "m/z", None, None, False),  # every reading of m/z gives the canonical quantity
        ("Mn / Mw", "Mn / Mw", None, None, False),
        ("Mn/Mw", "Mn/Mw", None, None, False),
        ("Number of EO units", "Number of EO units", None, None, False),
        ("%B", "%B", None, None, False),
        ("Time", "Time", None, None, False),
        ("Time ()", "Time", None, None, False),
        ("V", "V", None, None, False),
        # a unit alone
        ("mL", None, "mL", None, False),
        ("(min)", None, "min", None, False),
        ("min", None, "min", None, False),
        ("ppm", None, "ppm", None, False),
        # titles read from real figures and the census, including OCR damage
        ("M, [kg/mol]", "M", "kg/mol", None, False),
        ("elution volume [mL]", "elution volume", "mL", None, False),
        ("ELSD detector response (a. u.)", "ELSD detector response", "a. u.", None, False),
        ("(Detector Response (a.u.)", "Detector Response", "a.u.", None, False),
        ("Relative conentration mol/L", "Relative conentration", "mol/L", None, False),
        ("log (molar mass)", "log (molar mass)", None, None, True),
        ("rel. UV intensity [%]", "rel. UV intensity", "%", None, False),
        ("TCB content [% v/v]", "TCB content", "% v/v", None, False),
        ("Intens. [a.u.]", "Intens.", "a.u.", None, False),
        ("Wavenumber (cm-1)", "Wavenumber", "cm-1", None, False),
        ("Normalized ELSD response [V]", "Normalized ELSD response", "V", None, False),
        ("NP: LCCCPPO − ICPEO tR (min)", "NP: LCCCPPO − ICPEO tR", "min", None, False),
        ("Time (min.)", "Time", "min.", None, False),
        ("MTBE (wt%)", "MTBE", "wt%", None, False),
        ("Intensity a.u.", "Intensity", "a.u.", None, False),
    ],
)
def test_known_titles(raw, quantity, unit, multiplier, is_log):
    parsed = parse_axis_title(raw)
    assert isinstance(parsed, ParsedTitle)
    assert (parsed.quantity, parsed.unit, parsed.multiplier, parsed.is_log) == (quantity, unit, multiplier, is_log)
    assert parsed.raw == raw


@pytest.mark.parametrize("raw", ["", "   "])
def test_empty_titles(raw):
    assert parse_axis_title(raw) == ParsedTitle(raw=raw)


def test_multiplier_text_is_recorded_but_never_applied():
    """The parser reports the printed factor and does not produce any rescaled number."""
    parsed = parse_axis_title("Mp x 10^3 [g/mol]")
    assert parsed.multiplier == "x 10^3"
    assert not any(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vars(parsed).values())


def test_whitespace_is_normalised_in_output_but_kept_in_raw():
    parsed = parse_axis_title("  Molar   mass  (g/mol) ")
    assert parsed.quantity == "Molar mass"
    assert parsed.unit == "g/mol"
    assert parsed.raw == "  Molar   mass  (g/mol) "


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Retention volume (mL)", 3),
        ("Detector response (a.u.)", 2),
        ("Molar Mass (g/mol)", 3),
        ("Unfractionated", 0),
        ("THF/ACN (PS 193)", 0),
    ],
)
def test_axis_vocabulary_counts_words_of_axis_titles(text, expected):
    from chromfig.textparse import axis_vocabulary_hits

    assert axis_vocabulary_hits(text) == expected


@pytest.mark.parametrize("raw", ["m/z", "miz", "mz", "m z", "mlz", "m|z", "M/Z"])
def test_ocr_readings_of_m_over_z_give_the_m_over_z_quantity(raw):
    assert parse_axis_title(raw).quantity == "m/z"


@pytest.mark.parametrize("raw", ["time", "Mw", "mass", "Mn (kg/mol)"])
def test_other_short_titles_are_not_taken_for_m_over_z(raw):
    assert parse_axis_title(raw).quantity != "m/z"


@pytest.mark.parametrize("raw", ["Mz", "MZ", "M z", "Mz (g/mol)", "Mz [kg/mol]"])
def test_z_average_molar_mass_is_not_taken_for_m_over_z(raw):
    # "Mz" is how M with a subscript z (the z-average molar mass) reads; it must stay as printed
    parsed = parse_axis_title(raw)
    assert parsed.quantity != "m/z"
    assert (parsed.quantity or "").replace(" ", "").lower() == "mz"


# ----------------------------------------------------------------------------
# Repair round 5: one multiplier grammar for titles and axis ends (calibration-2, -3, -4, -7)
# ----------------------------------------------------------------------------

from chromfig.textparse import decimal_mark_evidence, parse_axis_end_multiplier, separator_readings  # noqa: E402


@pytest.mark.parametrize(
    "raw, quantity, unit, multiplier, form, factor, value_factor",
    [
        # after the quantity without a times sign (calibration-3)
        # (repair round 6, lead's decision: a product names no direction, whatever the sign of the power)
        ("Mw 10^-3 (g/mol)", "Mw", "g/mol", "10^-3", "product", 1e-3, None),
        # Unicode superscripts (calibration-3)
        ("Mw 10⁻³ (g/mol)", "Mw", "g/mol", "10⁻³", "product", 1e-3, None),
        # a times sign before the factor in the unit bracket does not fix the direction (round 7, lead's decision)
        ("M (×10⁴ g/mol)", "M", "g/mol", "×10⁴", "bracket", 1e4, None),
        # a slash (calibration-7)
        ("Mw / 10^3 g/mol", "Mw", "g/mol", "/ 10^3", "ratio", 1e3, 1e3),
        ("M/10^3 (g/mol)", "M", "g/mol", "/10^3", "ratio", 1e3, 1e3),
        ("M (g/mol) / 1000", "M", "g/mol", "/ 1000", "ratio", 1e3, 1e3),
        # product: "M x 10^-3" is printed both for M x 10^-3 = printed and for printed values in units of
        # 10^-3 ("D x 10^-7 (cm2/s)"); the direction is left to the reader (repair round 6)
        ("M x 10^-3 (g/mol)", "M", "g/mol", "x 10^-3", "product", 1e-3, None),
        ("10^-3 M (g/mol)", "M", "g/mol", "10^-3", "product", 1e-3, None),
        ("MW x 10-3", "MW", None, "x 10-3", "product", 1e-3, None),
        ("D × 10^-7 (cm2/s)", "D", "cm2/s", "× 10^-7", "product", 1e-7, None),
        # a positive power after the quantity is used in both senses: direction left open
        ("Intensity x 10^3", "Intensity", None, "x 10^3", "product", 1e3, None),
        # a power after the unit bracket: direction cannot be told
        ("Molar mass (g mol^-1) 10^3", "Molar mass", "g mol^-1", "10^3", "trailing", 1e3, None),
        # inside the unit bracket
        ("Signal (10^3 counts)", "Signal", "counts", "10^3", "unit", 1e3, 1e3),
        # a factor alone in brackets, with no unit, is a product in brackets: direction left open (round 6)
        ("Counts (x1000)", "Counts", None, "x1000", "bracket", 1e3, None),
        ("Mn (×10⁻⁴)", "Mn", None, "×10⁻⁴", "bracket", 1e-4, None),
        ("M (x10^3 g/mol)", "M", "g/mol", "x10^3", "bracket", 1e3, None),  # was "unit", 1e3 before round 7
        # "10E3" may mean 10^3 or 10 x 10^3: no single factor is claimed
        ("Mw (10E3 g/mol)", "Mw", "g/mol", "10E3", "unit", None, None),
        # checker: "x 10" without an exponent may have lost a raised one: no factor claimed
        ("M x 10 (g/mol)", "M", "g/mol", "x 10", "product", None, None),
    ],
)
def test_title_multiplier_grammar_records_form_factor_and_direction(raw, quantity, unit, multiplier, form, factor, value_factor):
    parsed = parse_axis_title(raw)
    assert (parsed.quantity, parsed.unit, parsed.multiplier) == (quantity, unit, multiplier)
    detail = parsed.multiplier_detail
    assert detail is not None and detail.form == form and detail.text == multiplier
    assert detail.factor == (None if factor is None else pytest.approx(factor))
    assert detail.value_factor == (None if value_factor is None else pytest.approx(value_factor))
    assert detail.meaning  # a plain statement for the reader, always present
    if value_factor is None:
        assert "not" in detail.meaning.lower() or "cannot" in detail.meaning.lower()
    assert not parsed.multiplier_suspected


@pytest.mark.parametrize("raw", ["Mw (kg/mol)", "Wavenumber (cm-1)", "Elution volume (mL)", "PS1E3 standard"])
def test_titles_without_a_power_of_ten_have_no_multiplier(raw):
    parsed = parse_axis_title(raw)
    assert parsed.multiplier is None and parsed.multiplier_detail is None and not parsed.multiplier_suspected


@pytest.mark.parametrize("raw", ["M x 10^3 ×10^3", "Intensity (10^3 counts s^-1) x 10^3"])
def test_power_of_ten_left_after_the_multiplier_is_suspected(raw):
    """calibration-3: a second power of ten stays in the quantity or unit and is flagged, never silently kept."""
    parsed = parse_axis_title(raw)
    assert parsed.multiplier is not None
    assert parsed.multiplier_suspected


@pytest.mark.parametrize(
    "raw, form, factor, value_factor",
    [
        ("×10^3", "offset", 1e3, 1e3),
        ("×10⁴", "offset", 1e4, 1e4),
        ("(×10³)", "offset", 1e3, 1e3),
        ("×10⁻³", "offset", 1e-3, 1e-3),
        ("x10-3", "offset", 1e-3, 1e-3),
        ("x 10 ^ 3", "offset", 1e3, 1e3),
        ("x1000", "offset", 1e3, 1e3),
        # a bracketed power without a times sign is not how plotting programs print an offset (round 6)
        ("(10^3)", "end_bracket", 1e3, None),
        # brace exponents, as in the title grammar (round 6, calibration-7)
        ("×10^{-2}", "offset", 1e-2, 1e-2),
        ("x10^{3}", "offset", 1e3, 1e3),
        ("(×10^{-2})", "offset", 1e-2, 1e-2),
        ("/10^3", "end_ratio", 1e3, None),
        ("÷10^3", "end_ratio", 1e3, None),
        ("x103", "offset", None, None),  # 103 or a flattened 10^3: no factor claimed
        ("x10", "offset", None, None),  # checker: "x10" may have lost a raised exponent: no factor claimed
        ("(×10)", "offset", None, None),
    ],
)
def test_axis_end_multiplier_uses_the_title_notation_and_records_its_meaning(raw, form, factor, value_factor):
    parsed = parse_axis_end_multiplier(raw)
    assert parsed is not None and parsed.form == form
    assert parsed.factor == (None if factor is None else pytest.approx(factor))
    assert parsed.value_factor == (None if value_factor is None else pytest.approx(value_factor))
    assert parsed.meaning


@pytest.mark.parametrize("raw", ["1000", "10^3", "10⁴", "103", "100", "1e3", "-5", "2.5"])
def test_bare_number_at_an_axis_end_is_not_a_multiplier(raw):
    """calibration-2 / values-9: without a times sign, slash or brackets a number may be any axis's tick label."""
    assert parse_axis_end_multiplier(raw) is None


@pytest.mark.parametrize(
    "raw, readings",
    [
        ("1,250", {",": 1.25, ".": 1250.0}),
        ("10.000", {".": 10.0, ",": 10000.0}),
        ("-1,250", {",": -1.25, ".": -1250.0}),
        ("2,5", None),
        ("1,000,000", None),
        ("1250,5", None),
        ("10", None),
    ],
)
def test_separator_readings_of_a_single_three_digit_group(raw, readings):
    assert separator_readings(raw) == readings


@pytest.mark.parametrize(
    "raw, mark",
    [
        ("2,5", ","),
        ("0,250", ","),
        ("1.000,5", ","),
        ("1250,5", ","),
        ("1.000.000", ","),
        ("0.25", "."),
        ("2.5", "."),
        ("1,000,000", "."),
        ("1,000.5", "."),
        ("1,250", None),
        ("10.000", None),
        ("10", None),
    ],
)
def test_decimal_mark_evidence_only_from_unambiguous_prints(raw, mark):
    assert decimal_mark_evidence(raw) == mark


# ----------------------------------------------------------------------------
# Repair round 6: direction of product multipliers, numbers inside units, unreadable axis-end factors
# ----------------------------------------------------------------------------

from chromfig.textparse import looks_like_end_multiplier  # noqa: E402


@pytest.mark.parametrize(
    "raw, factor",
    [("M x 10^-3 (g/mol)", 1e-3), ("D × 10^-7 (cm2/s)", 1e-7), ("Intensity x 10^3", 1e3), ("10^4 Mw (g/mol)", 1e4)],
)
def test_product_multiplier_names_both_readings_and_claims_no_direction(raw, factor):
    """Item 1 (lead's decision): 'M x 10^-3' and 'D x 10^-7' are printed in opposite senses, for either sign."""
    detail = parse_axis_title(raw).multiplier_detail
    assert detail is not None and detail.form == "product"
    assert detail.factor == pytest.approx(factor)  # the printed power is kept
    assert detail.value_factor is None
    f = f"{factor:g}"
    inverse = f"{1.0 / factor:g}"
    assert f"printed value x {f}" in detail.meaning and f"printed value x {inverse}" in detail.meaning
    assert "magnitude" in detail.meaning


@pytest.mark.parametrize(
    "raw, quantity, unit",
    [
        ("Concentration (g/1000 mL)", "Concentration", "g/1000 mL"),
        ("c (mg/100 mL)", "c", "mg/100 mL"),
        ("Concentration, g/1000 mL", "Concentration", "g/1000 mL"),
        ("Solubility [g/100 g]", "Solubility", "g/100 g"),
    ],
)
def test_number_attached_to_a_unit_is_part_of_the_unit(raw, quantity, unit):
    """Item 2: 'g/1000 mL' is a unit (grams per litre written out), not a ratio multiplier '/1000'."""
    parsed = parse_axis_title(raw)
    assert (parsed.quantity, parsed.unit, parsed.multiplier, parsed.multiplier_detail) == (quantity, unit, None, None)


def test_number_in_a_unit_does_not_hide_the_quantity_calculus_ratio():
    """Item 2: a slash after the quantity, outside a bracket, is still the ratio form."""
    parsed = parse_axis_title("Mw / 10^3 g/mol")
    assert parsed.multiplier == "/ 10^3" and parsed.multiplier_detail.form == "ratio"
    assert parsed.multiplier_detail.value_factor == pytest.approx(1e3)


@pytest.mark.parametrize("raw", ["×10^{-2", "x10^(3", "+1e3", "1e3", "1E-5", "−2.5e3", "x10^-", "(10^{3)"])
def test_unreadable_axis_end_factor_looks_like_a_multiplier(raw):
    """Item 4: forms that look like an axis-end factor but are not read by the grammar raise doubt."""
    assert parse_axis_end_multiplier(raw) is None
    assert looks_like_end_multiplier(raw)


@pytest.mark.parametrize("raw", ["1000", "10^3", "10⁴", "103", "2.5", "-5", "Fig", "(a)", "PS", "10 mL", "x10^3", "T = 25 °C"])
def test_other_words_do_not_look_like_an_axis_end_factor(raw):
    """Item 4: bare numbers and powers stay what the grammar says (any axis's tick label); read forms are not 'suspected'."""
    assert not looks_like_end_multiplier(raw)


# ----------------------------------------------------------------------------
# Repair round 7: direction of a power of ten inside the unit bracket; counts in units; "h / 100 cm"
# ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, quantity, unit, multiplier, factor",
    [
        # (iii) the prefixed-unit notation: a bare power, positive exponent, directly before the unit, no times sign
        ("M (10^3 g/mol)", "M", "g/mol", "10^3", 1e3),
        ("M [10^4 Da]", "M", "Da", "10^4", 1e4),
        ("M (10³ g mol⁻¹)", "M", "g mol⁻¹", "10³", 1e3),
        ("M (10^{3} g/mol)", "M", "g/mol", "10^{3}", 1e3),
        ("M (10^+3 g/mol)", "M", "g/mol", "10^+3", 1e3),
        ("M (10**3 g/mol)", "M", "g/mol", "10**3", 1e3),  # "**" is an exponent mark, not a times sign (verifier)
        ("c (1E3 mg/L)", "c", "mg/L", "1E3", 1e3),
    ],
)
def test_prefixed_unit_in_the_bracket_is_read_literally(raw, quantity, unit, multiplier, factor):
    """Round 7 (lead's decision): '(10^3 g/mol)' means values in units of 10^3 g/mol; the reading is said to be assumed."""
    parsed = parse_axis_title(raw)
    assert (parsed.quantity, parsed.unit, parsed.multiplier) == (quantity, unit, multiplier)
    detail = parsed.multiplier_detail
    assert detail.form == "unit"
    assert detail.factor == pytest.approx(factor) and detail.value_factor == pytest.approx(factor)
    f = f"{factor:g}"
    assert f"quantity = printed value x {f}" in detail.meaning
    assert f"printed value x {1.0 / factor:g}" not in detail.meaning  # only one reading is stated
    assert "assumed" in detail.meaning and "not rescaled" in detail.meaning
    assert not parsed.multiplier_suspected


@pytest.mark.parametrize(
    "raw, quantity, unit, multiplier, factor, reasons",
    [
        # a times sign before the factor, both signs
        ("M (x10^3 g/mol)", "M", "g/mol", "x10^3", 1e3, ["times sign"]),
        ("M (×10³ g/mol)", "M", "g/mol", "×10³", 1e3, ["times sign"]),
        ("M (x 10^-4 g/mol)", "M", "g/mol", "x 10^-4", 1e-4, ["times sign", "negative"]),
        ("Mn (×10⁻⁴ g/mol)", "Mn", "g/mol", "×10⁻⁴", 1e-4, ["times sign", "negative"]),
        ("D (×10^-7 cm2/s)", "D", "cm2/s", "×10^-7", 1e-7, ["times sign", "negative"]),
        ("M (×1000 g/mol)", "M", "g/mol", "×1000", 1e3, ["times sign"]),
        # a factor after the unit, both signs, with and without a times sign
        ("Mn (g/mol ×10^-3)", "Mn", "g/mol", "×10^-3", 1e-3, ["times sign", "negative", "after the unit"]),
        ("Mn (g/mol ×10^3)", "Mn", "g/mol", "×10^3", 1e3, ["times sign", "after the unit"]),
        ("Mn (g/mol 10^3)", "Mn", "g/mol", "10^3", 1e3, ["after the unit"]),
        ("Mn (g/mol 10^-3)", "Mn", "g/mol", "10^-3", 1e-3, ["negative", "after the unit"]),
        ("Mw [kg/mol x 10^3]", "Mw", "kg/mol", "x 10^3", 1e3, ["times sign", "after the unit"]),
        # the plain leading form with a negative exponent (flattened, TeX, superscript and e-notation prints)
        ("M (10^-3 g/mol)", "M", "g/mol", "10^-3", 1e-3, ["negative"]),
        ("D (10^-7 cm2/s)", "D", "cm2/s", "10^-7", 1e-7, ["negative"]),
        ("M (10⁻³ g/mol)", "M", "g/mol", "10⁻³", 1e-3, ["negative"]),
        ("M (10^{-3} g/mol)", "M", "g/mol", "10^{-3}", 1e-3, ["negative"]),
        ("M (10-3 g/mol)", "M", "g/mol", "10-3", 1e-3, ["negative"]),
        ("c (1e-3 mol/L)", "c", "mol/L", "1e-3", 1e-3, ["negative"]),
        ("M (10**-3 g/mol)", "M", "g/mol", "10**-3", 1e-3, ["negative"]),  # "**" is no times sign (verifier)
    ],
)
def test_other_powers_in_the_unit_bracket_name_both_readings(raw, quantity, unit, multiplier, factor, reasons):
    """Round 7 (lead's decision): only the prefixed unit fixes a direction; every other in-bracket power is undecided."""
    parsed = parse_axis_title(raw)
    assert (parsed.quantity, parsed.unit, parsed.multiplier) == (quantity, unit, multiplier)
    detail = parsed.multiplier_detail
    assert detail.form == "bracket"
    assert detail.factor == pytest.approx(factor)
    assert detail.value_factor is None
    f, inverse = f"{factor:g}", f"{1.0 / factor:g}"
    assert f"quantity = printed value x {f})" in detail.meaning
    assert f"quantity = printed value x {inverse})" in detail.meaning
    assert "inside the unit bracket" in detail.meaning and "magnitude" in detail.meaning
    why = detail.meaning.split(". Authors")[0]
    for reason in reasons:  # the meaning says why the notation does not fix the direction, and nothing it is not
        assert reason in why
    for reason in {"times sign", "negative", "after the unit"} - set(reasons):
        assert reason not in why
    assert not parsed.multiplier_suspected


@pytest.mark.parametrize(
    "raw, form, value_factor",
    [
        ("Mn (10^3)", "bracket", None),  # a power alone in brackets: no unit for it to prefix
        ("Mn (10^-3)", "bracket", None),
        ("M (10^3, g/mol)", "bracket", None),  # set off from the unit by a comma
        ("Mw (10E3 g/mol)", "unit", None),  # no single factor named: nothing decided
        ("M (x103 g/mol)", "bracket", None),
        ("M / 10^3 g mol^-1", "ratio", 1e3),  # (i) the ratio form is unchanged
        ("M/10^3 (g/mol)", "ratio", 1e3),
    ],
)
def test_unit_bracket_rule_edge_forms(raw, form, value_factor):
    detail = parse_axis_title(raw).multiplier_detail
    assert detail.form == form
    assert detail.value_factor == (None if value_factor is None else pytest.approx(value_factor))
    if "," in raw:
        assert "not printed directly before the unit" in detail.meaning


@pytest.mark.parametrize("raw", ["Mw (approx. 10^3 g/mol)", "c (in 10^3 mg/L)"])
def test_power_after_a_word_that_is_no_unit_is_not_said_to_follow_the_unit(raw):
    """Verifier (round 7): undecided, and the meaning does not claim the factor stands after the unit."""
    detail = parse_axis_title(raw).multiplier_detail
    assert detail.form == "bracket" and detail.value_factor is None
    why = detail.meaning.split(". Authors")[0]
    assert "after other text in the bracket" in why and "after the unit" not in why


@pytest.mark.parametrize("raw", ["x10^3", "×10⁻³", "(×10^4)"])
def test_axis_end_scale_factor_keeps_its_direction(raw):
    """Round 7: (ii) a times-sign factor printed by plotting software at the axis end is unchanged."""
    detail = parse_axis_end_multiplier(raw)
    assert detail.form == "offset" and detail.value_factor == pytest.approx(detail.factor)


@pytest.mark.parametrize(
    "raw, quantity, unit",
    [
        ("c (mg/10^3 L)", "c", "mg/10^3 L"),
        ("c (mg / 10^3 L)", "c", "mg / 10^3 L"),
        ("c (mg/10³ L)", "c", "mg/10³ L"),
        ("c, mg/10^3 L", "c", "mg/10^3 L"),
    ],
)
def test_power_counted_in_a_unit_denominator_is_no_doubt(raw, quantity, unit):
    """Round 7 item 2: the count in the denominator of a unit ratio belongs to the unit and raises no doubt."""
    parsed = parse_axis_title(raw)
    assert (parsed.quantity, parsed.unit, parsed.multiplier) == (quantity, unit, None)
    assert not parsed.multiplier_suspected


@pytest.mark.parametrize("raw", ["Intensity (10^3 counts s^-1) x 10^3", "M x 10^3 ×10^3", "Mn (g/mol 10^3) ×10^3"])
def test_power_outside_a_unit_count_is_still_suspected(raw):
    """Round 7 item 2: the exemption covers only a power the unit grammar reads as a denominator count."""
    assert parse_axis_title(raw).multiplier_suspected


@pytest.mark.parametrize(
    "raw, quantity, unit",
    [
        ("h / 100 cm", "h / 100 cm", None),  # 'hours per 100 cm' or h/(100 cm): kept whole, as printed
        ("h/100 cm", "h/100 cm", None),
        ("g/1000 mL", "g/1000 mL", None),
        ("min", None, "min"),  # a unit alone, without a count, is still a unit
        ("g/mol", None, "g/mol"),
    ],
)
def test_whole_title_with_a_count_in_a_unit_is_not_taken_for_a_unit(raw, quantity, unit):
    """Round 7 item 3: a title that is only 'symbol / count unit' is ambiguous and is kept whole in the quantity."""
    parsed = parse_axis_title(raw)
    assert (parsed.quantity, parsed.unit, parsed.multiplier) == (quantity, unit, None)


@pytest.mark.parametrize(
    "raw, quantity, unit",
    [("V / 1000 mL", "V", "mL"), ("m / 1000 g", "m", "g"), ("A / 1000 mAU", "A", "mAU"), ("h / 10^3 cm", "h", "cm")],
)
def test_ratio_form_keeps_a_one_letter_symbol_as_the_quantity(raw, quantity, unit):
    """Round 7 item 3: in 'V / 1000 mL' the symbol before the slash is the quantity, not part of a unit 'V mL'."""
    parsed = parse_axis_title(raw)
    assert (parsed.quantity, parsed.unit) == (quantity, unit)
    assert parsed.multiplier_detail.form == "ratio"
    assert parsed.multiplier_detail.value_factor == pytest.approx(1e3)
