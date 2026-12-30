# Results: the digitized data as Excel workbooks

The three workbooks in this folder hold what the frozen ChromFig pipeline (version 0.1.0, default
OCR reader Tesseract) exported for the 28 papers of its validation. They were made from the output
folders of three runs by [`tools/chromfig_tables.py`](../tools/README.md), which copies every number
as the pipeline wrote it and adds no judgement.

GitHub cannot show an Excel workbook in the browser. Download a workbook (they are 37 MB, 7 MB and
10 MB) and open the sheet `figures` first.

> **These values are unchecked estimates, and many of them are wrong.** The validation report names
> no check of the figures by a person. A blind review by AI models judged 43 of the 60 figures of
> the hold-out papers seriously wrong, and 33 of the 62 figures it looked at in six of the
> development papers ([docs/VALIDATION.md](../docs/VALIDATION.md)). The workbooks hold those figures
> too, exactly as they were exported: a lost series, a trace that jumps to a neighbouring curve,
> text exported as data and a misread axis are all in here. The blind reviews did not cover the
> output for the other eleven development papers and for the four touched papers. Do not use a
> value before you have compared its figure with the paper.

## The three workbooks

| Workbook | Papers | Figures found | Status of the figures | Figures with data | Review recommended |
| --- | --- | --- | --- | --- | --- |
| `chromfig_dev_17_papers.xlsx` | 17 | 176 | 5 `digitized`, 140 `partial`, 28 `unsupported`, 3 `failed` | 145 | 126 figures |
| `chromfig_holdout_7_papers.xlsx` | 7 | 60 | 0 `digitized`, 47 `partial`, 9 `unsupported`, 4 `failed` | 47 | 49 figures |
| `chromfig_holdout_touched_4_papers.xlsx` | 4 | 44 | 1 `digitized`, 35 `partial`, 6 `unsupported`, 2 `failed` | 36 | 36 figures |

| Workbook | Rows of points | Rows where `y` is only a fraction of the plot height | Series listed | Series without exported points |
| --- | --- | --- | --- | --- |
| `chromfig_dev_17_papers.xlsx` | 345,985 | 311,683 (90 %) | 1020 | 40 |
| `chromfig_holdout_7_papers.xlsx` | 65,673 | 36,053 (55 %) | 367 | 88 |
| `chromfig_holdout_touched_4_papers.xlsx` | 100,032 | 92,071 (92 %) | 240 | 37 |

What the three sets are:

- **Development papers (`dev`, 17 papers).** The rules of the pipeline were written and repaired
  while looking at these papers. Results on them are in-sample and optimistic.
- **Hold-out papers (`holdout`, 7 papers).** They were not opened during development. The frozen
  code was run on them once with each of the two OCR reader settings that were measured (the
  default, Tesseract, and `tesseract_rapid_titles`); the workbook is the run with the default
  reader. This is the only out-of-sample set, and it is not fully independent: the text of
  two of the seven papers (`[276]` and `[49]`) was read as a wording source for the classification
  definitions, and the list of known difficulties in `docs/DESIGN.md` was compiled from the census
  of all 28 papers.
- **Touched papers (`holdout_touched`, 4 papers).** They were meant for the hold-out but were used
  during development. They are reported separately and are never out-of-sample.

The papers, named as their PDF files were named in the collection that was digitized (the number in
square brackets is the index of the file there, and tells apart the three papers named
`Pasch1993`). Full references are not included;
[docs/DEFINITIONS.md](../docs/DEFINITIONS.md#4-evidence-table) gives a reference or a DOI for some
of the papers.

- Development: `[28] Braun1998`, `[47] Pasch1993`, `[80] Pasch1993`, `[201] Ahmed2009`,
  `[203] 10.1016j.chroma.2017.01.075`, `[221] 10.1016j.chroma.2015.02.012`, `[223] Hiller2011`,
  `[232] Malik2009`, `[246] Sinha2012`, `[251] Trathnigg2005`, `[282] c8ra05000g`,
  `[284] c5ra25216d`, `[289] 10.1016j.chroma.2014.12.022`, `[301] c7ra08804c`,
  `[306] 10.1021acs.macromol.2c01087`, `[318] 10.1021acs.macromol.7b01786`, `[359] Malik2014`
- Hold-out: `[49] Pasch1993`, `[60] Pasch1996`, `[61] Pasch1994`, `[272] Hiller2009`,
  `[276] Deshmukh2023`, `[294] Malik2008`, `[385] Mass2008`
- Touched: `[265] Trathnigg2010`, `[319] c5py00278h`, `[323] 10.1016j.chroma.2016.03.008`,
  `[335] 10.1021acs.macromol.9b01779`

## What a workbook holds

| Sheet | Content |
| --- | --- |
| `README` | what the tables are, which run they came from, and what the columns mean |
| `figures` | one row per figure the pipeline found, with or without data: status, review flag, class, counts, flags and the caption. The column `data_sheet` links to the sheet of points of the figure |
| `panels` | one row per plot panel: its state, its class and its flags |
| `axes` | one row per axis: the title as read from the figure, quantity, unit, scale, the tick labels used and rejected in the calibration, and the fit |
| `series` | one row per data series: label, type, ranges, drawing style, flags and the number of its rows of points. A series with `n_rows_in_csv` = 0 was found but not exported |
| one sheet per figure with data | the digitized points, one row per point. The sheet is named after the PDF and the figure key, for example `272 Hiller2009 p003_fig01` (Figure 1 on page 3) |

Numbers are stored as numbers and everything else as text. The columns of the points are described
in the sheet `README` and in the [user guide](../docs/GUIDE.md#the-data-csv).

## How to read the values

- Every value is a **digitized estimate of a coordinate drawn in a published figure**. It is not the
  original measurement. For a curve, the points are samples of the drawn line, not the points the
  authors measured; for a series of markers, they are the centres of the drawn symbols. Every row
  carries `data_status` = `digitized_estimate`.
- `x` and `y` are on the scale of the printed tick labels. A multiplier printed on an axis is
  reported in `x_multiplier` or `y_multiplier` and is never applied.
- When `y_unit` is `fraction_of_plot_height`, the y axis could not be calibrated: it prints no
  numbers (for example a chromatogram drawn with an arbitrary detector scale), its labels could not
  be calibrated, or no y axis line was found. `y` is then the position in the plot area (0 at the
  bottom, 1 at the top), not a value of the plotted quantity. **This is the case for most rows**
  (second table above).
- `figure_status` is `digitized`, `partial`, `unsupported` or `failed`. `review_recommended` = `yes`
  means that the pipeline itself doubts an exported value of the figure, or that it saw lines that
  could be plot axes but could not build a panel from them (then nothing was exported). `no` does
  not mean that the values were checked, and `digitized` is not a pass either.
- Titles, units, labels and captions are as read from the PDF, including misreadings.
- The columns `flags`, `flags_error`, `flags_warning` and `flags_info` hold flag codes;
  [`src/chromfig/flags.py`](../src/chromfig/flags.py) lists each with a one-sentence meaning. The
  codes in `point_flags` are listed in [docs/DESIGN.md](../docs/DESIGN.md#point-codes).

## What is not here

- **The papers.** No PDF is part of this repository.
- **The figure crops and overlays.** The columns `figure_png`, `csv`, `metadata` and `overlay` of
  the sheet `figures` name files of the output folder of the run. Those folders are not part of this
  repository. To check a figure, get the paper and compare the rows of the workbook with the figure
  itself. You can also run ChromFig on the PDF and look at the overlay it writes
  ([user guide](../docs/GUIDE.md#reviewing-a-run)), but a new run is not the run in the workbook:
  with another copy of the PDF or other software versions its values can differ, so compare its
  data CSV with the rows of the workbook, or use the values of the new run.
- **A judgement.** The workbooks say what was exported, not whether it is right.

The figures and their captions belong to the papers they come from. The column `caption` holds each
caption as it was read from the PDF.

## Provenance: how the workbooks were made and checked

You do not need this section to use a workbook. It records where the files come from.

| | Development | Hold-out | Touched |
| --- | --- | --- | --- |
| Run started (UTC) | 2026-11-13 11:52:30 | 2026-11-14 01:58:24 | 2026-11-14 02:08:03 |
| Tables made (UTC) | 2026-11-14 23:32:14 | 2026-11-14 23:40:12 | 2026-11-14 23:41:43 |
| Sheets | 150 | 52 | 41 |
| Panels, axes, series | 293, 573, 1020 | 114, 217, 367 | 53, 111, 240 |

All three runs used the frozen code: chromfig 0.1.0, OCR engine `tesseract` (`tesseract
v5.3.4.20240503`), configuration hash
`0246d19e421dbc0fe2069a4bad644879ad85ca5fb4b1b9522474373a5a43a7ee`. The tables were made by
`chromfig_tables.py` 1.0.0.

Checks:

- On 2026-11-14 each conversion was compared with the output folder of its run by
  [`tools/verify_chromfig_tables.py`](../tools/README.md), which rebuilds every expected value
  without using the converter. All checks passed for the three sets.
- On 2026-12-30 the workbooks in this folder were compared with the CSV tables of their conversions,
  whose SHA-256 hashes equal those recorded when they were made: every data cell of the four index
  sheets and of the sheets of points, 11,817,262 cells (development), 2,252,599 (hold-out) and
  3,412,824 (touched), with no difference. The sheet `README` was not part of this comparison.

These checks show that the workbooks hold what the pipeline wrote, unchanged and complete. They say
nothing about whether the pipeline's values are right.

Two things differ from the workbooks as first made:

- In the sheet `README`, the line `Run folder` names the folder of the run without the local path
  in front of it. Nothing else was changed in the workbooks of the hold-out and touched papers.
- The workbook of the development papers was written again on 2026-12-30 from the CSV tables of its
  conversion, with the converter's own writer, because the first file had since been opened and
  saved in Excel. That had changed 92 of its 2,091,207 numbers in the last binary digit. The same
  procedure reproduces the workbooks of the two other sets byte for byte in every sheet.

| Workbook | Size in bytes | SHA-256 |
| --- | --- | --- |
| `chromfig_dev_17_papers.xlsx` | 36,621,603 | `b0db129d8ecdc8dc2bf2297f90c625d4f41d3411f007337cc208946b134b6edc` |
| `chromfig_holdout_7_papers.xlsx` | 6,863,402 | `7e94667357734a6f42e8d2365b87684a1cb2cb8a5f340cf9ed95ddf7b7149b79` |
| `chromfig_holdout_touched_4_papers.xlsx` | 10,476,955 | `820b9a303aec302af75a55db4469b5d2113381e9946324eee1e25b62d62c80ac` |

A workbook that was opened and saved in Excel is no longer the file listed here: Excel writes the
whole file again and can change the last digit of a number. Compare the SHA-256 when it matters.
