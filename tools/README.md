# chromfig tables

`chromfig run` writes, for every figure, a CSV of digitized points (`<pdf>/data/<key>.csv`) and a
metadata JSON file (`<pdf>/metadata/<key>.json`) with the axis titles, units, scales, tick labels,
series and flags. `chromfig_tables.py` collects a finished run folder into a few tables:

- one table of points per PDF (a CSV file per PDF, and/or a workbook sheet per figure or per PDF),
  where every row also names its figure, the figure's status and review flag, and the title and
  scale of its axes;
- four index tables made from the JSON files: `figures`, `panels`, `axes`, `series`.

The script only reads the run folder and does not import chromfig. It changes no value: every
number is copied as the pipeline wrote it. It adds no judgement either: what the pipeline calls a
digitized estimate stays one, and a figure the pipeline flagged for review stays flagged.

## Use

```
python tools/chromfig_tables.py RUN_DIR                      # CSV tables and a workbook, in RUN_DIR_tables/
python tools/chromfig_tables.py RUN_DIR -o OUT --format excel --sheets pdf
python tools/chromfig_tables.py RUN_DIR -o OUT --format csv --pdf "[319] c5py00278h"
```

`RUN_DIR` is the output folder of `chromfig run` (the folder that holds `summary.csv`). The commands
on this page are run from the root folder of the repository.

| Option | Meaning |
| --- | --- |
| `-o OUT` | folder for the tables; must lie outside the run folder (default: `<RUN_DIR>_tables` beside it) |
| `--format csv\|excel\|both` | what to write (default `both`) |
| `--sheets figure\|pdf` | workbook: one sheet of points per figure (default) or per PDF |
| `--name NAME` | file name of the workbook without `.xlsx` (default: the name of the run folder) |
| `--pdf NAME` | convert only this PDF (file name, with or without `.pdf`); can be repeated |
| `--csv-encoding utf-8-sig\|utf-8` | `utf-8-sig` (default) starts each CSV with a byte-order mark, which Excel needs to show non-ASCII characters |
| `--overwrite` | replace the tables of an earlier conversion in `OUT` (only the files its manifest lists) |

Exit status: 0 done; 1 done, but problems were found in the run folder (a missing file, a row count
that differs from `summary.csv` or from the metadata; listed on stderr, in the column `problems` of
the table `figures`, and in `tables_manifest.json`); 2 nothing written.

Needs Python 3.9 or later; the workbook needs `openpyxl` (`pip install openpyxl`). Run on Python
3.14 (tests and full runs), 3.12 (one PDF, both formats) and 3.9 (one PDF, CSV only), with openpyxl
3.1.5.

## What it writes

```
OUT/
  figures.csv   one row per figure the pipeline found, with or without data: every column of
                summary.csv, the caption, the rows found in its data CSV, and where its points are
  panels.csv    one row per plot panel: state, class, flags
  axes.csv      one row per axis: title as read (title_raw), quantity, unit, scale, printed
                multiplier, labelled range, tick labels used and rejected in the calibration, fit
  series.csv    one row per data series: label, type, axis, ranges, style, flags, rows of points
  points/<PDF>.csv      the points of all figures of one PDF
  <NAME>.xlsx           README, figures, panels, axes, series, then the sheets of points
  README.txt            what the tables are, and which run they came from
  tables_manifest.json  the run folder, pipeline version and configuration hash, options, counts,
                        SHA-256 of every file written, problems; "complete": false marks a
                        conversion that stopped half-way
```

Columns of the points: `pdf_file, page, figure_label, figure_status, review_recommended`, then the
25 columns of the pipeline's data CSV unchanged (`figure_key` ... `y_multiplier_value_factor`; see
[the user guide](../docs/GUIDE.md#the-data-csv)), then `x_axis_title, x_scale, y_axis_title, y_scale`.

In the workbook, numbers are stored as numbers and everything else as text. A label that starts
with `=` stays text, and control characters that a worksheet cannot hold are removed there (the CSV
tables keep them; the manifest counts such cells). In the sheet `figures`, the column `data_sheet`
links each figure to the row where its points start.

## Reading the tables

- Every value is a digitized estimate of a coordinate drawn in a published figure, not the original
  measurement. Compare a figure with its overlay image before using its values (column `overlay` of
  `figures`: a path inside the run folder). `review_recommended = yes` means the pipeline itself
  doubts a value of the figure; `no` does not mean the values were checked.
- `x` and `y` are in the scale of the printed tick values. A printed multiplier is reported in
  `*_multiplier` and never applied.
- When `y_unit` is `fraction_of_plot_height`, the y axis had no numeric scale: `y` is then the
  position in the plot area (0 = bottom, 1 = top), not a value of the plotted quantity.
- Units and titles are as read from the figure, including misreadings.
- With pandas, read a points file with `pd.read_csv(path, low_memory=False)`: mostly empty text
  columns otherwise give a mixed-types warning.

## Checking a conversion

```
python tools/verify_chromfig_tables.py RUN_DIR OUT
```

rebuilds every expected value from the run folder without using the converter and compares the CSV
tables and the workbook with them cell by cell. It shows that the tables hold what the pipeline
wrote, unchanged and complete. It says nothing about whether the pipeline's values are right.

Tests of the converter, on a small hand-written run folder:

```
python -m pytest tools
```
