# ChromFig user guide

This is the full guide to ChromFig. The front page of the repository, [README.md](../README.md), is the
short version, and [results/README.md](../results/README.md) describes the Excel workbooks of results.

ChromFig finds the figures in research-paper PDFs on polymer chromatography, reads their axes,
classifies each plot panel and digitizes the plotted data. Its two targets are **chromatograms**
(detector response against elution volume or time) and **critical diagrams** (molar mass against
elution volume or time for polymer standards, usually with one series or panel per chromatographic
condition). For each figure it writes a JSON metadata file and, as far as they could be made, the
figure crop, a CSV file of the digitized coordinates, and an overlay image that draws the result on
the figure, so that you can check it by eye.

The Python package and its command are both named `chromfig`.

| | |
| --- | --- |
| Version | 0.1.0. The pipeline was frozen (its code and settings fixed) on 2026-11-13, at commit `1b826d8` of the development repository; an optional vision-model cross-check was added after the freeze |
| Input | PDF files, with figures drawn as vector graphics, embedded as images, or on scanned pages |
| Output | per figure: crop, data CSV, metadata JSON and overlay; per run: a summary, a list of failures, a report and an HTML review page |
| Where it runs | on your own computer, on the CPU, without network access. Only the optional vision-model cross-check runs elsewhere: on a GPU cluster that you choose |
| Requirements | Python 3.10 or later, and Tesseract OCR |
| Method | rule-based analysis of the PDF's drawings and of the rendered figure. The only trained models in the pipeline are those of the OCR engine |

> **Check every figure before you use its numbers.** ChromFig is a research prototype. Its only
> out-of-sample test covers seven papers. None of the 60 figures it found there reached the status
> `digitized`, and a blind review by AI models (no human reviewer) judged 43 of the 60 seriously
> wrong. Twelve of the defects they recorded were wrong numbers exported without any warning flag.
> Compare every figure whose values you use with its overlay image. The numbers are in
> [How reliable is it?](#how-reliable-is-it)

## Contents

- [What the numbers are](#what-the-numbers-are)
- [Example](#example)
- [How reliable is it?](#how-reliable-is-it)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Command line](#command-line)
- [What a run writes](#what-a-run-writes)
- [Reviewing a run](#reviewing-a-run)
- [Tables for spreadsheets](#tables-for-spreadsheets)
- [How it works](#how-it-works)
- [Optional: cross-check by a vision model](#optional-cross-check-by-a-vision-model)
- [Reproducing the validation](#reproducing-the-validation)
- [Tests](#tests)
- [Project layout and documentation](#project-layout-and-documentation)
- [External services and data](#external-services-and-data)
- [Author and license](#author-and-license)

## What the numbers are

Every exported value is a **digitized estimate of a coordinate drawn in a published figure**. It is
not the original measurement. A published curve does not reveal the original data or its sampling
interval: the points in a CSV file are samples of the drawn line, not the points the authors
measured. Every CSV row carries `data_status` = `digitized_estimate`, and every metadata file and
run report repeats the statement.

Three rules of the design ([docs/DESIGN.md](DESIGN.md)) follow from this:

- **No invented values.** What cannot be recovered (an axis, a scale, a stretch of a curve) is to
  be flagged and left out: nothing is interpolated across a gap and no axis is guessed. This is a
  rule of the code, not a measured property. The blind review found wrong values that were exported
  without a flag.
- **One conversion path.** Pixels become values of the plotted quantity only through the fitted
  axis calibration. The one exception is a y axis that could not be calibrated: y is then exported
  as a fraction of the plot height and flagged (`y_relative_only`). Every CSV row also keeps the
  pixel position (`x_px`, `y_px`), so each value can be traced back to the figure.
- **Printed multipliers are never applied.** A scale factor printed on an axis (such as "×10³" in
  an axis title) is recorded, and `x` and `y` stay on the scale of the printed tick labels.

## Example

The two images are overlays that ChromFig wrote for two synthetic figures of its own benchmark
(`chromfig benchmark --subset smoke`, run on 2026-11-20 with the pinned library versions). The
figures are drawn by matplotlib from known data, so the right answer is known. An overlay is the
figure crop with the result drawn on top of it.

<img src="images/example_overlay_chromatogram.png" width="560" alt="Overlay of a synthetic chromatogram: the traced curve in red on the black curve, the plot area outlined in green, tick values in blue">

*A chromatogram drawn as vector graphics (benchmark case `chrom_overlap__vector`). Status
`digitized`, one series, 800 points, no review reason. The benchmark finds no defect.*

<img src="images/example_overlay_two_panels.png" width="900" alt="Overlay of a synthetic two-panel figure: stacked chromatograms in panel A and a critical diagram with two series in panel B">

*A figure with two panels, embedded in the PDF as a 150 dpi JPEG image (case
`mp_side_chrom_cd__r150j75`). Status `partial`, review recommended. In panel A the y axis has no
numbers, so y is exported as a fraction of the plot height, and the stacked curves are flagged as
overlapping. In panel B, 5 of the 8 points of series s1 are marked as low confidence. The
benchmark, which knows the true data, finds no defect in this figure: a review flag asks you to
look, it is not a verdict.*

How to read an overlay:

- orange dashed box: the panel; green box: the plot area; light blue lines: the axes that were found;
- blue ticks with a number: tick labels used in the axis fit, with the value assigned to each; red:
  a tick label that was read and then rejected by the fit;
- coloured lines and hollow markers: the exported series, each with its id (`s1`, `s2`, ...), in
  colours chosen to stand out from the ink they trace;
- white dashes over a series (with a `?` where they start) and square markers: points that may
  belong to another curve;
- dotted boxes: findings of the ink audit, a last check that compares the exported series with the
  ink of the figure and can only add warning flags (for example for data that may have been missed,
  or for points that lie on text);
- the note of each panel: its class, the status of the figure, and for each axis the scale, the
  number of ticks used and rejected, and the residuals of the fit in pixels.

Both figures are synthetic and much cleaner than most figures in papers.

## How reliable is it?

All numbers in this section are for the frozen pipeline with the default OCR reader (Tesseract) and
come from [docs/VALIDATION.md](VALIDATION.md), which gives the full account.

Some words first. The code and its settings were *frozen* on 2026-11-13 and then run on seven
*hold-out* papers that had not been opened during development, once with each of the two OCR reader
settings declared before the freeze: results on them are *out-of-sample*.
Results on the 17 development papers are *in-sample*. The rules were written and repaired while
looking at those papers, so in-sample results are optimistic.

Two limits apply to everything below:

- **There is no ground truth for real papers.** The references are a *census* (a visual reading of
  every figure by an AI model, partly cross-checked by other models) and a *blind review* (AI
  models that looked at the crops, the overlays and the exported values, and were told not to open
  the census, earlier reviews, the PDFs or the source code). Each figure was judged by one
  reviewer, and the verdicts were not cross-checked. The report does not name the models, and it
  names no check of the figures by a person. No value was compared with the experimental data
  behind a figure. Only the synthetic benchmark has known answers.
- **The out-of-sample test is small.** It is seven papers (57 census figures, 121 panels), measured
  once. No uncertainty interval was computed, and the independent unit is the paper, not the
  figure. The set is also not fully independent: the text of two of the seven papers was read as a
  wording source for the classification definitions, and the list of known difficulties in
  `docs/DESIGN.md` was compiled from the census of all 28 papers.

### Hold-out papers (out-of-sample)

| Question | Result |
| --- | --- |
| Were the figures found? | All 57 census figures were located. The pipeline exported 60 figures; 3 of them match no census figure |
| Status of the 60 exported figures | 0 `digitized`, 47 `partial`, 9 `unsupported`, 4 `failed`. The report does not say why each of the 47 is `partial`. A figure whose y axis could not be calibrated, such as a chromatogram without numbers on its y axis, is `partial` at best ([Status of a figure](#status-of-a-figure)) |
| Review flag (`review_recommended`) | set on 49 of the 60 |
| Verdicts of the blind review | 43 of 60 (72 %) seriously wrong: 32 with major defects, 8 wrong, and 3 rejected that should have been digitized. 11 (18 %) good or with minor defects (3 and 8). The other 6 were correctly rejected |
| Does the review flag catch the bad figures? | It is set on 40 of the 43 seriously wrong figures, but also on 7 of the 11 good-or-minor ones. Of the 11 figures without the flag, 3 were seriously wrong |
| Defects recorded by the reviewers | 231: 84 minor, 135 major and 12 critical. Critical means wrong numbers exported with no flag that warns of them. The most common major or critical kinds: a missing series (32), a trace that jumps or merges curves (17), a wrong class (17) |
| Panel class against the census | agrees on 86 of 121 panels (71 %). 12 of the 86 are panels refused as `unsupported`, which the scoring counts as agreement with the census class "other". One panel got a wrong decided class; the other disagreements are `uncertain` or missing output |
| Number of series per panel against the census | agrees on 41 of the 99 panels scored for it (41 %): chromatograms 27 of 59, critical diagrams 4 of 11 |
| Tick labels recovered | 1091 of 1242 (88 %) |
| Axis titles fully exact (quantity, unit, multiplier, log) | 142 of 195 (73 %) |
| Axis scale type (linear or log) | agrees on 189 of 220 axes (86 %) |
| Coordinates in the reviewers' spot checks | The reviewers read values off the printed axes and compared them with the exported ones: 153 checks, 150 of them scored. Median error 0.155 % of the axis span; 139 within 1 %, 9 over 2 % (the largest 228 %, where an exponent was exported as the molar mass). Left out of the 150: two incomplete checks, and a negative molar mass that was exported where the reviewer read 20000 |

What this means in practice:

- On these seven papers every census figure was located, and tick labels and the scale type were
  mostly recovered. But one misread axis rescales every value of a panel.
- **Separating and following the data series is the weak part.** Most serious errors are
  structural: a series is lost, a trace jumps to a neighbouring curve, text or legend marks are
  exported as data, or an axis is misread.
- Where a series is confirmed on the overlay to follow one curve, on an axis whose tick values match
  the printed labels, the spot-checked positions were close to the printed axes. These spot checks
  were chosen by the reviewers, mostly on series that had been found; they say nothing about lost
  or false series.
- The absence of the review flag is not a pass, and neither is the status `digitized`.

### Other measurements

- **Development papers (17, in-sample, so optimistic).** Panel class agrees with the census on 293
  of 312 panels (19 of them refused panels) and 2263 of 2356 tick labels were recovered, but the
  number of series per panel agrees on only 119 of 282 panels. Of the 176 exported figures, 5 were
  `digitized`, 140 `partial`, 28 `unsupported` and 3 `failed`. A blind review of six of these papers
  judged 33 of 62 figures seriously wrong. It judged the five `digitized` figures as three good,
  one with major defects and one wrong.
- **Synthetic benchmark (134 cases with known data).** 76 cases were strictly correct with the
  development seed 20261108 and 79 with seed 20261114 (new drawn data, but the same kinds of figure
  that were used during tuning). By the way the figure is stored, the share of strictly correct
  cases was 0.913 and 0.935 for vector figures (46 cases), 0.688 and 0.812 for vector figures with
  outlined text (16), 0.354 and 0.354 for raster figures (48), and 0.25 and 0.25 for scans (24).
  These scores are specific to the generator and are not an estimate of accuracy on figures from
  papers.
- **Four more papers** (`holdout_touched`) had been meant for the hold-out but were used during
  development. They are reported separately in `docs/VALIDATION.md` and are never out-of-sample.
- **Not measured:** accuracy of exported curves on real figures against digitized ground truth,
  variation between repeated runs, papers outside polymer chromatography, and any OCR reader other
  than Tesseract and `tesseract_rapid_titles`.

### What goes wrong

Failure patterns that the reviewers reported (`docs/VALIDATION.md`, section 10, lists 19, nearly
all with a figure where the pattern was seen; the list gives no frequencies):

- annotation text, arrows, frames, legend boxes and legend keys are traced and exported as data;
- overlapping or stacked curves are fragmented, merged or swapped, so that a series follows one
  curve and then another;
- whole series are lost without a flag, especially black curves next to coloured ones and dotted or
  dashed curves;
- insets and lettered sub-panels are not separated, and a part is calibrated with the wrong axis;
- sharp peak tops in raster figures are cut off;
- axes with two scales and tick labels written with exponents are misread, and a consistent
  misreading of raster tick labels can rescale a whole axis;
- series on a secondary axis are exported in the units of the primary axis (this one is flagged);
- panels are left `uncertain` although, in the reviewers' judgement, caption and axes settle the
  class. On the hold-out papers 30 of 121 panels were `uncertain`.

Plots with two-scale axes, insets with their own axes and exponent-style log tick labels are not
handled and are **not refused**: numbers are exported for them, and they were wrong in the cases the
reviewers saw. Refused as `unsupported` are 2D contour plots, bar charts, schematics, schemes,
stick spectra and perspective 3D plots, but only when the classifier recognizes them: a contour
plot that is taken for something else is not refused.

## Installation

You need:

- **Python 3.10 or later.** The frozen measurements were made with Python 3.14.2 on Windows. Other
  Python versions and operating systems were not measured.
- **Tesseract OCR** with its English language data, installed as a separate program
  (<https://github.com/tesseract-ocr/tesseract>). It is not a Python package and pip does not
  install it. The frozen measurements used `tesseract v5.3.4.20240503`. The command
  `tesseract --version` shows whether it is on your `PATH`.
- **The source:** a clone of this repository.

Install into a virtual environment, from the root folder of the clone:

```
pip install -r requirements.txt
pip install -e .
chromfig --version
```

The last command prints `chromfig 0.1.0`. The direct dependencies are pymupdf, numpy, scipy, pillow
and matplotlib. `pyproject.toml` gives only lower bounds for them; `requirements.txt` pins the
versions of the frozen measurements. Those pinned versions were used with Python 3.14.2. They
need Python 3.12 or later: the package metadata of numpy 2.5.4 and scipy 1.18.1 asks for it, and
that of pymupdf 2.1, pillow 13.0.0 and matplotlib 3.11.2 asks for Python 3.11 or later (read on
2026-12-30; an installation on Python 3.12 or 3.13 was not tried). Without the first `pip` line you
get the newest versions that fit the lower bounds.

**Use the pinned versions when numbers must be reproducible.** Other versions can change the
results. In a check on 2026-11-20, eight synthetic PDFs were run with the pinned versions and with
a second set (pymupdf 1.27.2.3, scipy 1.17.1, pillow 12.0.0, matplotlib 3.10.8). Six of the seven
data files were identical (the eighth PDF holds a scheme, which is refused and has no data file).
In the seventh, a scanned figure, all x values differed by about 0.008 % of the x range; the y
values agreed within 0.1 % of the plot height for 99 % of the points, and one of the 2291 points
differed by 1.2 %. Seven tests also fail with the second set and pass with the pinned one
([Tests](#tests)). The figures of the synthetic benchmark are drawn by matplotlib, so its scores
depend on the matplotlib version too.

**How ChromFig finds Tesseract**, in this order:

1. the path given with `chromfig run --tesseract PATH`, or `ocr.cmd` in a configuration file;
2. otherwise the environment variable `TESSERACT_CMD`;
3. otherwise the first working `tesseract` on `PATH`, then
   `C:\Program Files\Tesseract-OCR\tesseract.exe`, then
   `C:\Program Files (x86)\Tesseract-OCR\tesseract.exe`.

A Tesseract named in step 1 or 2 is the only one tried: if it cannot run, the command stops with
exit status 2. If step 3 finds none, the run continues without OCR after the warning "Tesseract
was not found; OCR is unavailable", and every figure that reaches the text-reading step carries the
error flag `ocr_unavailable`. So when that warning does not appear in the progress output,
Tesseract was found; `run_manifest.json` records the version and path that were used.

**Optional second OCR engine** (RapidOCR; local CPU models that come with its package):

```
pip install -e ".[rapid]"
```

This installs `rapidocr==3.10.0` and `onnxruntime==1.31.1`, pinned because the results depend on the
version. It is needed only for `--ocr-engine rapid`, `combined` or `tesseract_rapid_titles`. On the
hold-out papers `tesseract_rapid_titles` was not clearly better than Tesseract alone (axis titles
close to the census: 162 against 158 of 195; titles fully exact: 139 against 142; tick labels
recovered: 1099 against 1091 of 1242), so Tesseract stays the default.

## Quick start

One PDF:

```
chromfig run "paper.pdf" -o out
```

A folder of PDFs, four at a time:

```
chromfig run papers/ -o out --workers 4
```

Then open `out/review.html` in a browser and compare the overlay of every figure you intend to use
with the figure itself ([Reviewing a run](#reviewing-a-run)).

`python -m chromfig` works in place of `chromfig`. File names with spaces and square brackets are
allowed; put them in quotes.

No PDF at hand? The benchmark makes its own. This generates eight synthetic PDFs with known data,
runs the pipeline on them and scores the result:

```
chromfig benchmark -o bench_smoke --subset smoke
chromfig run bench_smoke/reference/pdfs -o demo
```

The second command gives a normal run folder with `demo/review.html`. As a single observation of
speed (2026-11-20, one Windows 11 PC, one worker, while a test run was using the same PC): the two
commands took 66 s and 57 s, and each of the seven figures that gave data took 3 to 11 s. Run time
on real papers was not measured systematically.

## Command line

`chromfig --version` prints the version, and every command has `--help`. Progress is written to
stderr.

Exit status of `run`, `review`, `benchmark` and `census`: **0** when a run finished, even if some
figures failed (they are listed in `failures.csv`); **2** for bad arguments, a bad configuration
file, missing inputs, an OCR engine that cannot run, or a `--pages` or `--figure` selection that
matched no figure.

### `chromfig run PATHS... -o OUT`

Digitize the figures of PDF files or of folders that hold PDFs.

| Option | Meaning |
| --- | --- |
| `PATHS` | one or more PDF files or folders |
| `-o`, `--output OUT` | output folder (required; created if missing) |
| `--pages PAGES` | pages to process, for example `3,5-7` (the first page is 1) |
| `--figure FIGURE` | process only this figure, for example `Fig.6` |
| `--workers N` | number of worker processes, one PDF per worker (default 1) |
| `--in-process` | with `--workers 1`, run inside the calling process: no time limits and no protection against a crashing figure (for debugging) |
| `--config FILE` | JSON file with configuration overrides, for example `{"figures": {"stage": {"figure_timeout_s": 120}}}`. An unknown key is refused |
| `--tesseract PATH` | path of the Tesseract program; only this one is used |
| `--no-ocr` | read only the text embedded in the PDF |
| `--ocr-engine ENGINE` | `tesseract` (default), `rapid`, `combined` or `tesseract_rapid_titles`; all but `tesseract` need the `rapid` extra |
| `--no-audit` | skip the ink audit of the exported series (it is on by default) |
| `--no-review-page` | do not write `review.html` |

The settings that `--config` can change are the fields of the configuration classes
(`src/chromfig/config.py` and the modules it imports). The `config` object in the
`run_manifest.json` of any run lists all of them with their values and can be used as a template.

Each PDF runs in a worker process, also with one worker, unless `--in-process` is given. A worker
is stopped when one figure takes longer than 300 s; that figure gets the status `failed` with the
flag `processing_timed_out`. A worker that makes no progress for 600 s outside a figure is stopped
too: if the figures of the PDF were not yet known, the whole PDF is reported as one failed entry;
otherwise its remaining figures are handed to a new worker. The run goes on in every case.

### `chromfig review RUN_DIR [-o FILE]`

Write the HTML review page of a finished run again. `RUN_DIR` is the output folder of
`chromfig run`; `-o` names the file (default: `review.html` in `RUN_DIR`).

### `chromfig benchmark`

Generate synthetic reference PDFs with known data, run the pipeline on them and score it.

| Option | Meaning |
| --- | --- |
| `-o`, `--output OUT` | output folder of a new benchmark run |
| `--subset smoke` | use a small subset of the cases |
| `--seed SEED` | seed of the reference data (default 20261108) |
| `--workers N` | number of worker processes (default 1) |
| `--ocr-engine ENGINE` | as for `run` |
| `--rescore RUN_DIR` | score the saved outputs of an earlier benchmark again; runs nothing |
| `--report-dir OUT` | with `--rescore`: folder for the new reports (must differ from `RUN_DIR`) |

### `chromfig census --split SPLIT`

Run the pipeline on the PDFs of one part of the census and score it against the census. `SPLIT` is
`dev`, `holdout` or `holdout_touched`. The options `-o`, `--workers`, `--ocr-engine`, `--rescore`
and `--report-dir` work as for `benchmark`. This command needs the census files and the PDFs of
the census papers. Neither is part of this repository, so here the command stops with a message
that names the missing file. (The message also advises a source checkout installed in editable
mode. A clone of this repository is such a checkout and still lacks the files.) See
[Reproducing the validation](#reproducing-the-validation).

### `chromfig vlm bundle | apply | remove`

The optional cross-check of a finished run by a vision model:
[Optional: cross-check by a vision model](#optional-cross-check-by-a-vision-model).

## What a run writes

```
OUT/
  run_manifest.json        software versions, Tesseract path, configuration and its hash,
                           counts, the provenance of each PDF, run times
  summary.csv              one row per figure
  failures.csv             what was not digitized, with the reason
  report.md                counts by status and class, and details per PDF
  review.html              the review page
  <PDF name>/
    figures/<key>.png          the figure crop
    data/<key>.csv             the exported coordinates (only for digitized and partial figures)
    metadata/<key>.json        everything known about the figure
    overlays/<key>_overlay.png the result drawn on the crop (only when a panel was built)
```

The figure key names the page and the figure: `p001_fig03` is Figure 3 on page 1,
`p001_unnumbered01` a figure without a number, and `p001_scheme08` Scheme 8. A figure whose
processing was stopped by a time limit has only its metadata file.

Files that describe results are meant to be identical from run to run on the same input and with
the same software; clock times are kept under one key of `run_manifest.json`. In one check
(2026-11-20, eight synthetic PDFs, two runs with the pinned versions) all data CSVs and overlays
were identical byte for byte and the metadata files had the same content. Variation between runs
was not measured beyond checks of this kind, and other library versions can change the values
([Installation](#installation)).

### Status of a figure

| Status | Meaning |
| --- | --- |
| `digitized` | every panel was read with calibrated x and y axes, and no flag puts a value in doubt |
| `partial` | values were exported, but at least one panel is doubtful, has a y axis that could not be calibrated, failed or is out of scope |
| `unsupported` | every panel is a kind of plot that ChromFig does not digitize, or the figure has no axes, or its caption names a scheme |
| `failed` | no value could be exported |

A y axis cannot be calibrated when it prints no numbers (for example a chromatogram drawn with an
arbitrary detector scale), when its labels could not be calibrated, or when no y axis line was
found. The y values are then exported as fractions of the plot height, and the figure is `partial`
at best.

`review_recommended` (`yes` or `no` in `summary.csv`) is set when a flag of severity warning or
error puts an exported value in doubt, when at least half of the points of a series are marked as
low confidence, when a y axis has printed labels that could not be calibrated, or when lines that
could be axes were seen but no panel could be built. Flags that only say how a value is to be read
(for example `y_relative_only`) do not count. In the metadata file, `review_reasons` names the place
and the reason, for example `panel A, series s2: overlapping_curves` or
`panel B, series s1: low_confidence points (5 of 8)`. The exact rule is in `docs/DESIGN.md`.

A figure with data and without `review_recommended` carries no *known* doubt. That is not a proof
that its values are right.

Flags have three severities: `info` (context), `warning` (values exist but need a human look) and
`error` (a part could not be recovered). The 107 flag codes are listed, each with its severity and
a one-sentence meaning, in `src/chromfig/flags.py`; the review page shows them in words.

### The data CSV

One row per point, in long format, UTF-8.

<details>
<summary>The 25 columns</summary>

| Column | Meaning |
| --- | --- |
| `figure_key`, `panel_id`, `series_id` | the figure, the panel and the series of the point |
| `series_label` | the legend label of the series, when one was read |
| `series_type` | `continuous_curve`, `measured_marker`, `fitted_line`, `connecting_line` or `other_line` |
| `y_axis` | `primary` or `secondary` |
| `point_index` | number of the point within its series |
| `x`, `y` | the digitized values, on the scale of the printed tick labels |
| `x_unit`, `x_quantity`, `y_unit`, `y_quantity` | unit and quantity as read from the axis title |
| `y_err_low`, `y_err_high`, `x_err_low`, `x_err_high` | length of an error bar toward lower and toward higher values, in axis units (empty when there is none) |
| `x_px`, `y_px` | position of the point in the figure image, in pixels |
| `point_flags` | flag codes of this point, separated by `;` |
| `data_status` | always `digitized_estimate` |
| `x_multiplier`, `y_multiplier` | a scale multiplier printed on the axis, as read; it is never applied |
| `x_multiplier_value_factor`, `y_multiplier_value_factor` | the factor in quantity = value × factor, or `unknown` when the direction could not be told |

</details>

When the y axis of a series could not be calibrated, `y_unit` is `fraction_of_plot_height` and `y`
is the position in the plot area (0 at the bottom, 1 at the top), not a value of the plotted
quantity.

First rows of a real file (the two-panel example above):

```
figure_key,panel_id,series_id,series_label,series_type,y_axis,point_index,x,x_unit,x_quantity,y,y_unit,y_quantity,y_err_low,y_err_high,x_err_low,x_err_high,x_px,y_px,point_flags,data_status,x_multiplier,x_multiplier_value_factor,y_multiplier,y_multiplier_value_factor
p001_fig07,A,s1,,continuous_curve,primary,0,2.01790755,mL,Elution volume,0.7140953339,fraction_of_plot_height,Detector response,,,,,69.000,218.125,,digitized_estimate,,,,
p001_fig07,A,s1,,continuous_curve,primary,1,2.02139541,mL,Elution volume,0.7140953339,fraction_of_plot_height,Detector response,,,,,70.000,218.125,,digitized_estimate,,,,
```

### The other files

- **`summary.csv`** has 29 columns: `pdf_file, output_dir, figure_key, page, figure_label,
  figure_number, status, status_reason, review_recommended, review_reasons, class_label,
  class_subtype, class_score, extraction_method, storage, render_dpi, deskew_deg, n_panels,
  n_panels_with_data, n_series, n_points, n_series_not_exported, n_warning_flags, n_error_flags,
  flags, figure_png, csv, metadata, overlay`. `class_score` is a rule score between 0 and 1 (the
  share of three kinds of evidence that were present), not a probability.
- **`failures.csv`** has the columns `pdf_file, output_dir, figure_key, page, figure_label, status,
  reason, flags, kind`. `kind` is `figure` (a located figure that is unsupported or failed),
  `document` (a PDF that could not be processed), `orphan_caption` (a caption with no figure
  region), `rejected_region` (a plot-sized graphic without a caption that was not accepted as a
  figure) or `pdf_damaged`.
- **`metadata/<key>.json`** holds the status and its reason, the review reasons, the source PDF with
  its SHA-256, the page, figure label and caption, the render settings, the classification with its
  evidence, and for each panel the axes (title as read, quantity, unit, multiplier, scale, ticks
  with labels, values and residuals, calibration), the series, all flags and the ink audit; also
  the software versions and the hash of the configuration.

## Reviewing a run

`chromfig run` writes `review.html` at the root of the output folder. It is one offline file with no
external resource; it links to the files of the run by relative paths, so the folder can be moved or
zipped. It only reads the files of the run and repeats no analysis.

The figures are shown in three groups: *review recommended* (those with the most error flags
first; this group also holds a figure with nothing exported whose axes may have been missed),
*data exported, no review reason*, and *nothing exported: unsupported or failed*. Each figure has a
card with the crop, the overlay, the status and its reason, the class, the review reasons and other
warnings in plain words, the findings of the ink audit, and links to the CSV and metadata files.

For every figure you want to use, compare the overlay with the crop and check
([Example](#example) explains the colours):

- that every series you can see is there, and that nothing else was exported (text, arrows, frames,
  legend keys);
- that each series stays on one curve where curves cross, overlap or are stacked;
- that the blue tick values match the printed labels, that a log axis was read as log, and that an
  exponent was not read as a value;
- that an inset or a neighbouring panel was not calibrated with the axis of another panel;
- that peak tops in raster figures are not cut off;
- that series on a secondary axis are in the units of that axis;
- the class of each panel, when it matters to you.

Do this even when the review flag is not set and the status is `digitized`. The ink audit is a
warning layer: it can add flags and never changes a value, and when it says nothing, that does not
mean the figure is right.

## Tables for spreadsheets

`tools/chromfig_tables.py` collects a finished run folder into a few tables: one table of points per
PDF, four index tables (figures, panels, axes, series) and an Excel workbook. It only reads the run
folder, it does not import chromfig, and it copies every number as the pipeline wrote it.

```
python tools/chromfig_tables.py RUN_DIR
```

This writes `RUN_DIR_tables/` next to the run folder: `figures.csv`, `panels.csv`, `axes.csv`,
`series.csv`, `points/<PDF>.csv`, `<name>.xlsx`, `README.txt` and `tables_manifest.json`.

| Option | Meaning |
| --- | --- |
| `-o`, `--output OUT` | folder for the tables; it must lie outside the run folder |
| `--format csv`, `excel` or `both` | which tables to write (default `both`) |
| `--sheets figure` or `pdf` | workbook: one sheet of points per figure (default) or per PDF |
| `--name NAME` | file name of the workbook without `.xlsx` |
| `--pdf NAME` | convert only this PDF; can be repeated |
| `--csv-encoding utf-8-sig` or `utf-8` | the default `utf-8-sig` adds the byte-order mark that Excel needs for non-ASCII characters |
| `--overwrite` | replace the tables of an earlier conversion in `OUT` |

The converter needs Python 3.9 or later. The workbook needs the package `openpyxl`
(`pip install openpyxl`); without it, use `--format csv`.

A second script, `tools/verify_chromfig_tables.py RUN_DIR OUT_DIR`, rebuilds every expected value
from the run folder without using the converter and compares the tables and the workbook cell by
cell. It expects a conversion made without `--pdf`; `--xlsx-only` and `--no-xlsx` limit the check
to the workbook or to the CSV tables. It shows that the tables hold what the pipeline wrote; it
says nothing about whether those values are right. Details: [tools/README.md](../tools/README.md).
The workbooks in [results/](../results/README.md) were made with this converter.

## How it works

```mermaid
flowchart TD
    A["PDF file"] --> B["Read the page content: text, images and vector drawings"]
    B --> C["Locate the figures from their captions and render each one"]
    C --> D["Read the text in the figure: PDF text layer and OCR"]
    D --> E["Find panels, axis lines and ticks, match tick labels, read axis titles"]
    E --> F["Calibrate each axis: robust linear or log fit of tick positions"]
    F --> G["First classification, from axes and text"]
    G --> H{"Drawn as vector graphics?"}
    H -- "yes" --> I["Series from the vector paths of the PDF"]
    H -- "no, or nothing recovered" --> J["Series from the pixels: colour separation, curve tracing, markers"]
    I --> K["Pixels to data values, only through the axis calibration"]
    J --> K
    K --> L["Ink audit: compare the series with the ink of the figure, adding flags only"]
    L --> M["Final classification: chromatogram, critical diagram, other or uncertain"]
    M --> N["Flags, status and review recommendation"]
    N --> O["Crop, data CSV, metadata JSON and overlay"]
```

1. **Open the PDF** read-only, record its SHA-256, and read text lines, images and drawings
   (PyMuPDF).
2. **Locate the figures.** The search starts from caption lines ("Fig.", "Figure", "Scheme" and a
   number) and looks for the figure region that belongs to each. There is a limited fallback for
   figures without a caption. Pages without a usable text layer are read by OCR.
3. **Render each figure**: 600 DPI for vector figures; for raster figures the resolution of the
   embedded image, at least 300 and at most 800 DPI. A rendering above 64 megapixels is made at a
   lower resolution and flagged. Tilted raster figures are deskewed.
4. **Read the text in the figure** from the text layer of the PDF and by OCR of the rendering
   (Tesseract by default).
5. **Find the axes.** A long straight line becomes an axis when ticks, a corner or labels support
   it; axes that meet at a corner form a panel; tick labels are matched to ticks by position; axis
   titles are parsed into quantity, unit and multiplier. All figures take this route, vector
   figures included.
6. **Calibrate each axis** by a robust fit of tick positions against label values, linear or
   log10. A log axis with only one usable label can be calibrated from that label and the spacing
   of its unlabelled ticks; this is flagged (`log_calibration_single_label`).
7. **Classify a first time**, from axes and text. A panel of a kind that is not digitized is put
   out of scope here, before its series are traced.
8. **Extract the series.** For a figure stored as vector graphics, or as a mix of an image and
   vector paths that was not deskewed, when a check finds the panel suitable, the paths of the PDF
   are grouped by colour, width and dash into curves, markers and error bars. Otherwise, or when
   that recovers nothing, the series come from the pixels: colours are separated, markers are
   matched by shape and curves are traced. Gaps are never interpolated.
9. **Convert pixels to data** only through the axis calibration.
10. **Audit** the exported series against the ink of the figure. The audit only adds flags.
11. **Classify each panel finally** as `chromatogram`, `critical_diagram`, `other` or `uncertain`
    from evidence: the roles of the axis titles, the wording of the caption and of the sentences
    that cite the figure, and the shape of the series. Molar mass against elution alone is not
    enough for a critical diagram, because calibration curves have the same axes; without more
    evidence such a panel stays `uncertain`. "Critical diagram" is a term of usage for which no
    formal definition was found, so ChromFig uses a working definition. The definitions and their
    sources are in [docs/DEFINITIONS.md](DEFINITIONS.md).
12. **Decide flags, status and review**, then write the files.

The modules, in `src/chromfig/`:

| Module | What it does |
| --- | --- |
| `pdfio.py` | opens PDFs read-only; provenance, text lines, images, drawings |
| `figures.py` | captions, figure regions, rendering |
| `textread.py`, `ocr.py`, `ocr_rapid.py` | text in figures: one reader that uses Tesseract or RapidOCR |
| `textparse.py` | numbers of tick labels; quantity, unit and multiplier of axis titles |
| `axes.py`, `calibrate.py` | deskew, axis lines, ticks, panels, label matching; the axis fits |
| `vector_series.py`, `raster_series.py` | data series from PDF paths and from pixels |
| `classify.py` | the evidence rules for the class of a panel |
| `audit.py` | the ink audit |
| `pipeline.py` | runs one figure, one PDF and a whole run; pixel-to-data conversion; status rule |
| `export.py`, `overlay.py`, `review_page.py` | the output files, the overlays and `review.html` |
| `config.py`, `flags.py`, `models.py` | settings, the list of flags, the data classes |
| `cli.py` | the command line |
| `benchmark/` | synthetic reference PDFs, and scoring against known data and against the census |
| `vlm/` | the optional vision-model cross-check and the files of its cluster job |

Every stage is described in [docs/DESIGN.md](DESIGN.md). A detailed diagram of the workflow, with
the packages and default settings of each step, is in
[docs/images/workflow.png](images/workflow.png).

## Optional: cross-check by a vision model

`chromfig vlm` lets a vision-language model look a second time at the figures of a finished run. It
is separate from the pipeline: it is not part of `chromfig run`, it only adds flags, and it never
changes an exported value or fills a gap from the model's answer. The model runs on a Slurm cluster
that you choose. ChromFig itself submits no job and opens no network connection.

The stage prints this statement of limits with its results:

> This is a second reading by a vision-language model, not a verification. It does not check
> coordinates. In the pilot it missed 11 of 13 series that had been shifted onto a neighbouring
> curve and 6 of 8 curves that were only partly traced. A figure with no vision-model flag is not
> verified. Answers can differ between runs even at temperature 0.

**Status.** The stage was built after the freeze. On 2026-11-14 it was run once on the cluster, on
the 176 figures of the 17 development papers; the results are described in `docs/VALIDATION.md`
(section 12). Every number of that run is in-sample and rests on references that models made:

- As reader, the model agreed with the development census more often than the frozen pipeline did on
  axis titles, tick labels and scales, and most of all on the number of series per panel (256 against
  119 of 282 panels); on the number of panels per figure the two agreed about equally often.
- By the rule fixed before any answer of the run was seen, it did not reproduce the pilot's reader
  rates: two of four rates lie above the pilot's interval. The same requests as in the pilot gave an identical parsed answer
  for only 31 of the 176 figures, so the answers vary from run to run.
- On the 62 figures of six development papers that have a blind review, adding the stage's warnings
  to the pipeline's own flag raised the flagged seriously wrong figures from 30 to 32 of 33, and the
  flagged good-or-minor figures from 15 to 18 of 26.

No hold-out figure has been shown to the model. Expect many flags (on the development papers the
pipeline's flag or a warning of the stage was set on 141 of the 176 figures): they say where to
look, they are not findings that the pipeline is wrong, and their absence is not a pass.

**What it does.** A model (by default `Qwen/Qwen3.8-27B-FP8`, served by vLLM 0.19.1 on one GPU
inside the job) sees each figure in two roles. The *reader* sees only the crop and reports panels,
axis titles, scales, tick labels and data series. The *checker* sees the crop, the overlay and a
text summary of what was exported, and names missing series, exported things that are not data, bad
traces and label problems, with a verdict. `chromfig vlm apply` compares the reader's answer with
what the pipeline read and turns the differences and the checker's findings into flags (12 codes
that start with `vlm_`).

**The three steps:**

```
chromfig vlm bundle RUN_DIR -o BUNDLE_DIR --site SITE_FILE    # 1. pack crops, overlays and summaries
                                                              # 2. on the cluster: submit job/job.slurm
chromfig vlm apply RUN_DIR answers_<job id>.tar.gz            # 3. add the model's flags to the run
chromfig review RUN_DIR                                       #    write review.html with the cross-check
```

Step 2 is done by hand and is described in `job/README.md` inside the bundle (the same file as
[src/chromfig/vlm/job/README.md](../src/chromfig/vlm/job/README.md)): copy the bundle folder to the
cluster, submit `job/job.slurm`, submit it again until the job reports `all stages done`, and copy
the packed answers back. `chromfig vlm apply --dry-run` shows what would be flagged and writes
nothing. To take the stage out again:

```
chromfig vlm remove RUN_DIR
chromfig review RUN_DIR
```

`apply` adds one key, `vlm_cross_check`, to the metadata file of each figure it handles, and writes
`vlm_summary.csv`, `vlm_report.md`, `vlm/vlm_manifest.json` and one record per figure under
`<PDF name>/vlm/`. `remove` takes all of that out and checks that every metadata file gets back the
SHA-256 it had before; its exit status is 1 when a file could not be restored or read. `bundle` and
`apply` stop with exit status 2 and write nothing when a check of the whole set fails, for example
when the run changed after the bundle was made.

<details>
<summary>The site file (<code>--site</code>)</summary>

A plain list of `KEY=value` lines; blank lines and lines that start with `#` are ignored. An unknown
key, a key given twice or a missing required key is refused.
`src/chromfig/vlm/job/site.itiger.example` holds the values of the pilot cluster.

| Key | Default | Meaning |
| --- | --- | --- |
| `PARTITION` | required | Slurm partition with the GPU nodes |
| `GPU_REQUEST` | required | GPU request in `--gres` form, for example `gpu:rtx_6000:1` |
| `CPUS` | `8` | CPU cores of the job |
| `MEMORY` | `64G` | memory of the job |
| `TIME_LIMIT` | `01:30:00` | wall-clock limit of one job |
| `NICE` | `100` | Slurm nice value |
| `ROOT` | required | absolute path of the working folder on the cluster |
| `MODEL_ID` | `Qwen/Qwen3.8-27B-FP8` | model repository |
| `MODEL_REVISION` | required | exact revision of the model |
| `HF_HOME` | `<ROOT>/hf` | where the model snapshot is |
| `SHARDS` | `4` | parallel client processes, 1 to 99 |
| `SERVER_BASE_PYTHON` | required | a Python 3.10 or later that creates the vLLM environment |
| `CLIENT_PYTHON` | `/usr/bin/python3` | the Python that runs the client (3.9 or later) |

</details>

**What it needs and costs.** The stage ran on a Slurm cluster with one NVIDIA RTX 6000 Ada
Generation GPU (48 GB; 43,966 of 49,140 MiB were in use once the server was ready), so plan for a
GPU of that size. The model snapshot must be downloaded beforehand at a fixed revision, because the
job runs with the Hugging Face hub offline. The vLLM environment needs about 11 GB of node-local
disk and is built from a lock file, with internet access for pip on the node. `job/README.md` says
that later jobs on a node reuse it, but in the development run the second job, on the same node,
built it again: expect every job to build it (230 and 237 s in that run). In that run the 176
figures took 3400 s for the reader and 995 s for the checker, about 25 s of GPU time per figure for
both roles (the pilot: 3033 s and 980 s), and each job needed another 209 to 260 s until the server
was ready. The default time limit of a job is 1 h 30 min: the first job of that run was stopped by
it during the checker, and a second submission finished the work.

**What is sent where.** You copy the bundle to the cluster yourself. For each figure it holds the
crop, the overlay, smaller copies of both and a text summary of what was exported, and a manifest
with the name of the run folder, the PDF file names, figure labels, pages and captions. It holds no
PDF, no data CSV and no metadata file. Inside the job, the client talks only to the vLLM server
that the job starts on 127.0.0.1 of the compute node.

The rules and the flag codes are in `docs/DESIGN.md`, section "Optional vision-model cross-check".

## Reproducing the validation

The synthetic benchmark needs only the installed package and Tesseract:

```
chromfig benchmark -o bench_dev                        # development seed 20261108 (in-sample)
chromfig benchmark -o bench_new --seed 20261114        # new drawn data, same kinds of figure
chromfig benchmark --rescore bench_dev --report-dir bench_dev_rescored
```

Seed 20261113 stops with an error inside the generator; this known defect is described in
`docs/VALIDATION.md` (section 3).

The census of real papers:

```
chromfig census --split dev -o census_dev
chromfig census --split holdout -o census_holdout
chromfig census --split holdout_touched -o census_touched
```

**These three commands do not run from this repository as it is.** They need the census files
(`validation/gold/census_*.json`) and the split of the papers (`validation/gold/split.json`). Both
are kept in the development repository and are not included here, so the command stops with exit
status 2 and names the missing file. They also need the PDFs of the census papers, which are not
part of ChromFig. With the census files in `validation/gold` of a checkout installed with
`pip install -e .`, the PDFs are looked for in the folders that the environment variable
`CHROMFIG_PDF_DIRS` names (separated by `;` on Windows and `:` elsewhere). Set this variable:
without it ChromFig looks in folders named `data` and `Dataset Papers/Full-Set` beside the clone,
and in `Dataset Papers/Full-Set` three folder levels further up, which is the layout of the
development repository. A PDF that is not found is reported as not
found.

**The hold-out papers are for a final measurement only.** The frozen code was measured on them
once, with the two reader settings declared before the freeze. If you change the code or its
settings after looking at these papers or their results, a new number on them is no longer
out-of-sample; report it as in-sample. The test `tests/test_holdout_guard.py` fails when a file
under `src/` or `tests/` names a hold-out paper. It reads the names from the split file, so in this
repository, which does not hold that file, its checks are skipped.

**The records of the validation are not in this repository.** The development repository keeps
them in a folder `validation/`, and `docs/VALIDATION.md` cites them by path:

- `validation/freeze/`: the freeze record (`FREEZE.md`: the freeze, the measurement plan written
  before it, and the order of events), the hashes of the 26 frozen source files
  (`src_hashes.sha256`) and the software versions (`environment.txt`);
- `validation/gold/`: the census and the split of the papers;
- `validation/frozen_runs/`: copies of the reports and result tables of the frozen runs and of the
  two blind reviews;
- `validation/vlm_pilot/` and `validation/vlm_stage/`: the pilot and the development run of the
  vision-model stage.

On 2026-12-30 the source files of this repository were checked against that list of hashes: 24 of
the 26 frozen files are identical, and `cli.py` and `review_page.py`, which the vision-model stage
edits, differ.

The output folders of the frozen runs (crops, overlays, CSV files) were not archived. The values
that the three runs with the default reader exported are in the workbooks in
[results/](../results/README.md).

## Tests

```
pip install -e ".[test]"
python -m pytest
```

Run both from the root folder of the repository, with the pinned library versions. The suite has 2262
tests in 31 files. Tests that need something that is missing are skipped: RapidOCR, Git Bash (for
the tests of the cluster job script), the PDFs of real papers, the census and the split of the
papers (`validation/gold`, which is not part of this repository), and three regression tests that
need environment variables pointing to a frozen benchmark run and to the list of frozen hashes.

The tables converter has its own 64 tests, on a small hand-written run folder. They need
`openpyxl`:

```
python -m pytest tools
```

Results so far, all with Tesseract and without RapidOCR. The first four runs were made in the
development repository. There the suite has 2276 tests: `tests/test_figures.py` has 14 more, made
for PDFs of real papers that lie beside that checkout. The last run was made on a copy of this
repository:

| Run | Passed | Skipped | Failed |
| --- | --- | --- | --- |
| the frozen code, at the freeze (`validation/freeze/FREEZE.md`) | 2132 | 9 (RapidOCR) | 0 |
| with the vision-model stage, regression variables set (`docs/VALIDATION.md`, section 12) | 2255 | 21 (9 RapidOCR, 12 Git Bash) | 0 |
| the same code on 2026-11-20, pinned versions, started from Git Bash | 2264 | 12 (9 RapidOCR, 3 regression tests) | 0 |
| the same code on 2026-11-20, the second set of library versions named under [Installation](#installation) | 2257 | 12 | 7 |
| this repository on 2026-12-30, pinned versions, started from Git Bash | 2211 | 51 (27 census and split, 12 PDFs of real papers, 9 RapidOCR, 3 regression tests) | 0 |

The run of 2026-11-20 with the pinned versions took 19 minutes on one Windows 11 PC, and the run of
2026-12-30 took 14 minutes. The 7 failures
with the other library versions are 4 tests that check how the synthetic figures are drawn and 3
that check legend handling in raster figures; the same 7 tests pass with the pinned versions.

The tests show that the code does what it is meant to do. They do not show that the exported
values are right; that is what the validation is for.

## Project layout and documentation

```
README.md              the front page: the short version of this guide
pyproject.toml         package metadata, dependencies, the extras "rapid" and "test"
requirements.txt       pinned versions of the frozen measurements
src/chromfig/          the package
tests/                 the test suite
tools/                 chromfig_tables.py: tables and an Excel workbook from a run folder
results/               Excel workbooks: what the frozen pipeline exported for the 28 papers of
                       the validation
docs/                  this guide, DESIGN.md, DEFINITIONS.md, VALIDATION.md and the images
```

The records of the validation (the freeze record, the census, the reports of the frozen runs, the
pilot and the development run of the vision-model stage) are kept in the development repository, in
a folder `validation/` that is not part of this repository
([Reproducing the validation](#reproducing-the-validation)). The same holds for the design and plan
records of the vision-model stage (`docs/superpowers/`), which `docs/DESIGN.md` and
`docs/VALIDATION.md` name.

| Document | What it holds |
| --- | --- |
| [README.md](../README.md) | the front page |
| [docs/DESIGN.md](DESIGN.md) | the design rules, every stage in detail, the status and review rule, known limitations, the vision-model stage |
| [docs/DEFINITIONS.md](DEFINITIONS.md) | the definitions of chromatogram and critical diagram, their sources, and the rules that decide a class |
| [docs/VALIDATION.md](VALIDATION.md) | everything that was measured, how, and what was not measured |
| [results/README.md](../results/README.md) | the Excel workbooks of results: what they hold, how they were made and checked |
| [src/chromfig/vlm/job/README.md](../src/chromfig/vlm/job/README.md) | running the cluster job of the vision-model stage |
| [tools/README.md](../tools/README.md) | the tables converter |

Where a document and the frozen code differ, the code is right.

## External services and data

With its default settings the pipeline uses no external service. It makes no network access, uses
no cloud service and uploads no PDF, figure or result. Tesseract and the optional RapidOCR models
run locally on the CPU, and there are no usage costs. RapidOCR is held to the models that come
with its package: ChromFig stops it when it tries to download a file (setting
`rapid.allow_download`, off by default). PDFs are opened read-only, and ChromFig writes only into
the output folder you name.

The optional vision-model cross-check is the one part that involves another computer, and only
when you run it: you copy a bundle of figure crops, overlays, captions and summaries to a cluster
of your choice ([what is sent where](#optional-cross-check-by-a-vision-model)). No cloud service is
used. On the cluster, the model is downloaded once from Hugging Face, and the vLLM environment is
installed on the compute node with pip from the internet (in the development run, by every job);
neither step sends figure data.

## Author and license

ChromFig is written by Dillon Baker as part of the LCCC-LLM project. It is released under the MIT
License ([LICENSE](../LICENSE)). The figures and captions that the workbooks describe belong to the
papers they come from ([results/README.md](../results/README.md#what-is-not-here)).

When you report results made with ChromFig, give its version and git commit and the versions of
the libraries; `run_manifest.json` records the versions for every run.
