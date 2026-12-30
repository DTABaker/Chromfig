# ChromFig

ChromFig finds the figures in research-paper PDFs on polymer chromatography, reads their axes,
classifies each plot panel and digitizes the plotted data. Its two targets are **chromatograms**
(detector response against elution volume or time) and **critical diagrams** (molar mass against
elution volume or time for polymer standards, usually with one series or panel per chromatographic
condition). For each figure it writes a JSON metadata file and, as far as they could be made, the
figure crop, a CSV file of the digitized coordinates, and an overlay image that draws the result on
the figure, so that you can check it by eye.

The Python package and its command are both named `chromfig`.

> **Check every figure before you use its numbers.** ChromFig is a research prototype. Its only
> out-of-sample test covers seven papers. None of the 60 figures it found there reached the status
> `digitized`, and a blind review by AI models (no human reviewer) judged 43 of the 60 seriously
> wrong. Twelve of the defects they recorded were wrong numbers exported without any warning flag.
> Compare every figure whose values you use with its overlay image. The numbers are in
> [How reliable is it?](#how-reliable-is-it)

<!-- <img src="docs/images/example_overlay_two_panels.png" width="900" alt="Overlay of a synthetic two-panel figure: stacked chromatograms in panel A and a critical diagram with two series in panel B"> -->

*An overlay: the figure crop with the result drawn on top of it. This figure is synthetic (a case of
ChromFig's own benchmark, drawn from known data and embedded in the PDF as a 150 dpi JPEG image),
and much cleaner than most figures in papers. Status `partial`, review recommended. In panel A the
y axis has no numbers, so y is exported as a fraction of the plot height, and the stacked curves are
flagged as overlapping. In panel B, 5 of the 8 points of series s1 are marked as low confidence.
The [user guide](docs/GUIDE.md#example) explains the colours.*

## Results

[`results/`](results/README.md) holds what the frozen pipeline exported for the 28 papers of its
validation, as three Excel workbooks. Each has a sheet of notes, four index sheets (figures, panels,
axes, series) and one sheet of digitized points per figure that has data.

| Workbook | Papers | Figures found | Figures with data | Rows of points | The papers |
| --- | --- | --- | --- | --- | --- |
| `chromfig_dev_17_papers.xlsx` | 17 | 176 | 145 | 345,985 | used during development (in-sample) |
| `chromfig_holdout_7_papers.xlsx` | 7 | 60 | 47 | 65,673 | hold-out, not opened during development (out-of-sample, with the limits below) |
| `chromfig_holdout_touched_4_papers.xlsx` | 4 | 44 | 36 | 100,032 | meant for the hold-out but used during development (never out-of-sample) |

**These values are unchecked estimates, and many of them are wrong.** They are the output of the
pipeline exactly as it was exported, including the figures that the blind reviews judged seriously
wrong. Every value is a digitized estimate of a coordinate drawn in a published figure, not the
original measurement. Read [results/README.md](results/README.md) before you use a number.

## How reliable is it?

All numbers are for the frozen pipeline with the default OCR reader (Tesseract).
[docs/VALIDATION.md](docs/VALIDATION.md) gives the full account, and the
[user guide](docs/GUIDE.md#how-reliable-is-it) a longer summary.

The code and its settings were *frozen* on 2026-11-13 and then run on seven *hold-out* papers that
had not been opened during development, once with each of the two OCR reader settings declared
before the freeze: results on them are *out-of-sample*. Results on the 17 development papers are
*in-sample*. The rules were written and repaired while looking at those
papers, so in-sample results are optimistic.

Results on the seven hold-out papers:

| Question | Result |
| --- | --- |
| Were the figures found? | All 57 census figures were located. The pipeline exported 60 figures; 3 of them match no census figure |
| Status of the 60 exported figures | 0 `digitized`, 47 `partial`, 9 `unsupported`, 4 `failed` |
| Verdicts of the blind review | 43 of 60 (72 %) seriously wrong. 11 (18 %) good or with minor defects. The other 6 were correctly rejected |
| Wrong numbers without a warning | 12 of the 231 recorded defects were critical: wrong numbers exported with no flag that warns of them |
| Does the review flag catch the bad figures? | It is set on 40 of the 43 seriously wrong figures, but also on 7 of the 11 good-or-minor ones |
| Number of series per panel against the census | agrees on 41 of the 99 panels scored for it (41 %) |
| Tick labels recovered | 1091 of 1242 (88 %) |
| Coordinates in the reviewers' spot checks | The reviewers read values off the printed axes and compared them with the exported ones: 153 checks, 150 of them scored. Median error 0.155 % of the axis span; 139 within 1 %, 9 over 2 % (the largest 228 %, where an exponent was exported as the molar mass). Left out of the 150: two incomplete checks, and a negative molar mass that was exported where the reviewer read 20000 |

Two limits apply to all of this:

- **There is no ground truth for real papers.** The references are a *census* (a visual reading of
  every figure by an AI model, partly cross-checked by other models) and a *blind review* by AI
  models. Each figure was judged by one reviewer, and the verdicts were not cross-checked. The
  report names no check of the figures by a person, and no value was compared with the experimental
  data behind a figure. Only the synthetic benchmark has known answers.
- **The out-of-sample test is small.** It is seven papers, measured once. No uncertainty interval was
  computed, and the independent unit is the paper, not the figure. The set is also not fully
  independent: the text of two of the seven papers was read as a wording source for the
  classification definitions, and the list of known difficulties in `docs/DESIGN.md` was compiled
  from the census of all 28 papers.

What this means in practice:

- **Separating and following the data series is the weak part.** Most serious errors are structural:
  a series is lost, a trace jumps to a neighbouring curve, text or legend marks are exported as
  data, or an axis is misread.
- Where a series is confirmed on the overlay to follow one curve, on an axis whose tick values match
  the printed labels, the spot-checked positions were close to the printed axes. These spot checks
  were chosen by the reviewers, mostly on series that had been found; they say nothing about lost
  or false series.
- The absence of the review flag is not a pass, and neither is the status `digitized`.

## Installation

You need **Python** and **Tesseract OCR** with its English language data. ChromFig itself needs
Python 3.10 or later; the pinned library versions in `requirements.txt` need Python 3.12 or later.
The frozen measurements were made with Python 3.14.2 on Windows; other Python versions and
operating systems were not measured. Tesseract is a separate program
(<https://github.com/tesseract-ocr/tesseract>), not a Python package; `tesseract --version` shows
whether it is on your `PATH`.

Install into a virtual environment, from the root folder of a clone of this repository:

```
pip install -r requirements.txt
pip install -e .
chromfig --version
```

The last command prints `chromfig 0.1.0`. `requirements.txt` pins the library versions of the frozen
measurements. Use them when numbers must be reproducible: other versions can change the results.
The [user guide](docs/GUIDE.md#installation) has the details, including how ChromFig finds
Tesseract and the optional second OCR engine.

## Quick start

One PDF, or a folder of PDFs, four at a time:

```
chromfig run "paper.pdf" -o out
chromfig run papers/ -o out --workers 4
```

Then open `out/review.html` in a browser and compare the overlay of every figure you intend to use
with the figure itself.

No PDF at hand? The benchmark makes its own. This generates eight synthetic PDFs with known data,
runs the pipeline on them and scores the result:

```
chromfig benchmark -o bench_smoke --subset smoke
chromfig run bench_smoke/reference/pdfs -o demo
```

To collect a finished run into CSV tables and an Excel workbook like those in `results/`:

```
pip install openpyxl
python tools/chromfig_tables.py out
```

## How it works

ChromFig works by rules: it analyses the drawings of the PDF and the rendered figure. The only
trained models in the pipeline are those of the OCR engine. It runs on your own computer, on the
CPU.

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

A [detailed diagram](docs/images/workflow.png) shows the packages and default settings of each
step, the [user guide](docs/GUIDE.md#what-the-numbers-are) gives the rules that every exported value
follows, and [docs/DESIGN.md](docs/DESIGN.md) describes every stage.

## What is in this repository

| Path | What it holds |
| --- | --- |
| [`src/chromfig/`](src/chromfig) | the Python package and its command `chromfig`. `src/chromfig/vlm/` is the optional cross-check by a vision model, added after the freeze |
| [`results/`](results/README.md) | the three Excel workbooks of results, and a description of them |
| [`tools/`](tools/README.md) | `chromfig_tables.py`, which turns the output folder of a run into CSV tables and an Excel workbook |
| [`tests/`](tests) | the test suite |
| [`docs/GUIDE.md`](docs/GUIDE.md) | the user guide: every command and option, the files a run writes, how to review a run, the tables converter, the optional vision-model cross-check, the tests |
| [`docs/VALIDATION.md`](docs/VALIDATION.md) | everything that was measured, how, and what was not measured |
| [`docs/DESIGN.md`](docs/DESIGN.md) | the design rules, every stage in detail, the status and review rule, known limitations |
| [`docs/DEFINITIONS.md`](docs/DEFINITIONS.md) | the definitions of chromatogram and critical diagram, their sources, and the rules that decide a class |

The records behind the validation (the freeze record, the census, the reports of the frozen runs)
are kept in the development repository and are not part of this one. The PDFs of the papers are not
part of it either.

## External services and data

With its default settings the pipeline uses no external service. It makes no network access, uses
no cloud service and uploads no PDF, figure or result. Tesseract runs locally on the CPU. PDFs are
opened read-only, and ChromFig writes only into the output folder you name. The optional
vision-model cross-check is the one part that involves another computer, and only when you run it
([user guide](docs/GUIDE.md#optional-cross-check-by-a-vision-model)).

## Author and license

ChromFig is written by Dillon Baker as part of the LCCC-LLM project. It is released under the MIT
License ([LICENSE](LICENSE)). The figures and captions that the workbooks describe belong to the
papers they come from ([results/README.md](results/README.md#what-is-not-here)).

When you report results made with ChromFig, give its version and the versions of the libraries;
`run_manifest.json` records them for every run.
