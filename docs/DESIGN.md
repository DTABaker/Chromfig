# chromfig design specification

> **Note for this repository.** This document was written in the development repository of
> ChromFig and is reproduced unchanged below this note. The paths `validation/...` and
> `docs/superpowers/...` that it cites name records that are kept there and are not part of this
> repository; [GUIDE.md](GUIDE.md#reproducing-the-validation) says what they are. Where the text
> says "the README", it means the user guide, [GUIDE.md](GUIDE.md).

This document describes the deterministic pipeline as frozen on 2026-11-13 (git commit
`1b826d8`, `validation/freeze/FREEZE.md`). Where this document and the frozen code differ, the
code is right and this document is wrong. Read `src/chromfig/models.py` and
`src/chromfig/flags.py` with it. `docs/DEFINITIONS.md` holds the classification rules.

The optional vision-model cross-check (`chromfig vlm`, `src/chromfig/vlm/`) was added after the
freeze. It is not part of the frozen pipeline; the last section, "Optional vision-model
cross-check (added after the freeze)", describes it as built. Everything before that section
describes the frozen code only.

This document gives no measured accuracy of the frozen pipeline. The measurement plan is in
`validation/freeze/FREEZE.md`; the results are reported separately. The few numbers quoted
here are thresholds from the code, or measurements made during development; each one says
which papers it rests on and whether they were used during development (in-sample).

## Goal

Recover numerical coordinates drawn in published figures, as accurately and as
reproducibly as possible. Output is a set of **digitized estimates of what is
drawn**. A published curve need not reveal the original measurements or their
sampling interval. Nothing in the pipeline may present an estimate as original
data, and it must never invent a value: when something cannot be recovered, it
flags it and leaves the value out.

## Non-negotiable rules

1. **No invented values.** No interpolation across gaps and no guessed axes. An
   unreadable axis is flagged, and the figure is `partial` or `failed`.
2. **Local only.** No network calls and no uploads at runtime. OCR runs locally: the
   Tesseract binary, or (optional) RapidOCR with the models bundled in its wheel, which
   refuses to download anything.
3. **Sources are read-only.** PDFs are opened read-only. Write only inside the
   output directory given by the caller.
4. **Deterministic.** Same input, same output. Any randomness uses an explicit
   seed from the config. Lists are sorted before output. Files that describe results are
   byte-identical between runs on the same input; clock times and durations appear only
   under the `run` key of `run_manifest.json`.
5. **Traceable.** Each number can be traced to figure pixels, calibration ticks,
   PDF, page and software version.
6. **Single conversion path.** Pixel-to-data conversion happens only through
   `AxisCalibration` (in `pipeline.apply_calibration`). Extractors return pixels.
7. **Configurable.** Every threshold lives in a dataclass config in the module
   that uses it, and is preferably relative to measured quantities (stroke width,
   text height, axis length), not a magic pixel count. A few pipeline constants are
   module constants instead (`pipeline._BEYOND_TOL_PX`, `_FAR_BEYOND_FRACTION`,
   `_STICK_COLOUR_TOL`); they are not in the configuration hash.
8. **Paths are hostile.** File names contain spaces and square brackets, e.g.
   `[319] c5py00278h.pdf`. Never pass them through `glob` patterns unescaped.
9. Library code logs with `logging` and does not print. Use `import pymupdf`
   (`import fitz` is deprecated in the installed version).
10. Dependencies: pymupdf, numpy, scipy, pillow, matplotlib (matplotlib only in overlay and
    benchmark code, always the Agg backend). Optional group `rapid`: rapidocr 3.10.0 and
    onnxruntime 1.31.1, pinned. Tests also use pytest.
11. **Multipliers are never applied.** A scale factor printed on an axis is recorded, with
    what it means, and the values stay on the scale of the printed tick labels.

## Architecture

```
PDF
 |-- pdfio.py        open, provenance (SHA-256), text lines, images, drawings, MuPDF health
 |-- figures.py      captions, figure regions, citing sentences, render_figure(); StageConfig
 |-- ocr.py          Tesseract wrapper (multi-pass, targeted, rotated text)
 |-- ocr_rapid.py    RapidOCR adapter (optional dependency), box tightening, combined merge rule
 |-- textread.py     one reader for the pipeline; routes each read to the configured engine
 |-- textparse.py    tick-label numbers, axis-title quantity/unit/multiplier
 |-- axes.py         deskew, axis lines, ticks, panels, tick-label matching, titles, shared calibrations
 |-- calibrate.py    robust linear/log fit, log-lattice logic
 |-- raster_series.py   colour separation, masks, curve tracing, markers, error bars, legends
 |-- vector_series.py   PDF path grouping into curves, markers, error bars, legends
 |-- classify.py     evidence rules -> chromatogram | critical_diagram | other | uncertain
 |-- audit.py        independent ink audit of the exported series (warning layer)
 |-- pipeline.py     orchestrates one figure, one PDF and a run; apply_calibration(); status rule
 |-- export.py       CSV per figure, JSON metadata, summary, failures, manifest, report
 |-- overlay.py      overlays of recovered coordinates on the source figure
 |-- review_page.py  review.html, one offline page for checking a finished run
 |-- config.py       PipelineConfig: every module's config, overrides, stable hash
 |-- cli.py          chromfig run | review | benchmark | census
 `-- benchmark/      generate.py (reference plots with known data), evaluate.py (scoring),
                     census_classify.py (classifier on census inputs)
```

One axis-reading route serves all figures. Vector figures are rendered at high
resolution and go through the same axis analysis. Only series extraction differs
between vector and raster sources. This is deliberate: many vector figures in the
corpus carry no text layer (glyphs are drawn as outlines), so OCR on a rendering
is needed anyway, and 600 DPI tick positions are accurate to about 0.06 pt.

### Function contracts

```python
# pdfio.py
def open_pdf(path) -> pymupdf.Document                       # read-only
def pdf_provenance(path) -> dict                             # sha256, size, page_count, metadata, mupdf
def page_text_lines(page, ocr=None, cfg=None) -> list[TextLine]  # OCR fallback when no text layer

# figures.py
@dataclass class FigureConfig: ...                           # holds pdfio and stage (StageConfig)
def locate_figures_report(doc, pdf_path, cfg, ocr=None) -> LocateReport  # candidates, unplaced items, pdf health
def render_figure(doc, cand, cfg) -> FigureRaster
def pdf_tokens_for_figure(doc, cand, raster, cfg) -> list[TextToken]

# textread.py (every caller uses this interface and never branches on the engine)
def require_engine(name, ocr_cfg=None) -> None               # raises OcrEngineUnavailable
def make_reader(cfg: PipelineConfig) -> EngineReader | None   # None when use_ocr is false; raises OcrEngineUnavailable
class EngineReader:
    name: str; cfg: OcrConfig; available: bool; failures: int; title_psm_matters: bool
    title_reads: dict[str, int]                              # tesseract | rapid | none, per title read; not exported
    def versions(self) -> dict[str, str | None]               # ocr_engine, tesseract, rapidocr, onnxruntime
    def figure_tokens(self, rgb) -> list[TextToken]
    def title_words(self, image, psm=7, scale=None, rotate=0, min_conf=0) -> list[TextToken]
    def words(self, image, psm=11, scale=None, whitelist=None, rotate=0, min_conf=0) -> list[TextToken]
    def read_line(self, image, whitelist=None, psm=7, scale=None, rotate=0) -> tuple[str, float]
    def targeted_number(self, image, rotate=0) -> tuple[str, float]

# textparse.py
def parse_tick_label(raw) -> ParsedNumber | None             # .value, .alternatives, .form
def parse_axis_title(raw) -> ParsedTitle                     # .quantity, .unit, .multiplier, .is_log
def parse_axis_end_multiplier(raw) -> ParsedMultiplier | None

# calibrate.py
def fit_axis(ticks, axis_length_px, cfg, title_is_log=False) -> tuple[AxisCalibration | None, list[QualityFlag]]

# axes.py
def deskew(raster, cfg) -> FigureRaster                      # records deskew_deg
def detect_panels(raster, tokens, cfg, ocr=None) -> list[Panel]   # empty: no plot axes found

# raster_series.py / vector_series.py
def extract_raster_series(raster, panel, tokens, cfg, exclude) -> list[Series]
def collect_vector_paths(page, cand, raster, cfg) -> list[VectorPath]
def extract_vector_series(paths, raster, panel, cfg, tokens, exclude) -> list[Series]

# classify.py
def classify_figure(panels, cand, cfg) -> Classification

# audit.py
def audit_panel(rgb, panel, tokens=(), cfg=None, exclude=()) -> PanelAudit   # never modifies the panel
def attach_audit(panel, audit) -> None                       # only appends flags

# pipeline.py
def apply_calibration(series, panel) -> None
def panel_outcome(panel, text_available=True, stage=None) -> PanelOutcome
def process_figure(doc, cand, cfg, ocr) -> FigureResult       # never raises
def process_pdf(pdf_path, out_dir, cfg, *, pages=None, figure=None) -> list[FigureResult]
def process_paths(paths, out_dir, cfg, *, workers=1, pages=None, figure=None, isolate=False) -> dict[str, list[FigureResult]]

# export.py
def write_figure_outputs(result, raster, out_dir, provenance, cfg, *, stem=None, software=None) -> None
def write_run_outputs(results_by_pdf, out_dir, cfg, *, pdf_records=None, software=None, run_info=None, binary_paths=None) -> None

# review_page.py
def write_review_page(run_dir, output=None) -> Path
```

Each module defines its own config dataclass. `config.py` assembles them into
`PipelineConfig`. Overrides come from a nested dict or a JSON file
(`{"axes": {"calib": {"min_ticks": 3}}}`); an unknown key or a value of the wrong type raises
`ConfigError`. `PipelineConfig.stable_hash()` is the SHA-256 of every setting except the
Tesseract path (`ocr.cmd`); it is written as `config_hash` into every metadata file and the
manifest.

## Command line

`chromfig --version` prints the version. Progress goes to stderr through `logging`. The exit
status is 0 when the run finished, even if some figures failed (they are listed in
`failures.csv`), and 2 for bad arguments, missing inputs, an OCR engine that cannot run, and a
`--pages` or `--figure` selection that matched no figure.

### `chromfig run PATHS... -o OUT`

Digitizes the figures of PDF files, or of the PDFs directly inside the given folders.

| Option | Meaning |
| --- | --- |
| `PATHS` | PDF files or folders holding PDFs (direct children only, sorted by name; duplicates removed). A path that does not exist stops the run with exit status 2. |
| `-o`, `--output` | Output folder (required). Created if missing. An existing file, or a folder that cannot be created, is a usage error (exit 2). |
| `--pages` | Pages to process, 1-based, for example `3,5-7`. |
| `--figure` | Only this figure, for example `Fig.6`, `figure 6`, `Scheme 2`, `S3`, `6`, or a figure key. A bare number also matches lettered numbers (`6` matches `6a`). |
| `--workers N` | Number of worker processes, one PDF per worker at a time (default 1). Must be at least 1. |
| `--in-process` | With `--workers 1`: run in the calling process, without time limits and without protection against a crashing figure (for debugging). With more than one worker it has no effect. |
| `--config FILE` | JSON file of configuration overrides. |
| `--tesseract PATH` | The Tesseract executable. Only this one is used; with OCR on, the run stops (exit 2) before any work if it cannot run. With `--no-ocr` it is not checked. |
| `--no-ocr` | Read only text embedded in the PDF. |
| `--ocr-engine` | `tesseract` (default), `rapid`, `combined` or `tesseract_rapid_titles` (see "Text readers"). Overrides the configuration file. |
| `--no-audit` | Skip the ink audit (on by default). |
| `--no-review-page` | Do not write `review.html`. |

Checks before any work and before any output folder is created: the configuration, the OCR
engine (RapidOCR importable when needed) and an explicitly named Tesseract (`--tesseract`,
`ocr.cmd` or the `TESSERACT_CMD` environment variable). When `TESSERACT_CMD` is set and
neither `--tesseract` nor `ocr.cmd` is, only that binary is used; there is no fallback to a
Tesseract on PATH. When no explicit binary is named, Tesseract is searched on PATH and in the
usual install folders; a Tesseract that is merely not found is not an error, and each figure is
flagged `ocr_unavailable` instead.

A selection (`--pages`, `--figure`) that matches no figure in any PDF gives exit status 2. A run
without a selection that finds no figure exits 0 with the warning "no figure was found in N
PDF(s); nothing was digitized". No PDF found in the given paths gives exit 2.

After the run, `review.html` is written unless `--no-review-page` is given. A failure to write
it is a warning and does not change the exit status.

### `chromfig review RUN_DIR [-o FILE]`

Writes the review page of a finished run, by default `RUN_DIR/review.html`, and prints its
path. It reads only the run's files and never re-runs anything.

### `chromfig benchmark`

| Option | Meaning |
| --- | --- |
| `-o`, `--output` | Folder of a new benchmark run (required unless `--rescore`). |
| `--subset smoke` | A small subset of the cases. |
| `--seed N` | Seed of the reference data (default 20261108). |
| `--workers N` | Worker processes (default 1). |
| `--ocr-engine` | As for `run`. |
| `--rescore RUN_DIR` | Score the saved outputs of an earlier benchmark folder again; runs nothing. Needs `RUN_DIR/pipeline` and `RUN_DIR/reference/truth`. |
| `--report-dir OUT` | With `--rescore` only: folder for the new reports; must differ from `RUN_DIR`. |

`-o`, `--subset`, `--seed`, `--workers` and `--ocr-engine` cannot be combined with `--rescore`.
With `--workers 1` the benchmark runs the pipeline in the calling process (no time limits).

### `chromfig census --split S`

| Option | Meaning |
| --- | --- |
| `--split` | Required: `dev`, `holdout` or `holdout_touched` (`benchmark.evaluate.CENSUS_SPLITS`); passed on unchanged. |
| `-o`, `--output` | Folder of a new census run (required unless `--rescore`). |
| `--workers N` | Worker processes (default 1). |
| `--ocr-engine` | As for `run`. |
| `--rescore RUN_DIR` | Score the saved outputs of an earlier census folder again; runs nothing. Needs `RUN_DIR/pipeline`. |
| `--report-dir OUT` | With `--rescore` only; must differ from `RUN_DIR`. |

The census needs `validation/gold/split.json` of a source checkout installed in editable mode;
without it the command stops with exit 2 and says what is missing. A new run warns when no
folder of census PDFs is found and names `CHROMFIG_PDF_DIRS`. A new run writes
`census_run.json` (`split`, `chromfig_version`) into its folder before anything runs. A rescore
refuses (exit 2) a run whose record names another split, names no known split, or cannot be
read; a run without the record is scored after a warning that its split could not be checked.

## Processing stages

### One run (`pipeline.process_paths`)

1. Check the OCR engine and an explicit Tesseract path (`require_engine`), when OCR is on.
2. Collect the PDFs. Each gets an output folder named after its file stem (characters invalid
   in file names replaced by `_`; spaces and brackets kept); stems that collide get a short hash
   of the path.
3. Process the PDFs, either in this process (library default for `workers=1`, or
   `chromfig run --in-process`), or in worker processes started with `spawn` (`workers > 1`,
   or `isolate=True`; `chromfig run` without `--in-process` always does this, even for one
   worker). Worker processes run under a watchdog: a worker that makes no progress on one figure
   for `figures.stage.figure_timeout_s` (300 s), or outside a figure (locating the figures of a
   PDF, between figures) for `figures.stage.locate_timeout_s` (600 s), is killed. What is
   recorded depends on where it stopped (`pipeline._Pool._give_up_on`):
   - on a figure: that figure gets a failed result with the flag `processing_timed_out`
     (metadata only), and a new worker finishes the rest of the PDF;
   - while locating, before the figures of the PDF were known: the whole PDF gets one failed
     result (`figure_key` `document`, `failures.csv` kind `document`, no flag code), and nothing
     of that PDF is digitized;
   - between figures: no figure is marked; a new worker finishes the rest of the PDF.
   A worker that dies is handled the same way, with `processing_aborted` for a figure in
   progress. A limit of 0 disables it. Time limits never change a digitized value; they only
   decide whether a stuck figure or PDF is given up. In-process runs have no time limit and no
   crash protection. `run_manifest.json` records which applied (`run.isolated`).
4. Write the run-level outputs (`write_run_outputs`).

### One PDF (`pipeline._run_pdf`)

1. Provenance (SHA-256, size, page count, PDF metadata, MuPDF messages), open read-only, build
   the reader (`make_reader`).
2. Figure location (`figures.locate_figures_report`): candidates, plus what could not be placed
   (orphan captions, rejected plot-sized regions) and the PDF's health (MuPDF repair, content
   loading messages).
3. Select by `--pages` and `--figure`.
4. Each selected figure: digitize, then write its outputs. A failure while writing makes the
   figure `failed` with "exception while writing outputs".

### One figure (`pipeline._run_stages`), in order

1. Render (`render_figure`). A caption naming a scheme makes the figure `unsupported` here.
2. Deskew raster figures (`axes.deskew`); vector figures are not deskewed.
3. A quick test for axis structure (`has_axis_structure`); without it the figure is
   `unsupported` with `no_axes_detected`.
4. Text: tokens from the PDF text layer of the figure, plus whole-figure OCR tokens when a
   reader is available. Without a usable reader the figure gets `ocr_disabled` (OCR switched
   off) or `ocr_unavailable` (OCR on, engine not found).
5. Panels, axes, ticks, tick labels, titles and calibrations (`axes.detect_panels`). No panel:
   `unsupported` with `no_axes_detected` and `plot_axes_unresolved` (lines that could be axes
   were seen).
6. First classification, from axes and text alone.
7. Per panel that is not already out of scope: series extraction (vector route when the figure
   is vector or mixed and was not deskewed and the route judges the panel suitable; otherwise, or
   when the vector route finds nothing, the raster route), `apply_calibration`, removal of drawn
   shapes, then the ink audit (unless `run_audit` is false). An exception in series extraction or
   in the audit stops only that panel (no series, or `audit_failed`).
8. Final classification of panels and figure.
9. Plot-type gates: perspective drawings, stick spectra, sibling conflicts.
10. Status and review fields (`_set_status`), then `ocr_reads_failed` when OCR reads of the
    figure timed out or failed, and the review fields again.

An exception anywhere makes the figure `failed` with the exception in the status reason;
nothing of a failed figure is exported.

## Text readers (textread.py, ocr.py, ocr_rapid.py)

`PipelineConfig.ocr_engine` (`--ocr-engine` on `run`, `benchmark` and `census`) is one of four
readers. `textread.ENGINE_ROUTES` is the routing table, also written into each figure's metadata
(`ocr.routes`):

| read | used for | `tesseract` (default) | `rapid` | `combined` | `tesseract_rapid_titles` |
| --- | --- | --- | --- | --- | --- |
| `figure_tokens` | whole-figure tokens: tick labels, titles, legend and in-plot text, text masks | Tesseract | RapidOCR | both, merged by `CombinedReader.merge` | Tesseract |
| `title_words` | axis-title strips, upright and rotated | Tesseract | RapidOCR | RapidOCR | RapidOCR; Tesseract when RapidOCR reads nothing (`rapid_else_tesseract`) |
| `words` | page text on scanned pages, for figure location | Tesseract | RapidOCR | Tesseract | Tesseract |
| `read_line` | quick whitelisted re-read of one tick label | Tesseract | RapidOCR | Tesseract | Tesseract |
| `targeted_number` | full number re-read with raised-exponent geometry | Tesseract | Tesseract (*) | Tesseract | Tesseract |

(*) Under `rapid`, `targeted_number` uses Tesseract when it is installed; without Tesseract it
falls back to a RapidOCR line read parsed as a number, without exponent geometry, and logs a
warning once.

`tesseract_rapid_titles`: Tesseract for every read except the axis-title reads, which RapidOCR
makes first. When RapidOCR returns no word that contains a letter, a digit or `%`, Tesseract
reads the same strip with the same arguments, exactly as the default reader does. A RapidOCR
error is counted as a failed read and is not replaced. Each reader has the property
`title_psm_matters`, true only when Tesseract reads the titles; axes then tries all of
`title_ocr_psms` (7, 6, 11) per strip and scale, and otherwise only the first (psm 7). So under
`tesseract_rapid_titles` the fallback does not recover a title that the default reader finds
only with psm 6 or 11. Under `rapid` and `combined` one read per strip and scale is made, which
spares the per-figure title budget (`title_max_ocr_per_figure`, 40).

Missing engines: when an engine other than `tesseract` is asked for and `rapidocr` or
`onnxruntime` cannot be imported, `require_engine` raises `OcrEngineUnavailable`. The CLI stops
with exit 2 and the install hint (`pip install "chromfig[rapid]"`); `process_paths`,
`run_benchmark` and `run_census` stop before any work. There is no silent fallback. A RapidOCR
read that raises counts as a failed read (`ocr_reads_failed`) and returns nothing.

`--no-ocr`: no reader is built; every figure carries `ocr_disabled` (info), which is not a
review reason. With OCR on and no usable engine, `ocr_unavailable` (error) stands, and it is a
review reason when something was exported.

Tesseract: called by `subprocess` with TSV output (pytesseract is not used). Whole-figure sparse
OCR (`--psm 11`, upscaled), then targeted re-reads of tick-label strips with a digit
whitelist; rotated passes for y titles; results cached by image content for the life of the
`OcrEngine` (a new reader is built for each PDF, `pipeline._run_pdf`); temporary files in a
private folder. On Windows, Tesseract children run in a job object, so they do not outlive a
killed worker; leftover `chromfig_ocr_*` temp folders older than the larger of 1 hour and 10
Tesseract call limits (`ocr.timeout_s`, 60 s by default, so 1 hour) are removed when the first
`OcrEngine` of a process starts.

RapidOCR: CPU, the PP-OCR models bundled in the wheel, downloads refused. Its detector expands
each text box (`unclip_ratio` 1.6), giving boxes about twice the ink height. Token boxes mask ink
before series extraction, so `ocr_rapid.tighten_box` shrinks every RapidOCR box to the ink
inside it before the token leaves the adapter: ink is measured against the median of the box
border, only components that reach the central band across the line count, a component spanning
the whole box across the line is ignored when glyphs remain, a 1 px margin is added, and a box is
never grown.

Confidence: RapidOCR scores are mapped to 0-100 like Tesseract's but are calibrated
differently. The thresholds that compare a token or read confidence were tuned on Tesseract and
were not retuned: axes `text_height_min_conf` 75, `targeted_low_conf` 60,
`targeted_quick_accept_conf` 85, `targeted_override_margin` 15, `title_min_word_conf` 30,
`title_min_line_conf` 45, `title_strong_conf` 75, `title_single_letter_min_conf` 70,
`title_accept_conf` 85, `title_edge_word_conf` 70; calibrate `low_label_conf` 60; classify
`min_title_conf` 60; raster_series `token_min_conf` 40, `token_word_conf` 85, `legend_min_conf`
30, `legend_real_conf` 60; vector_series `label_min_conf` 50; pdfio `ocr_min_conf` 25; audit
`token_min_conf` 80 and `token_two_char_conf` 90.

Why the routes look like this. An engine-level comparison before the freeze, on the 17
development census papers (171 figure crops, of which 159 have census labels and were scored;
in-sample; `ocr_test/rapid/rapid_report.json` in the development scratch folder), measured
agreement with the census, which is a model's visual reading and not ground truth. Axis titles
whose text matched the census title exactly (whitespace and `_ ^ {}` markup removed): Tesseract
401 of 554, RapidOCR 472 of 554 (the report's checker reproduced 402 for Tesseract). Census tick
values found among a figure's numeric OCR tokens (position not used): Tesseract 2229 of 2373,
RapidOCR 2305, the combined reader 2326 of 2373. This compares OCR tokens, not end-to-end
results, and was measured on the code of that time, not on the frozen pipeline. RapidOCR alone
loses lone '1' tick labels; the minus sign of small negative exponents is fragile in both
engines, and the exponent geometry exists only on the Tesseract path. Tesseract stays the
default.

Provenance: `software` in every metadata file and in `run_manifest.json` records `ocr_engine`,
`tesseract`, `rapidocr` and `onnxruntime` (null when unused or missing); the engine and its
settings enter the configuration hash; `ocr_binary_paths.tesseract_path` records the binary
used. `EngineReader.title_reads` (which engine supplied each title) is not written to the
outputs.

## Figure location (figures.py, pdfio.py)

Caption-driven, with a fallback for uncaptioned figures.

1. Text lines of each page. Pages with no usable text layer get full-page OCR (flag
   `page_ocr_used`); OCR words keep their spaces.
2. Caption lines match `Fig.`, `Figure`, `FIG.`, `FIGURE`, `Scheme` plus a number, at the start of
   a block or line. In-text mentions ("Fig. 3 shows...") are rejected, and "Figs 3" or
   "Figures 3" at a line start is not read as the caption of figure S3.
3. Region: body text, page furniture and captions are masked on a low-resolution render
   (`layout_dpi` 100). From the caption, search upward until body text or the page top, within the
   caption's column; extend horizontally to connected ink; if there is no ink above, search below.
   Side-by-side panels of one captioned figure are joined when the panel lies mostly under the
   caption's span and the gutter is at most half the width of the narrower of the two
   (`side_panel_gap_fraction` 0.5). When the caption names several panels and a plot-sized graphic on the page is in no
   figure, the figure gets `possible_missing_panel`.
4. Orphan captions (no figure region on their own page): one in the upper half of its page looks
   at the previous page first, one in the lower half at the next page first. It may claim a region
   of at least `cross_page_min_page_fraction` (0.35) of that page's area: an accepted uncaptioned
   region, or, failing that, a plot-sized region that was rejected only for having few vector
   paths. Every figure paired across pages this way gets `caption_match_uncertain` ("The caption
   is on a different page from the figure", `figures._pair_across_pages`). Captions that find
   nothing are unplaced items (`orphan_caption`).
5. Uncaptioned vector plots with many tick marks are returned as unnumbered figures
   (`p006_unnumbered01`). Image rects smaller than 30 pt (or 30 stored pixels) on a side are
   inline symbols and never figures.
6. `storage` comes from coverage by embedded images and the count of vector paths: one of
   `raster_embedded`, `vector`, `mixed`, `scanned_page`, `unknown`.
7. `render_figure`: the native DPI of the dominant embedded image, with a floor of 300 DPI; 600
   DPI for vector figures; never above 800 DPI; and never above 64 Mpx, in which case the DPI is
   lowered and the figure gets `render_resolution_reduced`. Rendering uses `annots=False`, so
   reader annotations do not enter the figure.
8. `mentions`: sentences across the document that cite the figure number (at most 40).
9. A PDF that MuPDF had to repair, or whose content streams could not all be loaded, gives its
   figures `pdf_damaged`; the count recorded is a count of MuPDF messages, not of streams.

What figure location could not place is recorded per PDF in the manifest (`unplaced`) and,
except journal mastheads (`masthead_band`), as rows of `failures.csv`.

## Axes and calibration (axes.py, calibrate.py, textparse.py)

### Axes

Operates on the rendered (possibly deskewed) figure:

1. Ink mask; long straight horizontal and vertical segments with sub-pixel position and
   thickness. A segment becomes an axis only with ticks, a corner or frame role, or label support.
2. Ticks: short perpendicular strokes attached to the line, sub-pixel centroid, length clustering
   into major and minor. A hidden tick on the regular spacing of the labelled ticks is placed by
   the lattice (`Tick.position_source = lattice`).
3. Panels: horizontal and vertical axes that meet at a corner (L shape, frame, open spines);
   insets (`inset_of`); panels with an x axis only. Panel ids are printed labels when read ("a",
   "B", "1"), otherwise `p1`, `p2`, ...; a figure with one panel has id `main`.
4. Tick labels: numeric tokens on the outer side of the axis, matched to ticks by position;
   targeted re-reads for missing labels. Without tick marks, label centres are used
   (`label_center_calibration`). Broken or repeated axes are split where labels restart
   (`broken_axis`).
5. Titles: text further out than the tick labels, rotated for y axes, read with targeted re-reads
   of the title strip and vocabulary scoring (`title_source = ocr_targeted`). Ink that continues a
   title on its line is read; a bracketed unit or an explicit multiplier is appended, otherwise
   `axis_title_partly_unread` is raised. Titles may be inherited from an aligned panel that
   shares the axis (`title_source = inherited`, `axis_title_inherited`); a title multiplier comes
   with the inherited title.
6. Decimal mark: inferred only from numbers collected as tick labels. Labels with two equally
   good readings ("2,500", a tick mark read as a minus sign) get `tick_label_reading_ambiguous`
   (warning; one reading kept, both in the details) unless evidence in the figure decides (the
   figure's decimal mark, the upward direction of a y axis, a "- 0" label), which gives
   `tick_label_reading_chosen` (info).
7. Secondary axes: right or top lines with ticks and numeric labels. A panel whose only numbered
   y axis is on the right uses it as the y axis of every series (`secondary_y_promoted`, warning);
   the unnumbered left line is dropped.

### Calibration methods

`AxisCalibration.method` says how slope and intercept were obtained; the metadata states it in
words in `value_transform.basis`:

- `tick_labels`: deterministic RANSAC-style search over tick pairs for linear and log10 models,
  then least squares on the inliers. Inlier band `max(1.5 px, 0.4 % of the axis)`, capped at a
  quarter of the smallest labelled gap. Ticks carry `used_in_fit` and `residual_px`.
  `calibration_few_ticks` when only two labelled ticks fit (the residual then shows nothing);
  `scale_ambiguous` when linear and log fit about equally well and nothing else on the axis
  decides (`calibrate._break_tie`: no flag when the two scales agree within the noise over the
  axis, when unlabelled ticks lie on the log lattice or are evenly spaced, or when the labels
  span a value ratio below `min_log_ratio` 1.5; otherwise the flag is raised, for two labels as
  for more, with "linear assumed" unless the labels are powers of ten). A title naming a logarithm ("log M") with labels 3, 4, 5 is a linear
  axis of a log quantity (`is_log_quantity`); it is not transformed.
- `log_lattice_single_label`: a log axis read from the lattice of unlabelled ticks anchored on a
  printed label (one label, or several labels consistent with the lattice). Flag
  `log_calibration_single_label` (warning).
- `shared:<panel>`: an axis with no labels of its own copies the calibration of an aligned axis
  of another panel (`shared_axis_calibration`, info; `shared_axes_unverified` when the tick marks
  do not confirm the alignment). Insets never share.
- `+decimal_shift:<n>` appended to a method: a fit followed by division by 10^n, because the
  decimal point of the printed labels was inferred (`tick_label_decimal_inferred`).

Carried doubts. An axis that copies a calibration also carries every flag of its source axis
that questions the calibration, with its code, severity and details, plus
`source_panel=<id>` and `carried_from_source=true`, and a message starting
`Carried from the <x|y> axis of panel <id>, whose calibration this axis copies:`. The carried
codes are
`log_calibration_single_label`, `log_scale_from_minor_ticks`, `calibration_few_ticks`,
`calibration_residual_high`, `scale_ambiguous`, `label_center_calibration`, `labels_off_ticks`,
`tick_labels_rounded`, `tick_label_low_confidence`, `tick_label_outliers_rejected`,
`tick_label_decimal_inferred`, `tick_label_alternative_used`,
`tick_label_power_of_ten_suspected`, `tick_label_reading_ambiguous`,
`tick_label_reading_chosen`, `axis_multiplier_not_applied`, `axis_multiplier_suspected`,
`axis_title_partly_unread` and `cropped_axis`. Not carried: flags about the source's title, unit
or line drawing (`axis_title_unreadable`, `axis_unit_missing`, `axis_title_inherited`,
`axis_out_of_true`, `broken_axis`) and its own sharing flags. So a panel whose axis copies a
calibration goes to review for that calibration when its source does; the tick-label notes count
on the copy under the same `trusted_fit_min_ticks` rule as on the source, because the copy keeps
the source's `n_ticks_used`. A multiplier already inherited with the title is not reported
again. The multiplier fields of the receiving axis are filled only through an inherited title; a
multiplier printed at the end of the source axis reaches the copy only as the carried flag.

Residuals. `rms_px` and `max_abs_px` are in pixels. `residual_data` gives them in printed units
on linear axes, or in decades and as the factor `10**decades` on log axes. `residual_source`
(also `residual_data.source`) says whose fit they belong to: "this axis", or, for a copied
calibration, the aligned axis of the source panel, whose ticks were fitted instead of this
axis's.

Labelled range and extrapolation. `labelled_range` is the smallest and largest printed value
used in the calibration. A point more than 0.5 px beyond the outermost labelled tick of its x or
y axis carries the point code `x_beyond_labelled_range` or `y_beyond_labelled_range`; its series
carries `values_beyond_labelled_range` (info) with the extent in printed units (decades on log
axes) and as a fraction of the labelled span, and `values_far_beyond_labelled_range` (warning)
when that fraction exceeds 0.5. No beyond-range codes or flags are given on a
`log_lattice_single_label` axis, on a copied axis that carries `log_calibration_single_label`,
or on any axis whose labelled range is a single value: the labelled ticks do not bound such a
calibration, and the axis flag `log_calibration_single_label` carries the doubt.

### Printed multipliers

A power of ten printed in an axis title or at the end of an axis is recorded and never applied.
Each axis records `multiplier` (the text as read), `multiplier_source` (`title` or `axis_end`; an
inherited title keeps its source), `multiplier_factor` (the number printed; null when the print
names no single number), `multiplier_value_factor` (F in quantity = printed value x F; null when
the direction is not decided), and `multiplier_meaning` (a plain statement, giving both readings
when undecided). Every axis with a multiplier carries `axis_multiplier_not_applied` (warning), so
the panel goes to review.

| Form | Example | Value factor | Why |
| --- | --- | --- | --- |
| `ratio` | `M / 10^3 (g/mol)`, `M/10^3 (g/mol)` | given: 10^3 | The quantity divided by the factor is printed; quantity = printed x factor. |
| `offset` (axis end) | `x10^3`, `(×10⁻³)` | given | The offset text of plotting programs (Origin, matplotlib): values are to be multiplied by it. |
| `unit` (prefixed unit) | `M (10^3 g/mol)`, `M [10^4 Da]` | given: 10^n | A bare power with a positive exponent directly before the unit, without a times sign, read literally. This reading is an assumption from the notation. |
| `product` | `M x 10^-3 (g/mol)`, `10^-3 M`, `Intensity x 10^3`, `Mw 10^-3 (g/mol)` | none (`unknown`) | Authors print this for "quantity x factor = printed value" and for "printed values in units of the factor"; only the expected magnitude tells which. |
| `bracket` | `Counts (x1000)`, `(x10^3 g/mol)`, `(g/mol x10^-3)`, `(10^3, g/mol)`, `(10^-3 g/mol)` | none | Every power inside the unit bracket other than the prefixed unit: a times sign, a factor after the unit or other text, a comma, or any negative exponent. Its meaning names the reasons and both readings with the numbers worked out. |
| `end_bracket` | `(10^3)` at an axis end | none | Same print as the product form. |
| `end_ratio` | `/10^3` at an axis end | none | It cannot be told whether the values are multiplied or divided. |
| `trailing` | `Molar mass (g mol^-1) 10^3` | none | Same. |

Further rules:

- A bare `x10` (no exponent) gives no factor: a factor of ten is printed as 10^1 or not at all,
  and the raised exponent is the glyph a reader most often drops.
- A number in the denominator of a unit (`g/1000 mL`, `c (mg/10^3 L)`) belongs to the unit, which
  is kept as printed, and raises no multiplier and no suspicion. A title that is only a unit with
  a count in its denominator (`h / 100 cm`, `g/1000 mL`) is kept whole as the quantity.
- In the ratio form the symbol before the slash is the quantity: `V / 1000 mL` gives quantity
  `V`, unit `mL`, multiplier `/ 1000`.
- An axis-end word needs a times sign, a slash or brackets around an explicit power; a bare
  number is as likely a tick label of a neighbouring axis. Words collected as tick labels of any
  axis line are never taken as an axis-end multiplier. Brace exponents (`x10^{-2}`) are read.
- A power of ten left in the title that could not be read as a multiplier, or a factor-like word
  at the axis end that the grammar cannot read (`x10^{-2` with a lost brace, `1e3` without a times
  sign, the additive `+1e3`), raises `axis_multiplier_suspected` (warning; details
  `source=axis_end`, `printed=<word>` for the axis end). Nothing is recorded or applied.

In the CSV, `x_multiplier` and `y_multiplier` repeat the multiplier text and
`x_multiplier_value_factor` and `y_multiplier_value_factor` the value factor, or `unknown` when
it is not decided (also for a non-finite factor). When they are filled, `x_unit` and `y_unit`
apply to the values only together with the multiplier. `multiplier_value_factor_known` in the
metadata is false when undecided and null without a multiplier.

## Series extraction

### Raster (raster_series.py)

1. Region: the plot rectangle minus axis lines, inward ticks, frames, gridlines, text tokens
   (only glyphs inside token boxes, so a curve crossing a label survives), legend boxes and keys,
   tables and text inside the plot.
2. Colour separation in a perceptual space; black and grey are handled separately; anti-aliased
   black does not become its own grey series.
3. Markers first: hole filling, opening, connected components, size consensus, shape templates
   (circle, square, triangles, diamond, plus, cross, star; filled or hollow).
4. Curves: column-run tracking with optimal assignment of runs to tracks. Tracks survive small
   gaps. Runs taller than the stroke may hold merged tracks (`overlap`, `overlapping_curves`).
   Sub-pixel centre from the darkness-weighted centroid; at a peak or valley the row is moved to
   the outer edge less half the stroke (`apex_corrected`). Gaps are never interpolated.
5. Curve identity: where curves of one colour touch, cross at a shallow angle or leave a shared
   baseline, contact-zone points get `overlap`. If continuity cannot tell the branches apart,
   every later point gets `identity_uncertain;low_confidence` and the series gets
   `series_identity_doubtful` (warning). For dashed, dash-dot and dotted curves the direction at a
   contact is measured over about 36 columns with a straight fit.
6. Series types: `continuous_curve`, `measured_marker`, `connecting_line`, `fitted_line`,
   `other_line`. A series is a `measured_marker` series only on evidence that symbols are plotted:
   a legend symbol key of its own colour and the shape most of its trusted symbols show, or at
   least 3 whole symbols of one shape (`marker_min_count`). Otherwise its points stay, all flagged
   `low_confidence`, under `marker_evidence_weak` (warning). Keys beside OCR-read legend text are
   not used for this check.
7. Legends: text tokens paired with key samples. When key and series are both coloured, a key whose
   hue differs by more than 30 degrees (`legend_hue_max_deg`) never names the series. A series never takes a label from an entry that fits it no better than an
   entry withheld as a look-alike; the label is then left empty and the panel gets
   `label_ambiguous`. An entry whose symbol differs from a series' confidently read symbol (shape
   or fill) never blocks that series' label. A marker series of unknown fill gets no label when the
   entries that fit it differ only in fill. Rows of only two glyphs (such as "48") are used only
   inside a column of at least three evenly spaced entries with keys of one size and at least one
   full text row, and are keyed after all full rows. Pieces beside an ink text row are a word, not
   a key, only when none could belong to a key.
8. `error_bars_unresolved` and `series_identity_doubtful` appear at most once per series.

Sampling metadata of a raster curve: `method` `column_centroid`, `n_points`, `column_step_px` 1,
`median_dx_data`, `median_dv_px`, `stroke_width_px`, and the data-unit resolution keys below.

### Marker position convention

For upward and downward triangles, circles, squares and diamonds each raster marker point is the
centre of the bounding box of the symbol's outline as drawn, edge line included. For a triangle
this is not its area centroid; it lies towards the apex from the point the plotting program
anchored the symbol on (measured for matplotlib at 300 dpi with a 1.1 pt edge: 1.4 px for upward
and 2.4 px for downward triangles, 0.2 to 0.3 % of the axis span; circles, squares and diamonds
within 0.5 px). For a star or another shape not mirror-symmetric top to bottom, the point is the
symbol's centroid (about 2 px from its box centre for a 12 pt star at 300 dpi). For a symbol of
uncertain shape (`marker_shape_uncertain`) it can be several pixels from both. The plotting
program is not guessed. Each marker series states this in `sampling.position`; the method name
stays `marker_centroid` for compatibility. Vector markers are the centres of the PDF drawing
(`vector_marker_centers`). A marker cut by the plot frame has its centre estimated from the
visible part and the size of complete markers (`marker_cut_by_frame`).

### Error bars (raster)

- A bar is measured only on thin ink of constant width outside the symbol's fitted outline
  (grown by one pixel), so the tip of a diamond or triangle is never a bar.
- Ink on a bar's line wider than `bar_max_width_share` (0.4) of the symbol's equal-area diameter
  is never measured as a bar: no arm is exported on that side, and the series gets
  `error_bars_unresolved`.
- When ink of the series' own colour, wider than a bar, continues past the fitted outline for
  more than the symbol's radius, all four arms of that symbol are dropped, its point is flagged
  `low_confidence`, and the series gets `marker_outline_incomplete` (warning). This covers a
  symbol split by a bar drawn across it and an unusually thick bar across a small symbol; the two
  are not told apart.
- Bars are exported only when at least `bar_min_repeat` (2) symbols of a series carry them. A lone
  bar is not exported; it raises `error_bars_unresolved` (details give its pixel extents) and the
  point flag `error_bar_not_exported`.
- A capped horizontal bar shorter than the usual minimum length is accepted, as vertical ones are.
- Triangles: a horizontal bar runs through the symbol's anchor, not the reported point, so rows
  between the reported centre and the centroid (plus 2 px, and one row towards the apex) are tried,
  but only when no bar is accepted on the reported row, and a shifted row is not used when the walk
  on the reported row followed thin ink more than 2 px beyond its supposed cap.
- Arm lengths are measured from the reported marker position. For triangles each arm therefore
  carries the triangle's position offset (about 1.5 to 2.5 px at 300 dpi with a 1.1 pt edge),
  while the bar ends and the total length are where they were drawn.
- Extents are converted to data units in `apply_calibration` (`y_err_low`, `y_err_high`,
  `x_err_low`, `x_err_high`), as positive distances towards lower and higher values.

### Vector (vector_series.py)

Paths come from `page.get_drawings()`, mapped into figure pixels. Pieces already identified as
axis, tick, frame or glyph outlines are removed; the rest is grouped by stroke colour, width and
dash; chained where ends meet; classified by geometry (long polylines are curves, repeated small
closed shapes are markers, short perpendicular segments near markers are error bars).

- Points: vertices written in the PDF; on cubic Bezier segments, points computed at equal
  parameter steps (`bezier_sample`; `sampling.method` `vector_path_flattened`, otherwise
  `vector_path_vertices`); points where the plot border cuts a line (`clipped_at_plot_limit`);
  marker centres (`vector_marker_centers`).
- Occlusion: points under an opaque filled shape drawn later (opacity at least 0.9; a legend box,
  an inset) are left out and the series gets `occlusion_gap`. A filled drawing with more than one
  filled subpath (a frame drawn as a ring) is not an occluder. The point after a left-out stretch
  carries `gap_before_hidden` or `gap_before_clipped`.
- A series drawn twice in full at the same places is one series. Overlapping markers carry
  `marker_overlap` and the info flag `vector_markers_overlap` (no review).
- Legends: keys drawn as separate dashes or dots are read; labels under a group header start with
  the header text as read; a label printed on two lines keeps its second line; an unrecognised key
  gives `legend_label_unmatched`. Separately emitted dashes give `line_style` `dashed` or
  `dotted` from the measured dash and gap. A marker series of fewer than `min_marker_points` (2)
  marks is kept only when the legend has at least two labelled rows and one is a key of its style.
- The vector route is used when the figure is vector or mixed, was not deskewed, and
  `assess_vector_route` judges the panel suitable; when it recovers nothing, the raster route runs.

### Data-unit resolution

`apply_calibration` fills, for every series, `sampling.x_data_per_px` and `y_data_per_px` (median
size of one pixel in the printed units of the axis the series uses; multiplier not applied),
`x_data_unit`, `y_data_unit`, `x_data_multiplier`, `y_data_multiplier`, `y_axis_role` and
`data_per_px_basis`. `y_data_per_px` is null when that axis is uncalibrated, y is relative, or
the series has `secondary_assignment_uncertain`.

## Plot-type gates (pipeline.py)

- Drawn shapes (`_drop_drawn_shapes`, before the final classification): two or more flat traces
  (rows vary by at most 1.5 px, at least 30 px long) that share both ends within 3 px and span at
  most 90 % of the plot width are table rules or box edges; an upper and a lower arc of similar
  colour (RGB distance at most 60), at most 30 % of the plot wide, that meet at both ends are a
  closed outline. Both are removed (`drawn_shapes_removed`, info).
- Perspective (3D waterfall) drawings (`_note_perspective_stack`): at least 6 whole traces whose
  start or end column moves with the height of their baseline (|rank correlation| at least 0.85,
  shift at least 5 % of the plot width, baselines spread over at least 15 % of the height):
  `unsupported_plot_type` subtype `perspective_3d`; the series are withdrawn.
- Stick spectra (`_note_stick_plots`): narrow vertical runs of ink rising from the x axis. A panel
  with nothing traced needs 60 % of its ink in sticks; a panel with raster traces needs 12 %
  (`stick_min_ink_share_with_series`; the code comment gives at most 3.5 % for development
  chromatograms, in-sample, and 13-66 % for mass spectra, without naming the papers; plus at
  least 8 sticks covering at least 20 % of the plot width). When every traced series has a colour,
  only sticks within an RGB distance of 80 of a traced series' colour count, so vertical lines in
  another colour (fraction cuts) do not make a chromatogram a stick spectrum. The traced series are
  withdrawn. Panels traced only by the vector route are not tested here.
- Sibling consistency (`_note_sibling_conflicts`): a panel exported with the same calibrated x and
  y tick values as a sibling judged out of scope gets `sibling_plot_type_conflict` (warning).

## Classification (classify.py)

`classify.py` implements `docs/DEFINITIONS.md`; read that file for the rules. In outline: each
primary axis title gets a role (elution, time, molar mass, response, composition and others);
text evidence is read from the panel's own caption clause, sentences citing the panel and the
caption as a whole, kept apart; series give shape evidence (trace, SEC-like or adsorption-like
slopes). A routing table (R0 to R16) maps role pairs to a label; molar mass against elution goes
through the rules D1 to D10; every rule can end in `uncertain` with a subtype U1 to U9. Molar
mass against elution alone never proves a critical diagram, because SEC calibration curves share
those axes. Evidence strings are written into the metadata (`classification.evidence`,
`conflicts`); `classification_low_evidence` and `classification_conflict` are warnings that do
not count as review reasons. Points that changed in repair rounds 5 to 8 and that a reader of the
outputs will meet:

- With panel letters unread, caption wording decides for a panel only when it stands before the
  first panel marker or in every panel clause; otherwise it is recorded as
  `caption_wording_unattributed:<kinds>`, decides nothing, and blocks every decision that rests
  on that wording being absent (DEFINITIONS §3.2, "Panel scope").
- A role borrowed from another panel (`inherited_axis_role`) supports a class but never decides
  it alone: the decision stands only if the panel's own roles give the same class and subtype, or
  the panel has its own evidence; otherwise `uncertain`/U9 with `classification_low_evidence`.
  With a borrowed role, a chromatogram needs a `continuous_curve` series of the panel's own. A
  title inherited by axes.py counts as the panel's own.
- A composition axis against elution is a chromatogram only with a detector trace on a secondary
  response axis; a curve on the composition axis itself (a gradient program) gives U6.
- Mass-spectrometry wording for the panel blocks a chromatogram label but never decides a mass
  spectrum alone. A unit-only x title that is not a volume or time unit (`nm`) gives U7; volume
  and time units, `cm³` included, are read as a scrap of an elution axis title.
- Reaction wording outranks elution wording beside a molar-mass axis (U5).

The first classification (from axes and text) runs before extraction and can put a panel out of
scope before its series are traced; the final classification runs after extraction.

## Ink audit (audit.py): a warning layer, not a validation

`pipeline._audit_panel` runs once per panel after its final series are known (after the drawn
shapes are removed) and before the final classification and the status, on the same raster the
series use; panels without series are not audited. It compares the exported series with the ink
of the figure: unexplained curve-like, marker-like or dense ink; points with no ink above the
contrast threshold; points on text, a legend key or a legend-like column; shapes that are not
data (frame, rules, loops, zigzags, splits, duplicates, straight segments); counts against the
legend and like symbols; error bars without a stroke. It never changes a value: `attach_audit`
only appends flags, and metrics, flags and regions are stored as `panels[].audit`. The figure
metadata has an `audit` block (`enabled`, `role`, `statement`, `summary`,
`n_panels_audit_failed`).

- Audit warnings and errors are ordinary review reasons. `audit_series_straight` is info and is
  not: it is not raised on panels with a secondary y axis, on panels that the first
  classification (the one made before extraction) labelled critical_diagram, or
  where a primary axis title has the role molar mass, partition or retention factor, or chain
  length, or names a logarithm, unless a primary axis is a detector response or a weight-fraction
  distribution, in which case the test is made.
- `audit_failed` is a warning: a panel whose audit raised is marked for review, and its series
  were not checked. (The comment above it in flags.py still calls it informational; the severity
  is warning.)
- A legend key taller than 1.2 times the line height (`legend_key_max_h`; the line height is the
  larger of the figure's text height and the height of the entry's own label box) is not a legend
  symbol for the audit: points on it are not flagged `audit_points_on_legend_key`, and it is not
  counted as an entry (`audit._credible_key`).
- A quiet audit never upgrades a status and is not a validation. `run_audit` (`--no-audit`)
  switches the stage off; it and `audit` (AuditConfig) enter the configuration hash.

Measured detection, in-sample (from `export.AUDIT_STATEMENT`, the text written into every
metadata file): the thresholds were tuned on the same 11 reviewed PDFs and synthetic benchmark,
and the numbers were measured before the audit was integrated into this pipeline (the committed
DESIGN.md adds that this was on the audit's own pipeline copy). The reserved PDFs were not
measured. It flagged 93 of 120 reviewed panels that have series and a major or critical series
defect, 0 of 30 clean reviewed panels, 1 of 116 correct benchmark panels and 21 of 50 failing
benchmark panels. The 11 PDFs are not named in the statement. These are detection counts on the
pipeline of that time; the audit's detection rate on the frozen pipeline was not measured. Blind
spots: see Known limitations.

## Status and review rule

One function decides what became of a panel: `pipeline.panel_outcome`. Its result is stored as
`panels[].outcome` (`state`, `reason`, `review_reasons`, `exported`, and `digitized`, true only
for the state `digitized`). The figure status, its reason and the review fields are derived from
it.

Panel states, checked in this order:

- `unsupported`: an `unsupported_plot_type` flag (contour map, stick spectrum, perspective
  drawing, schematic, ...). Nothing exported. A schematic on a page with no readable text (no OCR
  and no PDF text) is `failed` instead, because its tick labels could not be read.
- `failed`: no x axis, x calibration failed, or no series recovered. Nothing exported.
- `relative`: exported, but some series have y as a fraction of the plot height. The reason says
  which of three cases holds (`relative_y_reason`): no y axis line; a y axis with printed labels
  that could not be calibrated (a lost scale); or a y axis that prints no numbers (no loss).
- `doubtful`: x and y calibrated and exported, with at least one review reason.
- `digitized`: x and every y axis used are calibrated, at least one series has numeric x, and
  there is no review reason.

A review reason is any flag of severity `warning` or `error` on the panel, on an axis its
exported series use (the primary x axis; the y axes of the series' roles), or on an exported
series, except these caveats: `y_relative_only`, `y_axis_uncalibrated`,
`curve_clipped_at_plot_limit`, `stacked_offset_traces`, `axis_title_unreadable`,
`classification_low_evidence`, `classification_conflict`, `no_series_found`,
`panel_not_digitized`. The tick-label notes `tick_label_decimal_inferred`,
`tick_label_low_confidence`, `tick_label_outliers_rejected` and `tick_label_alternative_used`
count only when the fit rests on fewer than `StageConfig.trusted_fit_min_ticks` (4) labelled
ticks. Also a review reason: a series of which at least `StageConfig.review_low_confidence_share`
(0.5) of the points carry `low_confidence`, and a used y axis with printed labels and no
calibration even when no flag says so ("printed labels not calibrated").

Figure status: `digitized` when every panel is `digitized`; `partial` when at least one panel is
exported (`digitized`, `doubtful` or `relative`) and not all are `digitized`; `unsupported` when
every panel is unsupported, or no plot axes were found, or the caption names a scheme; `failed`
otherwise, including exceptions, a timed-out or aborted worker, and a failed write. The status
reason lists every panel that is not `digitized` with its reason, grouped by reason; at most four
review reasons are spelled out before "and N more".

`review_recommended` (metadata, `summary.csv`, `report.md`, review page) is true when the figure
has a review reason: any review reason of an exported panel, a figure-level warning or error
(other than the caveats) when something was exported, or `plot_axes_unresolved`.
`review_reasons` lists them as `panel <id>: <flag>`,
`panel <id>, <x axis|y axis|secondary y axis|series sN>: <flag>`, or `figure: <flag>`; a share of
low-confidence points reads `panel <id>, series sN: low_confidence points (n of m)`. A figure with
data and without
`review_recommended` is "usable as exported": nothing known puts a value in doubt, which is not a
proof that the values are right. Everything else should be checked on the overlay first.

## Outputs

Per PDF, under `<out>/<output_dir>/` (the PDF stem, see "One run"):

| File | Written when | Content |
| --- | --- | --- |
| `figures/<figure_key>.png` | the figure was rendered | The figure crop as read (upright; deskewed when deskew changed it, which can happen for every figure not stored as vector), PNG with its DPI. |
| `data/<figure_key>.csv` | status `digitized` or `partial` | Long-format values, UTF-8, `\n` line ends. |
| `metadata/<figure_key>.json` | every located figure (not for a PDF that could not be processed at all) | Everything needed to interpret and trace the CSV. |
| `overlays/<figure_key>_overlay.png` | rendered, with panels, `write_overlays` true | Recovered points drawn on the crop at native scale. |

The CSV and its metadata are written together or not at all (temporary names, then renamed). If
writing fails, neither exists, the overlay of that figure is deleted too and not listed, the
figure crop is kept, and the figure is `failed` with the write error. Outputs of an earlier run of
the same figure are removed before writing. A figure stopped by the watchdog gets metadata only.

### CSV columns (`export.CSV_COLUMNS`)

One row per point of every exported series (series with numeric x, in panels that are not out of
scope, in figures that are `digitized` or `partial`).

| Column | Meaning |
| --- | --- |
| `figure_key` | e.g. `p006_fig06` or `p006_unnumbered01`. |
| `panel_id` | Printed panel label, `p1`..., or `main`. |
| `series_id` | `s1`, `s2`, ... within the panel. |
| `series_label` | Legend or other label, empty when none. |
| `series_type` | `continuous_curve`, `measured_marker`, `fitted_line`, `connecting_line`, `other_line`. |
| `y_axis` | `primary` or `secondary`. |
| `point_index` | 0-based order within the series. |
| `x` | Value on the printed x scale. |
| `x_unit`, `x_quantity` | Unit and quantity parsed from the x title. |
| `y` | Value on the printed y scale, or a fraction of the plot height. |
| `y_unit` | Unit from the y title, or `fraction_of_plot_height` for relative y. |
| `y_quantity` | Quantity from the y title. |
| `y_err_low`, `y_err_high`, `x_err_low`, `x_err_high` | Error-bar extents in data units, positive, towards lower and higher values; empty when absent. |
| `x_px`, `y_px` | Column and row in the figure PNG (3 decimals). |
| `point_flags` | Point codes joined by `;` (table below). |
| `data_status` | Always `digitized_estimate`. |
| `x_multiplier`, `x_multiplier_value_factor` | Printed x multiplier and its value factor, or `unknown`; empty without a multiplier. |
| `y_multiplier`, `y_multiplier_value_factor` | The same for the series' y axis; empty for relative y. |

Numbers are written with 10 significant digits; non-finite values are empty cells.

### Metadata (`metadata/<figure_key>.json`)

Top-level keys: `schema_version` (1.0), `data_status`, `data_status_statement`, `status`,
`status_reason`, `review_recommended`, `review_reasons`, `audit`, `source` (`pdf_path`,
`pdf_file_name`, `pdf_sha256`, `pdf_size_bytes`, `pdf_page_count`, `pdf_metadata`), `figure`
(`figure_key`, `page`, `page_size_pt`, `figure_label`, `figure_number`, `caption`,
`caption_bbox_pt`, `citing_sentences`, `bbox_pt`, `storage`, `native_dpi`, `n_images`,
`n_vector_paths`, `is_scheme`, `rotation_deg`), `render` (`dpi`, `source_dpi`, `deskew_deg`,
`size_px`, `origin_pt`, `rotation_deg`), `coordinate_transformations`, `point_flags`,
`extraction_method`, `classification`, `panels`, `flags`, `software`, `ocr` (`engine`, `routes`),
`config_hash`, `outputs`.

- `coordinate_transformations`: `pixel_coordinates`, `page_to_pixel` (dpi, origin, equation,
  rotation, deskew), `pixel_to_value`, `relative_y`, `printed_multipliers`, `labelled_range`,
  `data_per_px`, `vector_series` (plain statements of every step from the page to the numbers).
- `point_flags`: `separator` (`;`) and the meaning of every point code used in the figure.
- `panels[]`: `panel_id`, `printed_label`, `bbox_px`, `plot_rect_px`, `inset_of`, `outcome`,
  `relative_y_transform` (equation `y = (plot_bottom_px - v_px) / (plot_bottom_px - plot_top_px)`
  and why), `legend_bbox_px`, `legend_entries`, `classification`, `axes`, `series`, `flags`,
  `audit`.
- `panels[].axes[]`: `orientation`, `side`, `role`, `line_pos_px`, `line_extent_px`,
  `thickness_px`, `title_raw`, `title_source`, `title_conf`, `quantity`, `unit`, `multiplier`,
  `multiplier_applied` (always false), `multiplier_source`, `multiplier_factor`,
  `multiplier_value_factor`, `multiplier_value_factor_known`, `multiplier_meaning`,
  `labelled_range`, `is_log_quantity`, `scale`, `slope`, `intercept`, `calibration_method`,
  `n_ticks_used`, `n_ticks_rejected`, `rms_px`, `max_abs_px`, `residual_data`, `residual_source`,
  `alternative_scale`, `calibration_notes`, `value_transform` (`model`, `equation`,
  `pixel_coordinate`, `slope`, `intercept`, `method`, `basis`, `notes`, `multiplier_applied`),
  `limits`, `ticks[]` (`pos_px`, `major`, `length_px`, `side`, `label_raw`, `value`, `label_conf`,
  `label_source`, `used_in_fit`, `residual_px`, `position_source`), `flags`.
- `panels[].series[]`: `series_id`, `series_type`, `n_points`, `label`, `label_source`,
  `color_rgb`, `line_style`, `marker_shape`, `marker_filled`, `stroke_width_px`, `y_axis_role`,
  `y_is_relative`, `extraction`, `x_range`, `y_range`, `sampling`, `flags`.
- Every flag is `{code, severity, message, scope, details}`, sorted so that the output does not
  depend on the order of emission.

### Overlay (`overlays/<figure_key>_overlay.png`)

Drawn on a transparent canvas of exactly the raster's size and composited over the crop, so
untouched pixels are identical to the crop. Sizes are in points at the raster's DPI.

- Each series in a strong palette colour at least 120 (RGB distance) from its traced ink: curves
  as thin lines, markers as open circles, the series id at its last point, error bars as thin
  strokes. Lines are not joined across a gap: a jump of more than 1.5 columns in a column-traced
  curve, or a point flagged `gap_before_clipped` or `gap_before_hidden`.
- Points flagged `identity_uncertain`: white dashes over the line (open squares for markers) and
  a `?` where each such stretch starts.
- Green box: the plot area. Orange dashed box: the whole panel. Cyan: axis lines and ticks
  without a usable number. Blue tick with its value: a label used in the calibration. Red tick
  with its value: a label read but not used.
- Audit regions as dotted boxes: maroon, data that may be lost; brown, unexplained symbols; grey,
  points on text or a legend; dark purple, points off ink; black, error bars without a stroke;
  lime, a doubtful trace shape.
- A pale yellow note per panel: panel id, class, figure status (and "review"), per axis the
  scale, ticks used and rejected, rms and max residual in pixels and the method; "y plotted as a
  fraction of the plot height" when y is uncalibrated; the identity legend when needed; "audit: N
  flags" or "audit: failed". It goes above the plot frame, else to its right; only when neither
  fits, inside the plot in the corner that hides the fewest points, with a lighter background.

### Run-level outputs (under `<out>/`)

`summary.csv`, one row per figure: `pdf_file`, `output_dir`, `figure_key`, `page`,
`figure_label`, `figure_number`, `status`, `status_reason`, `review_recommended` (`yes`/`no`),
`review_reasons` (distinct flag codes, `;`-joined, without places), `class_label`,
`class_subtype`, `class_score`, `extraction_method`, `storage`, `render_dpi`, `deskew_deg`,
`n_panels`, `n_panels_with_data`, `n_series`, `n_points`, `n_series_not_exported`,
`n_warning_flags`, `n_error_flags` (distinct codes per severity, any level), `flags`,
`figure_png`, `csv`, `metadata`, `overlay` (paths relative to the run folder). `n_series`,
`n_points` and `n_panels_with_data` count only what is in the CSV (`export.exported_series`).

`failures.csv`: `pdf_file`, `output_dir`, `figure_key`, `page`, `figure_label`, `status`,
`reason`, `flags`, `kind`. `kind` is one of:

| kind | status | row for |
| --- | --- | --- |
| `figure` | `unsupported` or `failed` | a located figure that was not digitized |
| `document` | `failed` | a PDF that could not be processed |
| `orphan_caption` | `failed` | a caption without a figure region |
| `rejected_region` | `rejected` | an uncaptioned plot-sized graphic not accepted as a figure (mastheads, `masthead_band`, appear only in the manifest) |
| `pdf_damaged` | `failed` | a damaged PDF in which no figure was located; the reason says "MuPDF repaired the file" and/or "N MuPDF content-loading messages" |

`run_manifest.json`: `schema_version`, `data_status`, `data_status_statement`, `software`,
`ocr_binary_paths` (`tesseract_path`), `config_hash`, `config` (every setting), `n_pdfs`,
`n_figures`, `status_counts`, `review_counts` (`usable_as_exported`, `review_recommended`),
`pdfs[]` and `run`. Each `pdfs[]` entry holds the provenance (`path`, `file_name`, `sha256`,
size, page count, metadata, `mupdf`), `output_dir`, `n_candidates`, `ocr_failures`, `unplaced`
(every caption or region figure location could not place, mastheads included, restricted to the
selection), `pdf_health`, `pdf_damaged`, `ocr_binary_paths`, `status_counts` and `n_figures`.
`run` holds `started_utc`, `elapsed_s`, `workers`, `isolated`, `selection` (`pages`, `figure`),
`ocr_failures` and `timing_s` per PDF and figure; it is the only part that changes between
identical runs.

`report.md`: the data status statement; PDFs, figures, config hash and software; figures by
status; "Trust in the exported figures" (usable as exported; look at the overlay first; nothing
exported but review recommended; nothing exported); figures by class; per PDF; tables of failed,
unsupported and partial figures with reasons; figures with review recommended and their reason
codes; and every flag code with its severity and the number of figures carrying it.

### Review page (`review.html`)

One self-contained offline HTML file at the run root (inline CSS and a few lines of JavaScript,
no external resources), byte-identical for the same run folder, with links relative to the page.
It reads only the run's files; a missing or unreadable file is reported on the page. Content:
totals; a per-PDF table for folder runs; a key to the overlay; then one card per figure in three
groups: "Review recommended" (most error flags first, then most warnings), "Data exported, no
review reason", and "Nothing exported: unsupported or failed". A card shows the caption, status
and its reason, class, crop and overlay, the review reasons grouped by flag code with places and
messages, a block "Other warnings on this figure" (warnings and errors that are not review
reasons, such as caveats, tick-label notes on well-supported fits, flags on parts not exported),
each panel's state and self-check findings, and links to the CSV and metadata. With JavaScript, a
filter by group and a search box (PDF name or flag code) are shown. Unicode bidirectional controls
(U+202A-U+202E, U+2066-U+2069) are removed from every text on the page; the run's files keep the
text as read.

## Flag registry

Every flag code is declared in `src/chromfig/flags.py` with a severity: `info` (context; no effect
on trust), `warning` (values exist but need review) or `error` (the component could not be
recovered). Whether a flag sends a figure to review is decided by the status rule above, not by
the severity alone. The registry at the freeze has 107 codes (28 info,
73 warning, 6 error):

| Code | Severity | Meaning (registry text, flags.py) |
| --- | --- | --- |
| `no_caption_found` | info | No caption could be associated with this figure region. |
| `caption_match_uncertain` | warning | More than one caption or figure region could be paired; the match is a best guess. |
| `scanned_source` | info | The figure comes from a scanned page image. |
| `low_resolution_source` | warning | The embedded image resolution is low (below the configured DPI floor). |
| `rotated_figure` | warning | The figure is rotated on the page. |
| `deskew_applied` | info | The figure raster was rotated to correct scan skew; see deskew_deg. |
| `page_ocr_used` | info | The page has no usable text layer, so captions came from OCR. |
| `ocr_unavailable` | error | No usable OCR engine was found (Tesseract, or the engine the run was configured for); only text embedded in the PDF could be read. |
| `no_axes_detected` | info | No plot axes were found in this figure. |
| `multi_panel` | info | The figure contains more than one plot panel. |
| `inset_present` | info | A panel contains an inset with its own axes. |
| `unsupported_plot_type` | info | The figure is a plot type this pipeline does not digitize (for example a 2D contour plot or bar chart). |
| `axis_x_missing` | warning | No x axis line could be identified. |
| `axis_y_missing` | warning | No y axis line could be identified. |
| `x_axis_uncalibrated` | error | The x axis has no usable numeric calibration. |
| `y_axis_uncalibrated` | warning | The y axis has no usable numeric calibration. |
| `y_relative_only` | warning | Y values are fractions of the plot height because the y axis has no numeric scale. |
| `tick_labels_unreadable` | warning | Tick labels are present but could not be read reliably. |
| `tick_label_low_confidence` | warning | One or more tick labels used for calibration had low OCR confidence. |
| `tick_label_outliers_rejected` | warning | Some tick labels disagreed with the axis fit and were excluded. |
| `calibration_few_ticks` | warning | Calibration rests on only two labelled ticks, so its residual cannot show errors. |
| `calibration_residual_high` | warning | Calibration residuals exceed the configured tolerance. |
| `scale_ambiguous` | warning | Linear and logarithmic scales fit the tick labels about equally well. |
| `log_scale_from_minor_ticks` | info | The logarithmic scale was supported by the minor-tick spacing pattern. |
| `log_calibration_single_label` | warning | A logarithmic axis was calibrated from one label plus the minor-tick lattice. |
| `label_center_calibration` | warning | No tick marks were found, so label centres were used as calibration positions. |
| `axis_title_unreadable` | warning | The axis title could not be read. |
| `axis_unit_missing` | info | No unit could be parsed from the axis title. |
| `axis_multiplier_not_applied` | warning | The axis title or a nearby label has a scale multiplier. Values are reported as printed on the ticks and were not rescaled. |
| `secondary_y_present` | info | A secondary y axis with its own scale was detected. |
| `secondary_assignment_uncertain` | warning | It could not be determined which y axis a series belongs to. |
| `shared_axis_calibration` | info | This axis has no labels of its own and uses the calibration of an aligned axis in another panel. |
| `broken_axis` | warning | Tick values restart or jump along one axis line (a broken or repeated axis). |
| `cropped_axis` | warning | The axis or its labels appear cut off by the figure boundary. |
| `shared_axes_unverified` | warning | Panels appear to share an axis, but the alignment could not be confirmed. |
| `no_series_found` | warning | Axes were found but no data series could be recovered. |
| `overlapping_curves` | warning | Curves touch or overlap in places; affected points are flagged. |
| `occlusion_gap` | warning | Part of a curve is hidden by another element; no values are reported for those columns. |
| `ambiguous_region` | warning | A region could not be assigned to one series and was left out or flagged. |
| `curve_clipped_at_plot_limit` | warning | A curve reaches the plot boundary and may be cut off. |
| `dashed_line_gaps` | info | The line is dashed or dotted, so values exist only where ink is present. |
| `stacked_offset_traces` | warning | Traces look vertically offset for display, so y values are not comparable across traces. |
| `legend_not_found` | info | No legend was found for the series. |
| `legend_label_unmatched` | warning | A legend entry could not be matched to a recovered series. |
| `series_label_missing` | info | A recovered series has no label. |
| `marker_shape_uncertain` | info | The marker shape could not be classified reliably. |
| `markers_merged` | warning | Touching markers could not be separated. |
| `fit_vs_connect_uncertain` | warning | It is unclear whether a line is a fit, a guide to the eye or a connection between markers. |
| `text_overlap_masked` | info | Ink under text inside the plot area was masked out. |
| `error_bars_unresolved` | warning | Error-bar-like marks were seen but could not be measured. |
| `classification_conflict` | warning | Axis labels and caption or text point to different figure types. |
| `classification_low_evidence` | warning | Too little readable evidence for a firm classification. |
| `calibration_failed` | warning | The tick labels did not support a valid monotonic calibration; see the message for the reason. |
| `tick_label_decimal_inferred` | warning | OCR lost decimal points in some tick labels; the value was inferred from the format of the other labels of the axis. |
| `tick_labels_rounded` | warning | Printed tick labels repeat because they are rounded; only the tick of each repeated value on the regular lattice was used. |
| `labels_off_ticks` | warning | Some printed tick labels do not line up with any tick mark; check the axis before trusting its calibration. |
| `axis_out_of_true` | info | The axis line is drawn slightly out of true with the raster; see the details for its tilt. |
| `tick_label_power_of_ten_suspected` | warning | The printed labels of this axis may be misread by a power of ten (a lost decimal separator or superscript); the values were not changed. Check the axis. |
| `axis_title_inherited` | info | The axis has no title of its own; the title was inherited from an aligned panel that shares this axis. |
| `tick_label_alternative_used` | warning | A tick value comes from another reading of its label than the text kept in the label, because that reading fits the axis; see the details. |
| `marker_cut_by_frame` | warning | A marker is cut by the plot frame; its centre was estimated from the visible part and the size of complete markers. |
| `panel_not_digitized` | info | This panel was not digitized; the message states why (out of scope, or a real failure). |
| `ocr_reads_failed` | warning | One or more OCR reads (Tesseract or RapidOCR) of this figure timed out or failed, so some text may be missing. |
| `processing_timed_out` | error | Processing this figure exceeded the per-figure time limit; the worker was stopped and the figure was not digitized. |
| `processing_aborted` | error | The worker process ended unexpectedly while processing this figure. |
| `legend_text_unread` | warning | Legend keys were found beside text that could not be read; the series of this panel stay unlabelled. |
| `series_identity_doubtful` | warning | This series may mix points of different printed series (symbols, line styles or curves); check its identity before use. |
| `label_ambiguous` | info | Several legend entries share this colour and style and the series shape could not tell them apart, so no label was given. |
| `calibration_labels_off_ticks` | warning | Fewer than three numeric labels were usable on this axis line and at least one does not sit at a tick mark, so they may be annotations rather than tick labels; no calibration was reported. |
| `printed_scale_unrecovered` | warning | Numbers are printed along this axis, but no calibration could be recovered from them; the axis has a printed scale that was not read. |
| `plot_axes_unresolved` | warning | Lines that could be plot axes were seen, but no plot panel could be assembled from them; the figure may be a plot that was not read. |
| `drawn_shapes_removed` | info | Traced lines that were the rules of a table, the edges of a box or a closed outline (an ellipse drawn round a feature) inside the plot were removed; they are not data. |
| `sibling_plot_type_conflict` | warning | Another panel of this figure with the same printed x and y scales was judged a plot type outside scope; this panel may be the same kind of plot and its series may not be x-y data. |
| `audit_trace_missed` | warning | Curve-like ink in the plot area is not explained by any exported series; a trace may be missing. |
| `audit_trace_stretch_missed` | warning | Curve-like ink continues this series where no points were exported; part of the trace may be missing. |
| `audit_markers_missed` | warning | Symbols of a repeated size in the plot area are not explained by any exported series; a marker series may be missing. |
| `audit_marker_count_low` | warning | More symbols like this series' markers are in the plot than were exported. |
| `audit_points_off_ink` | warning | No ink above the audit's contrast threshold (of the series colour, when it has one) was found near some exported points; the values may be invented or displaced, or the ink may be fainter than the threshold. |
| `audit_points_on_legend_key` | error | Exported points lie on a legend key; legend symbols are not data. |
| `audit_points_in_legend` | warning | Exported points lie inside the legend box. |
| `audit_points_legend_like` | warning | Exported markers sit in a column of symbols with labels right of them, the layout of a legend. |
| `audit_points_on_text` | warning | Exported points sit on text or glyph-like ink. |
| `audit_series_on_frame` | error | The series is a straight line on the plot frame or an axis line, not data. |
| `audit_series_rule_like` | warning | The series is a straight line across the plot at one value, like a grid line or rule. |
| `audit_series_loops` | warning | The series turns back along x many times, as when a trace runs around marker outlines. |
| `audit_series_straight` | info | Note: a continuous curve is a ruler-straight segment at an angle. This can be an arrow, box edge or pointer, or genuinely straight data such as a fit or log M line. |
| `audit_series_zigzag` | warning | The series jumps up and down between neighbouring points many times, as when a trace hugs marker outlines or letters. |
| `audit_series_split` | warning | Two series of the same colour meet end to end; one trace may be split, or a trace changed curves. |
| `audit_series_duplicate` | warning | The series lies on the same ink as another series. |
| `audit_legend_count_mismatch` | warning | Fewer data series were exported than the legend has entries. |
| `audit_error_bar_no_stroke` | warning | Exported error bars have no drawn stroke along them. |
| `audit_ink_mass_unexplained` | warning | A large mass of dense ink in the plot area (overlapping traces, a main peak) is not explained by any exported series. |
| `audit_failed` | warning | The ink audit of this panel raised an error and did not run; its series were not checked by it, so look at the overlay before using them. |
| `tick_label_reading_ambiguous` | warning | The tick labels can be read in two ways that fit the axis equally well (a decimal comma or a thousands separator, or a tick mark read as a minus sign); one reading was kept and both are given in the details. Check the axis. |
| `tick_label_reading_chosen` | info | The tick labels can be read in two ways that fit the axis equally well; the reading was chosen from other evidence in the figure, given in the details. |
| `axis_multiplier_suspected` | warning | A power of ten (or, at the axis end, an offset such as '+1e3') is printed in the axis title or at the end of the axis but could not be read as a scale multiplier; the printed values may be scaled or shifted by it. Values were not rescaled. |
| `axis_title_partly_unread` | warning | Ink continues the axis title on its line but could not be read as a unit or multiplier, so the title may be incomplete; a scale factor printed there (such as x10^3) would be missing. The title is kept as read; the details give what was read of the rest. |
| `secondary_y_promoted` | warning | The only numbered y axis of this panel is the line on the side opposite the usual y axis; it serves as the y axis of every series. A series drawn against an unnumbered scale (such as a detector trace in an overlay) would get values of this axis; check. |
| `vector_markers_overlap` | info | Some markers of this vector series overlap other markers in the figure; their centres come from the PDF drawing, but the overlapping ones (point flag marker_overlap) may be hard to tell apart in the figure. |
| `pdf_damaged` | warning | MuPDF had to repair this PDF or could not load part of its page content (for example a truncated file); figures, text or curves may be missing. See the details for the MuPDF messages. |
| `possible_missing_panel` | warning | The caption names several panels, and a plot-sized graphic on the same page was not included in any figure; a panel of this figure may be missing. |
| `render_resolution_reduced` | info | The figure was rendered below its usual resolution so that the raster stays under the pixel cap; see the details for the resolutions. |
| `values_beyond_labelled_range` | info | Some values of this series lie beyond the smallest or largest labelled tick used in the calibration, so they are extrapolations of it; the points carry x_beyond_labelled_range or y_beyond_labelled_range, and the details say how far. |
| `values_far_beyond_labelled_range` | warning | Values of this series extend beyond the labelled ticks by more than half the labelled span; they rest more on the extrapolated calibration than on printed labels. Check the axis. |
| `ocr_disabled` | info | OCR was not used (switched off with --no-ocr or use_ocr false, or no OCR reader was passed by the calling code); only text embedded in the PDF was read. |
| `marker_evidence_weak` | warning | Fewer than three complete, well-fitted symbols support this measured_marker series, and no legend symbol key of its colour and shape was found; its points may be curve ink (peak tops, crossings, dots of a dotted line) rather than plotted symbols. All its points are flagged low_confidence. |
| `marker_outline_incomplete` | warning | On some symbols of this marker series, ink of the series' colour that is wider than the module accepts for an error bar continues past the fitted symbol outline for more than the symbol's radius. Either the outline covers only part of the symbol (for example a symbol split by a bar drawn across it) or an unusually thick error bar crosses a small symbol; the two are not told apart. No error bar is exported for those symbols (all four arms are left out), their centres may be off, and the points are flagged low_confidence. |

Where the registry text needs a qualifier:

- `occlusion_gap` is also raised on marker series (vector route); the details give
  `n_points_left_out`.
- `values_beyond_labelled_range` and `values_far_beyond_labelled_range` are never raised on
  lattice-calibrated axes or axes with a single-valued labelled range (see "Labelled range").
- `axis_multiplier_not_applied`: for the prefixed-unit form the stated direction is assumed from
  the notation; each flag's `meaning` detail says so.
- `processing_timed_out` and `processing_aborted` occur only in worker-process runs, and only on
  a figure that was in progress; a PDF stopped while its figures were being located gets a
  `document` failure without a flag code (see "One run").

### Point codes

14 codes may appear in the CSV column `point_flags` (`export.POINT_FLAG_MEANINGS`);
each figure's metadata repeats the meanings of the codes it uses:

| Code | Set by | Meaning (export.POINT_FLAG_MEANINGS) |
| --- | --- | --- |
| `overlap` | raster | the traced ink at this point is shared with another trace, or is taller than one stroke, so it may belong to another curve or symbol |
| `apex_corrected` | raster | a peak top or valley bottom: the row was moved from the centre of the ink to its outer edge less half the stroke width |
| `occluded` | raster | ink next to this point is masked (text, legend) or belongs to another series, so the trace may be hidden here |
| `dense_marker` | raster | the trace runs through a band of densely packed symbols or a stroke at least 3 pt thick; the row is the centre of that ink |
| `low_confidence` | raster | weak or truncated ink, a merged or cut symbol, or a point at the plot frame; the value is uncertain |
| `identity_uncertain` | raster | after a contact between curves of one colour that continuity could not resolve, this point may belong to another of those curves (identity is defined from the left start of the trace) |
| `error_bar_not_exported` | raster | a lone bar-like mark on this symbol was not exported as an error bar (see the series flag error_bars_unresolved) |
| `bezier_sample` | vector | computed on a cubic Bezier segment of the PDF path (flattened at equal parameter steps), not a vertex written in the PDF |
| `clipped_at_plot_limit` | vector | where the plot border cuts the drawn line, computed on the line between two PDF vertices |
| `gap_before_clipped` | vector | the drawn path between the previous exported point and this one lies outside the plot or its clip and was left out; do not join the two points |
| `gap_before_hidden` | vector | the drawn path between the previous exported point and this one lies under an opaque shape drawn later (a legend box, an inset) and was left out; do not join the two points |
| `marker_overlap` | vector | the symbol of this marker overlaps the symbol of another marker in the figure (their boxes intersect); its centre comes from the PDF drawing, but in the figure it may be hard to tell apart |
| `x_beyond_labelled_range` | pipeline | x lies beyond the smallest or largest labelled tick used in the x calibration (by more than half a pixel): an extrapolation of the calibration |
| `y_beyond_labelled_range` | pipeline | y lies beyond the smallest or largest labelled tick used in the calibration of the series' y axis (by more than half a pixel): an extrapolation of the calibration |

## Real figures: what the corpus looks like

These facts come from inspecting the PDFs during development (carried over unchanged from the
design document of the development phase, a summary written by a person; they were not
re-checked for this document, because the PDFs and census files were not opened). Any module
touching these situations must handle them or flag them. Most papers named are development
papers; `[319]`, `[265]` and `[335]` are `holdout_touched` (assigned to the hold-out but used
during development, `validation/gold/split.json`).

- Most figures in the 11 test PDFs are embedded rasters of 200-600 DPI, often JPEG. A minority are
  fully vector, for example `[306]` page 5 (curves stored as chains of 699-segment paths, split
  across three paths per curve, with glyphs drawn as outlines so there is **no text layer**) and
  Full-Set `[251] Trathnigg2005` page 5.
- 62 of 323 corpus PDFs are page scans, often with a noisy hidden OCR text layer. 8 have no text
  at all. Scans can be skewed and dirty.
- Critical diagrams have log or linear molar-mass y axes, sometimes with few labels: `[319]`
  Fig. 6 labels only 10000 and 100000 with minor ticks between; Full-Set `[246]` Fig. 1a prints
  only one label (10000) plus minor ticks.
- Chromatograms often have no y tick labels ("Detector response (a.u.)"), overlaid colours,
  dashed or dotted traces, stacked traces with offsets, text inside the plot, inner ticks.
- Decimal commas (`[246]` Fig. 2), secondary axes (`[289]` Fig. 3), broken or repeated axes
  (Full-Set `[80]` Fig. 2), log axes printed as 10^4 with superscripts (often read as "104"),
  multi-panel layouts, legends inside, outside or only in the caption, rotated y titles.
- Census traps: labels that do not sit on their ticks (`[319]` Fig. 6, `[251]` Fig. 1), rounded
  repeating labels (`[265]`), non-arithmetic labels on evenly spaced ticks (`[284]` Fig. 5),
  sub-panels (A)-(D) sharing one frame (`[282]`, `[301]`, `[335]`), locale mixing (`100,0`,
  `1.000,0`, `1,000.0`), axes drafted 0.4-0.8 degrees out of true in scans, zero printed as a
  dash, reversed axes, broken y axes with clipped peaks (`[306]` Fig. 6), plot-internal clutter
  (fraction-cut lines, callouts, arrows, tables, insets, structures), hidden-line artefacts in
  scans, Excel-style dense marker bands, series identities only in the caption, and tables that
  contradict figures.

## Census and split (validation/gold)

`validation/gold/census_*.json` holds an independent visual reading of real figures (271 figures
according to the development design document): axis titles, printed tick labels, panels, series,
classes, and values printed in the same paper. It was written by a model reading rendered pages,
not by a domain expert, and only part of it has been cross-checked. Agreement with it is
agreement with a model-made reference, not accuracy against ground truth.

`validation/gold/split.json` splits the PDFs into `dev` (17), `holdout` (7) and
`holdout_touched` (4: assigned to the hold-out but used in tests and design notes). Only `dev`
PDFs may be used for tuning or debugging. `holdout_touched` results are reported separately and
never as out-of-sample. Every measurement quoted in this document is in-sample.

## Benchmark and scoring (benchmark/)

`generate.py` makes reference PDFs with known truth (seeded, matplotlib): chromatograms, critical
diagrams, calibration curves, secondary axes, multi-panel figures, markers with error bars, fits
through markers, in several styles, delivered as vector PDF and as rasters at 150, 300 and 600 DPI
(PNG and JPEG) and scan-like renderings. `truth/<case_id>.json` stores axes, ticks, scales, series
and the expected class, and `errbar_end_visible` per bar end (true when the cap shows outside the
marker, false when it lies inside the marker's filled outline, null without a bar or when the end
cannot be placed on a log axis).

`evaluate.py` runs the pipeline and compares it with the truth. Points of its scoring that a
reader of its reports needs:

- `case_not_refused` (formerly `case_ok`) is lenient; `case_strict_ok` requires no defect at all.
- Curves are compared as y(x): exported points are cut into runs at point codes starting with
  `gap_before` and at raster gaps, sorted by x within each run, and never joined across runs.
- A visible truth bar end that is not reported is an infinite error and the strict defect
  `error_bars`; a hidden end is not required (`errbar_hidden_ends_unreported`); a bar end reported
  where the truth draws none is invented (`errbar_invented_ends`, strict defect
  `error_bars_invented`, aggregate `errorbar_none_invented`); a truth end that cannot be placed on
  a log axis is neither required nor scored.
- Census reference rows report the span tolerance on log axes, and on linear axes of a log10
  quantity, in decades and as percent of the value: 2 % of a span of D decades is a factor
  `10**(0.02*D)` on the value (about 20 % over four decades), so "within 2 % of span" there is not
  2 % accuracy.
- Census measures are named for what they count: `tick_labels_any_reading` and
  `axis_titles_text_close` (lenient), `tick_labels_intended` and `axis_titles_parts_exact`
  (strict).
- The hold-out guard rejects files under `src/` or `tests/` whose name or text names a hold-out
  paper.

## Known limitations

Recorded by the owners and checkers of repair rounds 5 to 8 (and, where marked, earlier), and
checked against the frozen code where the code could show it. Examples name development papers
(in-sample). None of these was measured for frequency unless a number is given.

### OCR and text

- The thresholds that compare OCR confidence were tuned on Tesseract and not retuned for RapidOCR.
- RapidOCR alone loses lone '1' tick labels; the minus sign of small negative exponents is fragile
  in both engines.
- Under `tesseract_rapid_titles`, when RapidOCR returns words for a title strip that axes then
  rejects (for example a lone title letter beside a panel label), the title is lost even if
  Tesseract would read it (`[306]` Fig. 3 panel a, y title "m"). The fallback uses only psm 7.
  Which engine read each title is counted but not written to the outputs. The effect of the
  fallback across the development census was not measured in the repair round.
- The title strip stops at the tick-mark column, so a title's last glyph beyond it can be lost
  without a flag (`[28]` Fig. 3 under `combined`: "Signal Intensit"); in the Tesseract path a
  second upright title line is not joined (`[28]` Fig. 3: "Signal").
- Header detection in vector legends depends on OCR: a group header word dropped by the
  confidence filter is applied in part, with no flag.

### Figure location

- An uncaptioned plot covering less than 0.35 of a page, followed by body text, with its caption on
  the next page, is not paired: it stays unnumbered and the caption is reported as unplaced.
- A page without a caption and with fewer than `free_min_paths` (25) drawings is never laid out: a
  plot drawn as one or a few compound paths disappears without a record.
- The side-panel join needs the panel to lie under the caption's span; under a one-line caption
  shorter than a wide multi-panel figure the outer panel is left out (flagged
  `possible_missing_panel`, possibly recorded as `masthead_band`). `possible_missing_panel` does
  not check adjacency, so a masthead can trigger it.
- `masthead_band` can swallow a real plot whose caption was lost; such regions appear only in the
  manifest, not in `failures.csv`.
- One tall OCR token chained with body text inflates the size of several text lines, which feeds
  the em-based layout thresholds.
- `pdf_damaged` counts MuPDF messages, which depends on how often pages were parsed.
- Not checked: the 64 Mpx render cap on a real render; the effect of rotated-text handling on real
  rotated scans; Roman-numeral or German caption labels; RapidOCR determinism with
  `intra_op_threads=-1`; a hung real Tesseract. The Windows job object for Tesseract children
  does not exist on other platforms, where an orphaned child finishes its image and exits.

### Axes, calibration and multipliers

- `[284]` Fig. 10 panel 2: values ten times too large, flagged `tick_label_power_of_ten_suspected`
  but not corrected (OCR of decimal points and of the y title). Recorded in round 5.
- `[318]` graphical abstract: the multiplier "(×10³)" is flagged but not recovered (the superscript
  3 is read as "°").
- The decimal mark can still be decided by numbers beside a legend frame line that are collected
  as tick labels (info flag only).
- The prefixed-unit form (`(10^3 g/mol)`) is read literally by assumption; a careless
  `D (10^7 cm2/s)` meaning 10^-7 would be read the wrong way (the panel still goes to review through
  `axis_multiplier_not_applied`, whose registry text does not mention the assumption). This form
  was tested only at parser and axis level, not end to end through the pipeline (in the generated
  vector case the text `10^4 g/mol` is read glued, so no multiplier is read).
- A spaced unit-only title with a count in its denominator (`g / 1000 mL`) is read as a decided
  ratio (value factor 1000, quantity `g`, unit `mL`), while `g/1000 mL` without spaces is kept
  whole: the result depends on spacing.
- Glued in-bracket factors (`M (10^3g/mol)`, vector text `10^−3g/mol`) are not read; only
  `axis_multiplier_suspected` is raised. Additive offsets (`+1e3`) are only flagged.
- Title parsing quirks with no effect on values: `Mn (×10^3, g/mol)` gives quantity `Mn ( , g/mol)`
  and no unit; `V/1000 mL` and `h / 100 cm` stay whole as the quantity; `V / mL`, `h / cm` give
  quantity null and the whole title as unit; `Intensity / 1000 counts` gives quantity
  `Intensity counts`; the reason text for `Mw (10^3 /mol)` says the factor is not printed directly
  before the unit.
- `secondary_y_promoted`: a series drawn against an unnumbered left scale gets values of the right
  axis (warning only).
- A copied calibration does not get `broken_axis` from its source, so a copy taken from one piece
  of a repeated axis row is not sent to review for that flag. In a chained title inheritance the
  same multiplier can be stated twice on the receiving axis.
- Not investigated: label-centre ticks offset for labels with a leading minus; how often a false
  log title from OCR noise meets power-of-ten labels.
- How often `values_far_beyond_labelled_range` and the round-5 axis warnings make panels doubtful
  was not measured in the repair rounds.

### Raster series

- Line style is computed over the whole trace, including `identity_uncertain` points.
- Dashed curved peaks crossed by another dashed curve gain identity doubt (the 36-column window is
  not scaled with resolution). On a steep dashed flank near an apex, a few unflagged points lay
  7-14 px off the curve in a test drawing.
- Legend labels: `[306]` Fig. 7 panel a, curve s6 is unlabelled (`label_ambiguous`) instead of
  "10.0"; `[28]` Fig. 9, s4 carries the garbled label "710 690 cmv!" with no series-level label flag,
  the full label "Gram - Schmidt P3 /PB 17300 10:1" is not recovered, and the Chemigram series stay
  unlabelled; `[359]` Fig. 5, small genuine marker sets get `marker_evidence_weak`.
- `[306]` Fig. 7 p4: the square series is missing, and a triangle overlapping a circle is assigned
  to the circle series (flagged `series_identity_doubtful` only).
- Error bars:
  - A real bar wider than 0.4 of the symbol's equal-area diameter is dropped, all four arms removed,
    with `marker_outline_incomplete` and every point `low_confidence`.
  - Bar losses without `error_bars_unresolved` remain: capped horizontal bars of unequal lengths and
    uncapped horizontal bars are never accepted; bars on 12 pt symbols whose shape is uncertain are
    lost. In the round-7 grid of generated cases, 13 cases lost a drawn bar without that flag
    (the grid's table: OK 97, lost with the flag 5, lost without it 13; r7/raster_verify).
  - Spurious `error_bars_unresolved` on series without bars (ink of another series, outline misfits
    of pentagons and sideways triangles).
  - Triangle arm lengths carry the triangle's position offset; the offset was measured only for
    matplotlib at 300 dpi with a 1.1 pt edge.
  - Lone-bar extents in `error_bars_unresolved` details are in pixels, not data units.
- Bars hidden under filled markers are not visible and are not reported.

### Vector series

- Partly transparent occluders (opacity below 0.9) dim a line but are not flagged.
- A series hidden completely by an opaque shape is dropped with no record.
- The row band of 2.5 row spacings used for unpaired legend label rows has no stated reason; a
  header placed in the label column can be merged as a second line of a label.

### Classification

- The rules changed in repair rounds 5 to 8 were measured only on development data (in-sample).
- No wavelength role or UV-spectrum subtype: a UV spectrum with `λ (nm)` ends as other/xy with low
  evidence, or U7 with a unit-only `nm` title.
- A comb of mass-spectrum peaks passes the trace test; without MS wording for the panel, a comb on a
  `Mass (Da)` axis with chromatogram wording is a chromatogram (R6).
- Correct labels lost to doubt (uncertain, not wrong): with panel letters unread, wording in one
  caption clause does not decide (`[246]` Fig. 7a-c, `[284]` Fig. 9b); `[223]` Fig. 8 is U6 (no
  response axis); a y title read as a lone "%" gives U6; an LAC series sharing less than half the
  SEC series' log M range gives U1; kinetics wording in one clause gives U5; an SEC chromatogram
  whose text mentions MALDI of fractions gives U4; a genuine critical diagram on a bare time axis
  whose caption says "polymerized" gives U5.
- With panel letters read, a caption whose markers follow the descriptions gives each panel the
  wrong clause (ends in U1/U3 with a conflict).
- Single-paper rules are kept and labelled in DEFINITIONS section 5. D6 still decides when slopes
  are measured but show no contrast and are not SEC-only. Unit-less number ranges in legends still
  count as a varied condition.
- Borrowed roles: "own trace" means any `continuous_curve` series, including a monotonic line or a
  curve on a secondary axis; titles inherited by axes.py are exempt; a U9 panel loses the
  conflicts and notes of the blocked decision; repeated tick values count as own evidence (a
  judgment call); the bar-chart clause has no test. A secondary y axis never borrows a role, so
  the borrowed-role check covers the primary x and y roles only.
- The R6 conflict text is exercised only by unit tests.

### Ink audit

Blind spots from its review (`export.AUDIT_STATEMENT`): a trace that hops onto another curve; missing
dashed or dotted traces; traces or points under a legend (the legend box is masked); dense rows of
small markers read as text; steep peak flanks and curve ends classed as straight and not reported as
lost; no check on the overall share of unexplained ink; ink fainter than its contrast threshold. A
real legend marker taller than 1.2 lines of its legend text (for example a 30 px key beside an
18 px one-line label) is ignored by the points-on-key check. The straight-line exemption and this
legend-key rule were checked on synthetic tests and on one real figure (`[318]` Fig. 2, a
development paper); their effect across the development census was not measured.

### Runs, outputs and census tooling

- In-process runs (`--in-process`, library `workers=1` without `isolate`, benchmark and census with
  one worker) have no time limits and no crash protection. The start-up cost of a worker process
  on real papers was not measured.
- After a failed write the figure crop stays on disk and in `summary.csv`.
- `census_report.md` does not say whether the split of a rescored run was checked (only the log
  and `split_checked` do). `census_run.json` is written before the run, so a reused folder of
  another split that is interrupted can hold mixed outputs under the new record.

### Benchmark scoring

- Curve metrics assume curves single-valued in x. Bar visibility ignores inverted axes and is
  purely geometric (no resolution margin). Bars on extra or unmatched found markers count as
  invented. The "do not join" rule keys on point codes starting with `gap_before`.
- The named-series reference comparison covers few values (34 on the development census), because
  legend labels rarely match census names exactly. Per-part title rates can blame the wrong part
  (`T (°C)` against `T (C)`).
- The thresholds (1 % of span, 0.9 hit fraction, 0.10 pairing ceiling, 2 % span reference
  tolerance, 0.87/1.15 falsification factors) are justified in comments but not checked against an
  external standard.
- The hold-out guard does not inspect parametrize marks on methods of test classes.

### Open requests of the first repair round (not re-checked against the frozen code)

An interior grid line must not become a panel axis; x-only panels with no y axis line returned no
panels (`[232]` Fig. 7, `[251]` Fig. 7, `[47]` Fig. 3, `[80]` Figs. 3-4); `_x_only_vertical_range`
stopped at the first blank band (`[301]` Fig. 2); tick values were not cross-checked against each
other (`[201]` Fig. 16 inset read as "880000"); doubled glyphs in the text layer were not removed at
the source; raster_series found no markers in `[359]` Fig. 5.

## Optional vision-model cross-check (added after the freeze)

This section describes `chromfig vlm` as built in the working copy after the freeze (design:
`docs/superpowers/specs/2026-11-13-vlm-cross-check-design.md`; plan:
`docs/superpowers/plans/2026-11-13-vlm-cross-check.md`). Where it and the code differ, the code is
right. The new commands were used once, on 2026-11-14, on the frozen development run: `chromfig vlm
bundle` and `chromfig vlm apply` on the workstation, and the new job script on the cluster. The
stage has not been run on hold-out papers, and its only numbers are
in-sample and rest on references made by models (`docs/VALIDATION.md`, section 12). The stage only
flags. Every text of the model is data shown to the user; none of it
enters an exported field.

### Files

| file | role |
| --- | --- |
| `vlm/__init__.py` | constants: `READER_PROMPT_VERSION` (`reader-d5e013603974`), `CHECKER_PROMPT_VERSION` (`checker-8485fdfaba2b`), `STATEMENT_OF_LIMITS`, `PAYLOAD_PINNED` (SHA-256 of 11 job files taken from the pilot kit: ten byte for byte, `model_params.sh` with corrected comments); `job_payload()`, `load_job_module(name)` (loads a job module without writing bytecode). Standard library only. |
| `vlm/site.py` | reads the site file; renders `job/job.slurm` from `job.slurm.template` and `job/site.env` |
| `vlm/bundle.py` | `chromfig vlm bundle`: figure selection, summary text, downscaled copies, manifest, bundle id |
| `vlm/answers.py` | reads the job's answers (archive or folder), checks provenance, judges each answer record |
| `vlm/compare.py` | compares the reader's answer with the run; turns the checker's answer into flags and texts |
| `vlm/vlmflags.py` | registry of the vision-model flag codes (`VLM_FLAG_DEFINITIONS`), separate from `flags.py` |
| `vlm/apply.py` | `chromfig vlm apply` and `chromfig vlm remove` |
| `vlm/job/` | the cluster job folder (payload), see below |
| `cli.py` | sub-commands `vlm bundle`, `vlm apply`, `vlm remove` (the only edit to frozen `cli.py`) |
| `review_page.py` | the cross-check block on each card and a filter, only for a run with `vlm/vlm_manifest.json` |

`pyproject.toml` declares the payload as package data of `chromfig.vlm`. `chromfig.vlm` and its
modules import no `matplotlib`, `pymupdf`, `scipy` or `chromfig.benchmark` (plan, Global
Constraints); `bundle.py` uses Pillow, `compare.py` uses `chromfig.textparse.parse_tick_label`.

### The bundle (`bundle.py`)

Input: a run folder with `summary.csv`. Rows are taken in file order; `--pdf` selects rows whose
`pdf_file` or `output_dir` is named, `--figure` rows whose figure id is named. A row is skipped, with
its reason in the manifest's `skipped` list, when it is the `document` row of a failed PDF or when its
metadata file or figure image is missing. Two selected rows that give the same figure id are refused
before anything is written. The output folder must not exist or must be empty.

- **Figure id**: the PDF's output folder name with every run of characters outside `[A-Za-z0-9.]`
  replaced by `_` and leading or trailing `_` removed, then `__`, then the figure key
  (`[201] Ahmed2009` and `p005_fig02` give `201_Ahmed2009__p005_fig02`). The manifest names the
  PDF folder and figure key of every id; an id is never parsed back.
- **`figures/<id>/`**: `crop.png` and, when the run has one, `overlay.png` (byte copies of the run's
  files); for each long side in (1024, 1536, 2048) that is smaller than the image, a downscaled copy
  `crop_<side>.png` / `overlay_<side>.png` (RGB, Lanczos); `summary.txt` (UTF-8, LF).
- **`summary.txt`**: what the pipeline exported, in the pilot kit's format (`make_bundle.py`):
  status and reason, figure class, and per panel its printed label, class, state and inset parent;
  per axis the title, unit, scale, first and last labelled tick value and how many were read,
  calibration method and ticks used, multiplier; per series its type, secondary axis, label, colour
  (nearest of 19 named colours and its hex value), line and marker style, number of points, x and y
  ranges, and "NOT in the data file" for a series that is not in the data CSV (or when no CSV was
  written); the legend text read; the flag codes of the panel and of the figure. The checker's
  client leaves out the flag lines when it builds the request.
- **`manifest.json`** (LF, indent 1): `bundle_version` (`"2"`), `chromfig_version`,
  `run_config_hash` (from `run_manifest.json`), `run_folder`, `prompt_versions`, `bundle_id`,
  `variant_long_sides`, `n_figures`, `n_overlays`, `papers`, `skipped`, and per figure `id`,
  `paper`, `pdf_stem`, `figure_key`, `printed_label`, `figure_number`, `is_scheme`, `page`,
  `caption`, `status`, `crop` and `overlay` (file, width, height, SHA-256, bytes and the same for
  each variant; `overlay` is null without one), `summary` (file and SHA-256) and
  `source_metadata_sha256`.
- **Bundle id**: SHA-256 of the compact ASCII JSON of the sorted list of `[figure id, SHA-256 of
  crop.png, SHA-256 of overlay.png or "none", SHA-256 of the summary text]`. The downscaled copies
  are not part of it, because their bytes depend on the imaging library's version. The bundle name
  is `bundle_` and the first 12 characters of the id.
- **`job/`**: every payload file except `fake_server.py` (a test server) and any bytecode; with
  `--site`, also `job.slurm` and `site.env`, both LF. Nothing else from the run is copied: no PDF,
  no CSV, no metadata file.

Site file (`site.py`): `KEY=value` lines; blank lines and `#` comments ignored; read as UTF-8 with
an optional BOM. Keys and defaults: `PARTITION`, `GPU_REQUEST`, `ROOT`, `MODEL_REVISION`,
`SERVER_BASE_PYTHON` required; `CPUS` 8, `MEMORY` 64G, `TIME_LIMIT` 01:30:00, `NICE` 100,
`MODEL_ID` Qwen/Qwen3.8-27B-FP8, `HF_HOME` `<ROOT>/hf`, `SHARDS` 4, `CLIENT_PYTHON`
/usr/bin/python3. Every value must match `[A-Za-z0-9._/:@%+=,-]+`; `ROOT` must start with `/`;
`SHARDS` is 1 to 99; an unknown key, a key given twice, a line without `=` or a missing required key
is refused (`SiteError`, exit status 2). `site.env` sets each value only if the submission
environment has not set it (`: "${NAME:=value}"` and `export NAME`).

### The cluster job (`vlm/job/`)

`run_stages.sh` runs three stages in one Slurm job: `smoke` (reader and checker on `SMOKE_N` = 5
figures with an overlay, one request at a time; a refusal or invalid answer stops the job, exit 10),
`reader` (every figure) and `checker` (every figure: crop first, then overlay, and the summary
without the flag lines). The reader gets the crop only and no caption. Every request: temperature 0,
seed 1234, images at most 1536 px on the long side, max tokens 8192, thinking switched off. The
reader and checker stages run `SHARDS` client processes in parallel and merge their summaries; a
stage part gets two passes, and figures still without a valid answer are listed in
`provenance/<job id>/missing_<mode>.txt` with the reason. A resubmitted job skips finished stages
and every figure with a valid answer. The vLLM server (0.19.1, environment built on node-local disk
from `vllm0191_cu129.lock`) is started inside the job on 127.0.0.1; the option sets are in
`model_params.sh`, and the two `_ctx12k` fall-back sets (client max tokens 5120) are not tried,
so that answers made with two output limits never mix. Exit codes 0, 143 (time limit; resubmit),
10, 11, 12, 5, 6, 7 and 2 are listed in `job/README.md`. The packed archive
`results/packed/answers_<job id>.tar.gz` holds `reader/`, `checker/` and `provenance/<job id>/` of
every job so far; in its text files the root folder becomes `<root>` and user and account names
that form a whole folder name in a path become `<user>`, except in `bundle_manifest.json`,
`bundle_id.txt`, `prompt_versions.txt`, `kit_sha256.txt`, `requests.tsv` and `missing_<mode>.txt`,
which `apply` needs unchanged.

Payload bytes. The 11 files in `PAYLOAD_PINNED` (`vlm_client.py`, `merge_shards.py`,
`smoke_report.py`, `fake_server.py`, `model_params.sh`, `start_server.sh`, `vllm0191_cu129.lock`,
the two prompts and the two answer schemas) are checked by a test against these hashes; ten of them
are byte copies of the archived kit (`validation/vlm_pilot/kit`), and `model_params.sh` is the kit's
file with further comment edits (see below). A prompt version is a hash of the prompt's bytes. Six of them have CRLF line ends:
`smoke_report.py`, `fake_server.py`, `prompts/reader_prompt.txt`, `prompts/reader_schema.json`,
`prompts/checker_prompt.txt` and `prompts/checker_schema.json` (`fake_server.py` is not copied into
a bundle, so five CRLF files reach the cluster). The pinned bytes win over the LF rule; every other
file of the folder is LF, and `.gitattributes` marks the folder `-text`. Of the files that
`kit_sha256.txt` of the three pilot jobs lists, the shipped prompts, schemas, `vlm_client.py`,
`merge_shards.py`, `smoke_report.py`, `start_server.sh` and `vllm0191_cu129.lock` have the hashes
recorded there. `model_params.sh` does not: the pinned file (`2ec70084...`) differs from the copy the
pilot jobs ran (`215f7fe3...` in their `kit_sha256.txt`) and from the archived kit copy in
`validation/vlm_pilot/kit` (`487efa70...`). The differences are in comment lines only: a copy with
the hash `215f7fe3...` (kept in the build's temporary working folder) and the pinned file have
identical lines once full-line comments and blank lines are removed (checked 2026-11-14), so the
option sets, model id and revision and sampling values are those that ran. `run_stages.sh` and
`server_env.sh` are rewritten from the kit's files, and `job_records.py` and `job.slurm.template`
are new; none of these four ran in the pilot. All four ran on the cluster for the first time in the
development run of 2026-11-14 (`docs/VALIDATION.md`, section 12).

### Reading and judging the answers (`answers.py`)

The answers are an archive (`.tar`, `.tar.gz`) or its unpacked folder. Every member name must match
one of the patterns of the job's own files (`reader/` or `checker/` answer files, run logs,
`UNIT_DONE`, `shards/`, and `provenance/<job id>/...`), with no absolute path, `..`, backslash or
drive letter; every member must be a regular file or folder (no link or device; in a folder, no
symbolic link or reparse point). An archive is checked completely before anything is extracted
(with `tarfile`'s `data` filter where Python has it). Then, as a whole:

- every job's `provenance/<job id>/bundle_id.txt` must name the same bundle;
- every job's `prompt_versions.txt` must equal the shipped prompt versions;
- every job's `bundle_manifest.json` must be byte-identical, and its `bundle_id` must equal
  `bundle_id.txt`;
- `missing_<mode>.txt` of every job is read in job order (a later job's line wins) and dropped for
  figures that do have an answer file; `*.json.tmp` (unfinished writes) and `run_summary_*.json`
  are not answers;
- the last line of the newest job's `job_status.txt` is kept: when it does not start with
  `all stages done`, `apply` prints a warning and writes it into `vlm_report.md`.

Any failure here refuses the whole set (`AnswersError`, exit status 2, nothing written).

Per figure and role, `judge` decides whether an answer record may be used; the first failed check
wins:

1. no answer file: `no_answer` (with the job's reason when the figure is in `missing_<mode>.txt`);
2. the record's `id` or `mode` is not this figure and role: `rejected`;
3. the prompt version is not the shipped one: `rejected`;
4. not the shipped setup (checker: `summary_without_flags` and `checker_with_crop` both true; reader:
   no caption): `rejected`;
5. the request does not list the images it sent, or one of them has a SHA-256 that is not the
   figure's crop, overlay or one of their downscaled copies: `rejected` ("answer made from other
   images");
6. status `ok_with_warnings` and the kept attempt is missing or ended at the length limit:
   `rejected` ("answer cut off at the length limit");
7. any status other than `ok` or `ok_with_warnings`: `rejected`;
8. the parsed answer fails the shipped answer schema (validated with the client's own validator):
   `rejected` with the first error;
9. otherwise `applied`; the kept attempt's consistency warnings (and "status ok_with_warnings") are
   recorded.

### Applying (`apply.py`)

Before anything is written: the bundle id is computed again from the run as it is now, for the
figures of the answers' manifest, by the same computation as `bundle`; a missing file or a different
id refuses the answers ("the run changed since the bundle was made"). If the run already holds an
earlier application (`vlm/vlm_manifest.json`), it is replaced: a metadata file that was changed
after that application and still holds the block refuses the new application (run `remove` first);
otherwise the earlier additions are taken out first (not on `--dry-run`).

A metadata file is changed only if serializing its parsed content the way the pipeline does
(`json.dumps(..., indent=2, ensure_ascii=False, allow_nan=False)` plus a newline, in the file's own
line ends: CRLF when it contains CRLF, else LF) gives back its exact bytes. Otherwise the figure is
counted as `rejected` ("metadata file is not in the pipeline's format; not changed") and the file is
left alone. A figure is `checked` = `yes` when at least one part was applied, `rejected` when none
was and one was rejected, else `no_answer`; a checked figure with one part not applied, or with a
panel that could not be paired, is "checked only in part".

Write order: `vlm/vlm_manifest.json` (with the SHA-256 of every metadata file before the change and
the list of files to be written) first, then the metadata files, then the per-figure records,
`vlm_summary.csv` and `vlm_report.md`, then the manifest again. Every file is written through
`<name>.tmp` and `os.replace`. No file `apply` writes carries a time stamp of its own.

The block `vlm_cross_check` (one new top-level key of the metadata): `checked`, `parts` (per role
`state`, `reason`, `warnings`), `verdict`, `flags` (code, severity, scope, place, message,
details), `differences` (one sentence per compared item that disagrees), `unpaired`,
`checker_findings` (`problems`, `series_captured`, `wrong_type`, `axis_problems`,
`panel_problems`), `provenance` (bundle id, prompt versions, job ids, answers file name, model
named in the requests), `limits` (the statement of limits) and `record`. The full record
`<PDF folder>/vlm/<figure key>.json` (indent 1, LF) holds `figure_id`, per role the judgement, the
answer record as the job wrote it and the parsed answer, `comparison` (every item: place, what,
pipeline value, model value, agree: true, false or null for not compared) and `flags`.
`vlm_summary.csv` and `vlm_report.md` are described in the README.

### Pairing and comparison (`compare.py`)

The reader's plot panels are its panels whose `plot_kind` is not `scheme_or_drawing` or `table`.

- **Panel count**: number of the run's panels against the number of the reader's plot panels.
- **Pairing**: by printed letter (lower-case, letters and digits only) when every plot panel of the
  reading and every panel of the run has one and the letters are unique on each side; only equal
  letters pair. Otherwise by box overlap: the reader's box (fractions of the crop) is scaled by the
  crop's width and height and compared with the run panel's `bbox_px` by intersection over union;
  pairs are taken greedily from the largest overlap, never below 0.3. Nothing is forced: each
  unpaired panel is named ("not paired ..., nothing compared") in the block, the report and the page.
- **Series count** (paired panel, only when the panel was exported and a data CSV exists): the
  reader's series except those of kind `fitted_line`, against the run's series of type
  `continuous_curve` or `measured_marker` that are in the CSV.
- **Axes** (x, y, and secondary y, when both sides have the axis): the title, compared only when
  both read one: normalized to lower-case `[a-z0-9%]`, close when the `difflib` ratio is at least
  0.8 (the census evaluation's `title_agreement`); the scale, compared when the run has `linear` or
  `log10` and the reader `linear` or `log`; the tick values: every value the run's calibration used
  (`used_in_fit`) must be within a relative 1e-6 (floor 1e-12) of a value parsed from the reader's
  tick labels by `parse_tick_label`, compared only when both sides have values. A title read only by
  the model is recorded in the block (info flag); it never replaces the run's title.
- **Series labels**: each exported series with a label must have the same normalized label as the
  legend label of one of the reader's series in the paired panel.
- **Checker**: its verdict and named problems are turned into flags independently of each other: a
  problem the checker names raises its flag whatever its verdict. Only missing series, non-data
  series, bad traces and label problems raise flags; its axis problems, panel problems, other
  `wrong_type` entries, "unsure" answers on whether all series were captured and its free-text
  `problems` are recorded as text in `checker_findings` only, without a flag.

The text and number rules are restated from the census evaluation (`benchmark/evaluate.py`) so that
`compare.py` stays light; a test keeps them equal.

### Vision-model flags (`vlmflags.py`)

They live only in the `vlm_cross_check` block and the `vlm/` records, never in the pipeline's flag
lists, and share no code with `flags.py`. `info` is context; `warning` asks for a human look and
makes `review_either` yes.

| code | severity | raised when (registry text) |
| --- | --- | --- |
| `vlm_checker_flagged` | warning | The vision-model checker judged the figure as needing review or wrong (verdict `needs_review` or `wrong`). |
| `vlm_series_count_differs` | warning | The vision-model reader counts a different number of data series in this panel. |
| `vlm_missing_series` | warning | The vision-model checker names a data series that was not exported (one flag per named series; one flag for a panel with `all_series_captured` "no", or the panel id `unexported`, when no series is named). |
| `vlm_false_series` | warning | The vision-model checker says an exported series is not data (`non_data_exported`, or `wrong_type` with `should_be` `not_data`). |
| `vlm_trace_problem` | warning | The vision-model checker reports a bad trace for an exported series. |
| `vlm_label_problem` | warning | The vision-model checker reports a wrong or missing label for an exported series. |
| `vlm_series_label_unseen` | info | An exported series label is not among the labels the vision-model reader gives its series (not measured in the pilot). |
| `vlm_tick_values_differ` | warning | A tick value used in the calibration is not among the values the vision-model reader read. |
| `vlm_scale_differs` | warning | The vision-model reader reads a different axis scale (linear against log). |
| `vlm_axis_title_differs` | warning | The pipeline and the vision-model reader both read an axis title and the texts are not close. |
| `vlm_panel_count_differs` | warning | The vision-model reader sees a different number of panels. |
| `vlm_axis_title_seen` | info | The pipeline read no axis title; the vision-model reader read one (shown in the cross-check block only). |

### What is never changed

`apply` and `remove` never change a data CSV, an existing key or value of a metadata file,
`summary.csv`, `report.md`, `failures.csv`, `run_manifest.json`, a figure crop or overlay, or
`review.html` (`chromfig review` rewrites the page when asked). The pipeline's `review_recommended`, flag lists and counts keep meaning the pipeline's
own doubt. No gap is filled from the model. `remove` takes the block out of each metadata file that
holds it, checks the restored bytes against the SHA-256 stored at `apply`, deletes exactly the files
listed in the manifest, then the manifest, and removes emptied `vlm` folders. A file that does not get
its hash back is named with both hashes (exit status 1); the manifest is kept only while a listed
file exists but cannot be read.

### Review page

When `vlm/vlm_manifest.json` exists, each card gets a block "Vision-model cross-check" and the page a
filter with the states `flagged` (checked, a warning flag), `partly` (checked, no warning, but a part
not applied or a panel not paired), `silent` (both parts applied, every panel paired, no warning) and
`unchecked`. A silent card says "The vision model raised nothing. This is not a verification." only
when the verdict is `ok` and there is no flag and no checker finding, otherwise "The vision model
raised no warning flag. This is not a verification."; a partly checked card names what was not looked
at. The block of every checked figure, and the page header once, carry the statement of limits (the
block of an unchecked figure gives only the reason). Model text is escaped like every other text of the
page. Without the manifest the page is the frozen page; a test compares it byte for byte with a page
written by the frozen code.

### Regression guard (`tests/test_vlm_regression.py`)

Three tests, each skipped unless its environment variables are set:

1. `test_stage_leaves_the_frozen_benchmark_run_byte_identical` (`CHROMFIG_FROZEN_BENCH`): copies the
   frozen benchmark run, bundles it, applies synthetic answers made by a test helper (not model
   answers), removes them, and requires every file of the copy to equal the frozen run.
2. `test_frozen_source_files_keep_their_hashes` (`CHROMFIG_FROZEN_SRC_HASHES`): every file of
   `validation/freeze/src_hashes.sha256` except `cli.py` and `review_page.py` has its frozen hash.
3. `test_benchmark_rerun_with_the_new_code_gives_the_frozen_outputs` (`CHROMFIG_FROZEN_BENCH` and
   `CHROMFIG_RERUN_BENCH`): runs `chromfig benchmark` with the current code, the frozen run's seed
   and OCR engine, and compares every data CSV byte for byte and every metadata file and
   `run_manifest.json` as parsed JSON without the keys in `LOCATION_KEYS` (paths and clock times,
   found by diffing two runs of the same code).

Their results are in `docs/VALIDATION.md`, section 12.

### Not verified

- The stage on hold-out papers: no hold-out figure has been shown to the model.
- Any accuracy of the stage. For the development papers there are in-sample numbers only, against
  references made by models (`docs/VALIDATION.md`, section 12).
- The new commands and the job script beyond one run: they were used once (`bundle` and `apply` on
  the workstation; the job script on the cluster, development bundle, two jobs, the first stopped by
  its time limit and continued by the second). The job's other
  ways of stopping (a failed smoke stage, a server environment that cannot be built, a server that
  does not start or stops answering) have not run on a cluster; the tests run the job script against
  stub programs only.
- Reuse of the server environment by a later job on the same node (`job/README.md`, a comment in
  `job/server_env.sh`): in the development run the second job, on the same node as the first, built
  it again (237 s and 230 s). Another comment in `server_env.sh` says that the node folder in `/tmp`
  is wiped after the job.
- The provenance scrub beyond that run: in the packed answers written by job 300980, which hold the
  answers and the provenance of both jobs, the account name of the cluster occurs in no file
  (searched on 2026-11-21). The archive that job 300978 packed when it was stopped stayed on the
  cluster and was not searched. That is one cluster and one account.
- The wording of the stage's sentences has not been read by the owner (final fix report of the build).
