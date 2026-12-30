# Validation of the frozen chromfig pipeline

> **Note for this repository.** This document was written in the development repository of
> ChromFig and is reproduced unchanged below this note. Where it says "the repository", it means
> that development repository. The paths `validation/...` and `docs/superpowers/...` that it cites
> name records that are kept there and are not part of this repository;
> [GUIDE.md](GUIDE.md#reproducing-the-validation) says what they are. The working records that it
> cites only by name (for example `STATUS.md`) are not part of this repository either.

This report describes what was measured on the deterministic chromfig pipeline as frozen on 2026-11-13
(`validation/freeze/FREEZE.md`; git commit 1b826d8). Sections 1 to 11 cover only that frozen code.
The optional vision-model cross-check (`chromfig vlm`), built after the freeze, is not part of it;
section 12 says what is and is not measured for it.

Primary sources, archived in the repository (byte copies of the files the numbers were taken from):

- `validation/frozen_runs/<run>/`: `census_report.md` and `census_results.csv` of the six census runs
  (`census_dev_tess`, `census_dev_rapid_titles`, `census_holdout_tess`,
  `census_holdout_rapid_titles`, `census_holdout_touched_tess`,
  `census_holdout_touched_rapid_titles`; `tess` is the default reader, `rapid_titles` the optional
  reader) and `benchmark_report.md` and `benchmark_results.csv` of the two benchmark runs
  (`bench_tess`, seed 20261108; `bench_seed20261114`);
- `validation/frozen_runs/gate.log` and `validation/frozen_runs/chain.log`;
- `validation/frozen_runs/qa/reviews_reserved.json` and `reviews_holdout.json` (the two blind
  reviews);
- `validation/vlm_pilot/results/` (the pilot's reports, metrics, packed answers and provenance);
- `validation/vlm_stage/results/` (the development run of the vision-model stage: the packed answers,
  the files that `chromfig vlm apply` wrote, the scoring reports and metrics, and the state of the
  cluster read on 2026-11-20).

Not archived, and cited below only by name: the pipeline output folders of these runs (with their
`summary.csv` and `run_manifest.json`), the scripts `gate.py`, `chain.ps1` and `blind_review.js`,
the reviewers' digests `holdout_digest.json` and `reserved_digest.json`, the log of the failed seed
(`bench_seed20261113.log`; its error is quoted in `validation/freeze/FREEZE.md`), the recount script
`recount_reviews.py` with its output, and the lead's working log `STATUS.md`. They were in a temporary
working folder when this report was written. A list of the source file of every number was made while
drafting this report and is not in the repository.

Three words are used in a fixed sense:

- **In-sample**: the material was looked at while the rules and thresholds of the pipeline were written
  and repaired. Scores on it are optimistic.
- **Out-of-sample**: the material was not opened during development.
- **Agreement**: agreement with a reference that a model made (the census). This is not accuracy against
  ground truth. Only the synthetic benchmark has ground truth.

## 1. What was measured and what was not

### Limits (read first)

- **No ground truth on real papers.** On research papers, the only references are (a) the census, a
  visual reading of each figure by a model, partly cross-checked by other models, and (b) values printed
  in the same paper. Both are evidence, not truth. No value on a real figure was compared
  with the underlying experimental data.
- **The out-of-sample set is small.** It is 7 papers with 57 census figures (121 census panels). It was
  measured once. Its numbers carry a large uncertainty that was not estimated: no interval was computed,
  and the independent unit is the paper (7), not the figure.
- **The out-of-sample set is not fully independent.** The text of two of the seven papers ([276], [49])
  was read as a wording source for the classification definitions. The list of difficulties in
  `docs/DESIGN.md` was compiled from the census of all 28 papers, hold-out included (notes in
  `validation/gold/split.json`).
- **Four papers that were meant for the hold-out were used during development.** They are reported
  separately (section 6.4) and are not out-of-sample.
- **Coordinates on real figures were checked only by spot checks.** Independent reviewer agents
  compared 164 exported values (six reserved development papers) and 150 (hold-out papers) with their own
  readings of the printed axes. The only other check is the census comparison with values printed in the
  paper (sections 5 and 6.1). It pairs each printed value with the nearest marker, apex or trough of any
  series, so it can agree by chance; on the hold-out only 34 of 70 printed values could be compared.
- **The reviewers are models.** The blind visual reviews were done by model agents, one per group of
  papers, with no second reviewer per figure. Their verdicts were not cross-checked.
- **The synthetic benchmark is in-sample for the kinds of figure.** Even with a new seed, the generator
  draws the same recipes that were used during tuning. Its scores do not transfer to papers.
- **Not measured**: accuracy of exported curves on real figures against digitized ground truth; run-to-run
  variation (each configuration was run once); behaviour on papers outside polymer chromatography; any
  OCR reader other than the two named below; figures from a fresh, never-used sample of papers (planned,
  then dropped for budget; STATUS.md, 2026-11-13 20:09).

### What was measured

| measurement | material | in- or out-of-sample | reference |
|---|---|---|---|
| synthetic benchmark, seed 20261108 | 134 generated figures | in-sample (cases and kinds) | ground truth from the generator |
| synthetic benchmark, seed 20261114 | 134 generated figures | new data, in-sample kinds | ground truth from the generator |
| census, default reader | 17 development papers, 171 figures | in-sample | census (model reading) |
| census, optional reader | same | in-sample | census |
| census, both readers | 7 hold-out papers, 57 figures | out-of-sample (limits above) | census |
| census, both readers | 4 "touched" papers, 43 figures | NOT out-of-sample | census |
| blind visual review | 6 development papers, 62 exported figures | in-sample papers, figures never reviewed | reviewer agents |
| blind visual review | 7 hold-out papers, 60 exported figures | out-of-sample | reviewer agents |
| vision-model pilot | 176 figures of the development papers | older pipeline output; not the frozen code | census and an earlier review |
| `chromfig vlm` commands (section 12) | synthetic runs and the frozen benchmark run, synthetic answers | tests only | expected behaviour of the code |
| `chromfig vlm` stage, one run on the cluster (section 12) | 176 figures of the 17 development papers, output of the frozen pipeline | in-sample | census, and the blind review of six development papers |

### Main results in one paragraph

On the seven hold-out papers the pipeline located every census figure (57/57). It agreed with the census
on the class of 86 of 121 panels (71.1 %, against 93.9 % on the development papers), recovered 1091 of
1242 printed tick labels (87.8 %, against 96.1 %) and gave the census number of data series on 41 of 99
panels (41.4 %, against 42.2 %). The blind reviewers judged 43 of the 60 exported hold-out figures to have
major defects or worse (major defects, wrong, or wrongly rejected), and 33 of 62 on the six reserved
development papers (in-sample papers whose figures had not been reviewed before). In the reviewers' value
checks, which are spot checks they chose themselves, the median error was 0.15 % of the axis span on
hold-out papers (n = 150; 139 within 1 %) and 0.07 % on the reserved development papers (n = 164; 155
within 1 %); the few large errors came from structural faults. In the reviewers' reports the errors that
matter are structural (lost series, false series, merged series, wrong axis or panel). Of the 231 defects
reported on the 60 hold-out figures, 12 were critical: wrong numbers exported without any warning flag.

## 2. The material

### 2.1 Synthetic benchmark

The benchmark draws figures with matplotlib from recipes in `chromfig.benchmark.generate`, renders them
as vector, outlined-vector, raster and scanned PDFs, runs the pipeline, and scores the output against the
known truth. Each run has 134 cases. The benchmark report states its own scope:

> "The scores are specific to this generator. They are not an estimate of accuracy on figures from
> papers" (benchmark_report.md, both seeds).

Three definitions from the report are needed to read section 4:

- `case_strict_ok`: 1 if the case has no defect at all (curve RMSE <= 1 % of span and curve hit fraction
  >= 0.9; markers all found and within 1 % of span; error bars right; class, panels, series count and
  types, scales and ticks exact; nothing extra).
- `case_not_refused`: 1 if the pipeline did not report the figure as failed or unsupported; it "says
  nothing about correctness".
- `curve_rmse_pct_span`: RMSE "over the covered part only, % of y span; read it with curve_coverage and
  curve_hit_fraction". Log axes are measured in log10.

### 2.2 Papers and the census

The census covers 28 papers: 17 development papers, 7 hold-out papers and 4 "touched" papers
(`validation/gold/split.json`). The split is per PDF and stratified by source style (split.json,
"description").

How the census was made, as far as the project files record it (`docs/DEFINITIONS.md`, section 5):
it is "model-read by one annotator". A blind second reading of a seeded sample of 40 of the 171
development figures found no value error; 8 items in 5 figures depended on how a field is defined. "Both
second readers are also models, so a shared misreading would not appear." The census also classifies
comparable plots inconsistently in places (DEFINITIONS.md gives examples).

Why the census is evidence and not ground truth, in the words of every census report: "The census is a
visual reading by a model and only partly cross-checked. Reference values are evidence, not ground
truth." Further limits of the census comparison, from the same reports:

- It has no tick positions, so "positions of ticks are not checked".
- Tick precision counts values used in the fit that match no census label; "a census that lists only
  some labels lowers it".
- Exported figures that match no census figure are an upper bound on extra figures, because "the census
  may not list every figure".
- Reference values are numbers printed in the same paper. Each is compared with "the nearest
  marker, apex or trough of any series on that axis. With many candidates this agrees by chance." Each
  row therefore carries a chance rate (the same procedure on the printed value multiplied by 0.87 and
  1.15). A hit rate is evidence of accuracy only as far as it exceeds its chance rate.

The touched papers. An adversarial review on 2026-11-10 found that four papers assigned to the hold-out
had been used during development (split.json notes):

- [319] c5py00278h: inspected at the start; Fig. 6 is a design case; real-PDF tests of figure location,
  OCR and calibration use it.
- [323] 10.1016j.chroma.2016.03.008: inspected at the start; a figure-location test compared the locator
  with its census figure numbers.
- [335] 10.1021acs.macromol.9b01779: inspected at the start; same test; named in DESIGN.md as an example
  of stacked offset traces.
- [265] Trathnigg2010: a tick-label trap from its census entry was written into DESIGN.md.

They were moved to a split `holdout_touched`, which "must never be reported as out-of-sample".

The remaining seven hold-out papers are [272] Hiller2009, [276] Deshmukh2023, [385] Mass2008,
[49] Pasch1993, [60] Pasch1996, [61] Pasch1994, [294] Malik2008. split.json records two limits on them:
[276] and [49] were read as wording sources for DEFINITIONS.md, "so the classification of these two
papers is not fully independent of the rules"; and the trap list in DESIGN.md "was compiled from the
census of all 28 papers, hold-out included".

## 3. The freeze and the order of events

What is frozen: every file under `src/chromfig` (26 files), with SHA-256 hashes in
`validation/freeze/src_hashes.sha256`. The SHA-256 of that list is
`c6769568fadfeb1d147b09700017067610d44b2835d3be624a19671347fa71b7`. Test suite at the freeze
(FREEZE.md): main environment 2132 passed, 0 failed, 9 skipped; RapidOCR environment 2137 passed,
0 failed, 4 skipped. Software versions are in `validation/freeze/environment.txt` (Python 3.14.2,
matplotlib 3.11.2, numpy 2.5.4, rapidocr 3.10.0 in the second environment, Tesseract
v5.3.4.20240503).

Checks made for this report: the SHA-256 of `src_hashes.sha256` is the value above, and each of the 26
source files in commit 1b826d8 has the hash in the list (26 of 26 equal).

Two record discrepancies:

- FREEZE.md says "The project is not under version control at this point". The frozen state was
  committed after the freeze, as 1b826d8 (2026-11-13 06:02:45 -0600).
- The Tesseract line of `environment.txt` was added after the commit, from a run manifest of the frozen
  development census. The committed copy lacks it; the working copy has it.

The measurement plan was recorded before any hold-out paper was opened (FREEZE.md, "What is measured").
It named seed 20261113 for the second benchmark. That seed failed inside the benchmark generator (below),
so the next integer, 20261114, was used, as the chain script `chain.ps1` (not archived) prescribes.

The gate. Before the hold-out, `gate.py` (not archived) checked the development results for a gross failure. Its
limits were written on 2026-11-13 (file time 14:25), after the seed-20261108 benchmark (05:51) and the
default-reader development census (06:02) had finished, and before the two runs it checks. The limits sit
well below the pre-freeze results. All seven checks passed (`validation/frozen_runs/gate.log`):

| gate check | limit | result |
|---|---|---|
| census (optional reader): figures located | >= 165 | 171/171 |
| census: panel classification | >= 270 | 291/312 |
| census: axis titles close (lenient) | >= 450 | 493/545 |
| census: tick labels recovered | >= 2150 | 2263/2356 |
| benchmark seed 20261114: not refused | >= 130 | 134/134 |
| benchmark: strictly correct | >= 55 | 79/134 |
| benchmark: figure class correct | >= 120 | 131/134 |

Order of events on 2026-11-13 (times CST, UTC-6; from FREEZE.md, file times, `validation/frozen_runs/chain.log`
and the git commit):

| time | event |
|---|---|
| 03:15 | freeze recorded |
| 05:51 | benchmark, seed 20261108, finished |
| 05:52 | benchmark, seed 20261113: failed in the generator, no pipeline run |
| 06:02 | development census, default reader, finished; commit 1b826d8 at 06:02:45 |
| 06:11 | development census with the optional reader stopped after 8 of 17 PDFs; its log ends with "Tesseract failed (exit 3221226091)" and "(exit 3221225794)", which the lead's log reads as Windows shutdown codes (STATUS.md, 14:26 entry); folder kept as `census_dev_rapid_titles_interrupted_0611` and discarded |
| 14:25 | `gate.py` written; measurement chain started at 14:25:54 |
| 14:26-14:40 | blind review of the six reserved development papers |
| 19:08 | the log of the chain's development census with the optional reader ends after 14 of 17 PDFs, with workers that "ended unexpectedly" and the same "Tesseract failed (exit 3221225794)" line as the 06:11 run; folder kept as `census_dev_rapid_titles_interrupted_1113_1923` and discarded. The lead's log does not name this folder; its 20:09 entry records that background runs die when the lead's session stops, and that the chain was restarted at 19:23:41 |
| 19:23:41 | chain restarted |
| 19:49:44 | development census, optional reader, finished |
| 19:58:22 | benchmark, seed 20261114, finished; gate passed |
| 20:08:01 | hold-out census, default reader, finished |
| 20:10:34 | touched census, default reader, finished |
| 20:20:13 | hold-out census, optional reader, finished |
| 20:24:09 | touched census, optional reader, finished; chain end |
| after 20:08 | blind review of the hold-out output (reviews file written 20:24) |

Both discarded runs were development runs with the optional reader. No hold-out run was interrupted or
repeated: each of the four hold-out runs appears once in chain.log, with exit status 0. The hash check
above shows that the committed code equals the freeze list; it cannot show by itself that the working
files were unchanged while the runs were made. The lead's log records the rule "NO edit under
src/chromfig until the hold-out is measured" (STATUS.md, 05:45 entry), and every run reports chromfig
0.1.0.

The failure of seed 20261113. The generator stopped while drawing the recipe `gradient_profile`:

```
File ".../src/chromfig/benchmark/generate.py", line 362, in _nice_step
    magnitude = 10.0 ** math.floor(math.log10(raw))
ValueError: expected a positive input, got -inf
```

It was reached from `_chrom_panel` and `_signal_axis` (line 531, `_nice_step(limits[1] - limits[0], 5)`),
after numpy warnings at lines 349 and 351 ("overflow encountered in power", and at line 351 also
"invalid value encountered in divide"; `bench_seed20261113.log`, not archived). The axis range of that
drawn case was computed as -inf, after the overflow. The generator is part of the frozen code. It was not changed: the defect is
recorded here and remains in the frozen generator. It affects which seeds can be drawn, not the pipeline.

## 4. Results on synthetic figures

Ground truth is known here. Both runs used the frozen code and the default reader. Seed 20261108 is
in-sample in every sense. Seed 20261114 has new data, noise and layouts but the same kinds of figure, so
the report calls it "out-of-sample for the drawn data only, not for the kinds of figure".

| measure (n) | seed 20261108 (development) | seed 20261114 (new) |
|---|---|---|
| cases | 134 | 134 |
| not refused | 134 | 134 |
| strictly correct (no defect at all) | 76 | 79 |
| figure class correct (134), mean | 0.978 | 0.978 |
| panel class correct (175), mean | 0.983 | 0.977 |
| series count correct per panel (168), mean | 0.929 | 0.893 |
| series type correct (446), mean | 0.989 | 0.973 |
| scale correct (300), mean | 0.997 | 0.997 |
| all tick values correct per axis (292), mean | 0.897 | 0.918 |
| curve hit fraction (243 truth curves), mean | 0.915 | 0.895 |
| curve coverage (243), mean | 0.906 | 0.895 |
| curve RMSE, % of span, median over covered part (243) | 0.0846 | 0.0842 |
| curve RMSE, worst finite, % of span | 14.9 | 9.63 |
| truth curves with no found partner (RMSE inf) | 5 | 5 |
| marker recall (203), mean | 0.935 | 0.918 |
| marker precision, mean (n) | 0.979 (205) | 0.965 (203) |
| marker position error, % of span, median (203) | 0.0394 | 0.027 |
| no error bars invented, mean (n) | 0.99 (203) | 1 (198) |

Strictly correct cases by delivery (fraction of cases):

| delivery (cases) | seed 20261108 | seed 20261114 |
|---|---|---|
| vector (46) | 0.913 | 0.935 |
| vector, text outlined (16) | 0.688 | 0.812 |
| raster (48) | 0.354 | 0.354 |
| scan (24) | 0.25 | 0.25 |

Most common defects (cases with the defect; a case can have several), seed 20261108 / 20261114: marker
recall 27 / 26, ticks 23 / 17, series count 11 / 18, curve hit fraction 14 / 16, series extra 10 / 14.

Reading. Every case is processed (none refused), but only 76 and 79 of 134 are free of every defect.
Vector figures are mostly exact; raster and scanned figures are mostly not. The median curve RMSE over
the covered part is below 0.1 % of the span. The worst paired curves cover only a small part of the truth
curve and lie within tolerance on a small part of it (in the list of worst curves of seed 20261108,
coverage goes down to 0.147 and hit fraction to 0.0589). The two seeds differ by a few cases on most
measures (strictly correct 76 and 79 of 134; series count wrong on 12 and 18 of 168 panels), which shows
how much the score depends on the particular drawn cases. Neither seed says anything about papers.

## 5. Results on development papers (in-sample)

17 papers, 171 census figures, 312 census panels. The pipeline was tuned while looking at these papers.
Both runs used the frozen code. Rates are agreement with the census.

| quantity | n | default reader (Tesseract) | optional reader (`tesseract_rapid_titles`) |
|---|---|---|---|
| figures located | 171 | 171 | 171 |
| panel count per figure | 148 | 140 (0.946) | 140 (0.946) |
| panel classification | 312 | 293 (0.939) | 291 (0.933) |
| series per panel, chromatograms | 147 | 70 (0.476) | 70 (0.476) |
| series per panel, critical diagrams | 35 | 25 (0.714) | 25 (0.714) |
| series per panel, all classes | 282 | 119 (0.422) | 120 (0.426) |
| tick labels recovered (recall) | 2356 | 2263 (0.961) | 2263 (0.961) |
| tick values in the fit that are printed labels (precision) | 2222 | 2218 (0.998) | 2218 (0.998) |
| axis titles: quantity, unit, multiplier and log all exact | 545 | 393 (0.721) | 410 (0.752) |
| axis titles: text similarity >= 0.8 (lenient) | 545 | 464 (0.851) | 493 (0.905) |
| axis scales agree | 581 | 549 (0.945) | 549 (0.945) |

Classification (default reader). Census chromatogram panels: 143 chromatogram, 2 uncertain,
2 unsupported. Critical diagrams: 26 critical diagram, 9 uncertain. Calibration curves: 4 other,
2 uncertain. Other: 101 other, 2 uncertain, 19 unsupported, 2 no output. No panel received a wrong
decided class; every disagreement is an `uncertain`, `unsupported` or missing output. The report does
not say how agreement is counted; the frozen scoring code does (`benchmark/evaluate.py`, `_label_agrees`,
and `benchmark/census_classify.py`, `expected_label`): a census calibration curve is expected as `other`,
and `unsupported` (a refused figure) agrees with an expected `other`. So 19 of the 293 agreements are
panels the pipeline refused (143 + 26 + 4 + 101 + 19 = 293).

Reference values printed in the papers (default reader):

| correspondence | values | compared | within 5 % of value | chance rate | median % diff |
|---|---|---|---|---|---|
| explicit | 131 | 118 | 104 | 0.212 | 0.393 |
| strongly implied | 342 | 333 | 306 | 0.198 | 0.305 |

Status of the 176 exported figures (summary.csv): partial 140, unsupported 28, digitized 5, failed 3.
The pipeline's review flag (`review_recommended`) is set on 126 of them.

Reading. The data-series count agrees with the census on fewer than half of the panels (119 of 282).
This is the weakest measure even in-sample, and it matches what the reviewers saw: series are lost,
split, merged or invented (section 7).

## 6. Results on the hold-out papers

### 6.1 Out-of-sample: seven untouched papers

Measured once with each reader, after the gate. 57 census figures, 121 census panels. Default reader
(primary) next to the development result with the same reader:

| quantity | development (in-sample) | hold-out (out-of-sample) | change, percentage points |
|---|---|---|---|
| figures located | 171/171 (1.0) | 57/57 (1.0) | 0 |
| panel count per figure | 140/148 (0.946) | 44/50 (0.88) | -6.6 |
| panel classification | 293/312 (0.939) | 86/121 (0.711) | -22.8 |
| series per panel, chromatograms | 70/147 (0.476) | 27/59 (0.458) | -1.9 |
| series per panel, critical diagrams | 25/35 (0.714) | 4/11 (0.364) | -35.1 |
| series per panel, all classes | 119/282 (0.422) | 41/99 (0.414) | -0.8 |
| tick labels recovered (recall) | 2263/2356 (0.961) | 1091/1242 (0.878) | -8.2 |
| tick precision | 2218/2222 (0.998) | 1071/1091 (0.982) | -1.7 |
| axis titles all parts exact | 393/545 (0.721) | 142/195 (0.728) | +0.7 |
| axis titles: unit exact | 464/545 (0.851) | 151/195 (0.774) | -7.7 |
| axis titles: multiplier with sign exact | 507/545 (0.93) | 165/195 (0.846) | -8.4 |
| axis titles close (lenient) | 464/545 (0.851) | 158/195 (0.81) | -4.1 |
| axis scales agree | 549/581 (0.945) | 189/220 (0.859) | -8.6 |

Classification on the hold-out (default reader). Census chromatogram panels (59): 46 chromatogram,
1 other, 9 uncertain, 3 no output. Critical diagrams (11): 4 critical diagram, 6 uncertain, 1 no output.
Calibration curves (4): 1 other, 2 uncertain, 1 unsupported. Other (47): 23 other, 13 uncertain,
11 unsupported. One panel received a wrong decided class (a chromatogram called "other"); the remaining
disagreements are `uncertain` or missing output. By the scoring rule of section 5, 12 of the 86
agreements are panels the pipeline refused as `unsupported` (11 census "other", 1 calibration curve),
and the calibration curve called `other` also counts as agreement (46 + 4 + 1 + 1 + 23 + 11 = 86).

Reference values printed in the hold-out papers:

| correspondence | values | compared | not compared (reasons) | within 5 % of value | chance rate |
|---|---|---|---|---|---|
| explicit | 21 | 12 | 9 (panel not matched 4, y not calibrated 5) | 12 | 0.0833 |
| strongly implied | 49 | 22 | 27 (dense curve samples only 13, no digitized series 13, y not calibrated 1) | 20 | 0.0909 |

The 12 explicit values all agree within 5 % (median difference 0.0474 % of the value), well above their
chance rate. But fewer than half of the printed values could be compared at all.

Status of the 60 exported hold-out figures (summary.csv): partial 47, unsupported 9, failed 4,
digitized 0. The review flag is set on 49. Three exported figures match no census figure.

### 6.2 How much worse

In plain terms, on papers it had not seen the pipeline:

- still found every figure;
- agreed with the census class on fewer panels: about 7 in 10 against more than 9 in 10. The loss is
  almost all to `uncertain` and missing output, not to wrong classes (1 wrong decided class in 121 panels);
- read about 1 in 8 printed tick labels wrongly or not at all, against about 1 in 25;
- gave an axis scale that does not agree with the census on about 1 in 7 axes, against about 1 in 18;
- matched the census number of series on critical diagrams half as often (4 of 11 against 25 of 35;
  11 panels is a very small sample);
- matched the number of series on chromatogram panels about as often as on development papers, which is
  less than half the time in both;
- left no figure with status `digitized`.

Axis titles were read about equally well when all parts are required (72.8 % against 72.1 %).

### 6.3 The optional reader on the hold-out

| quantity | default reader | optional reader |
|---|---|---|
| axis titles close (lenient), of 195 | 158 | 162 |
| axis titles all parts exact, of 195 | 142 | 139 |
| axis titles: multiplier exact, of 195 | 165 | 170 |
| tick labels recovered, of 1242 | 1091 | 1099 |
| panel classification, of 121 | 86 | 86 |
| series per panel, of 99 | 41 | 41 |
| axis scales, of 220 | 189 | 189 |

Section 8 compares this with the development gain.

### 6.4 The four touched papers (NOT out-of-sample)

43 census figures, 71 census panels. These papers were used in tests and design notes during
development. Their numbers are reported for completeness and must not be read as out-of-sample.

| quantity | default reader | optional reader |
|---|---|---|
| figures located | 43/43 | 43/43 |
| panel count per figure | 34/38 | 34/38 |
| panel classification | 60/71 | 61/71 |
| series per panel, chromatograms | 9/38 | 9/38 |
| series per panel, critical diagrams | 5/8 | 5/8 |
| series per panel, all classes | 23/63 | 23/63 |
| tick labels recovered | 573/629 | 573/629 |
| axis titles all parts exact | 107/131 | 113/131 |
| axis titles close (lenient) | 115/131 | 121/131 |
| axis scales agree | 127/132 | 127/132 |

With the default reader one census "other" panel was classed as a chromatogram (a wrong decided class).
Reference values: explicit 29 of 34 within 5 %, but the chance rate is 0.765, so this row is weak
evidence of accuracy; strongly implied 38 of 46 compared within 5 % (chance rate 0.239). Status of the
44 exported figures: partial 35, unsupported 6, failed 2, digitized 1; review flag set on 36. These
papers were not visually reviewed.

## 7. Blind visual reviews

### 7.1 Method

Reviewer agents (one per group of papers, three groups per set) opened the figure crop and the overlay of
every exported figure, zoomed into regions, compared exported values with the printed axes, and reported
defects. They were told not to open the census, earlier reviews, the PDFs or the pipeline's source code
(`blind_review.js`, not archived). They judged each figure on the scale `good`, `minor_defects`,
`major_defects`, `wrong`, `correctly_rejected`, `wrongly_rejected` (the scale also allows
`not_checked`; no figure received it). Defect severity:

- critical: "wrong numbers are exported with no flag that warns of it";
- major: "a real series lost or a false series exported, wrong axis title or wrong class, or wrong
  numbers that are flagged";
- minor: "small tracing errors, one missed marker in many, an unnecessary flag".

Two sets were reviewed, both on the frozen code with the default reader:

- **Reserved development papers**: [203], [221], [232], [251], [282], [301]. These are in-sample papers,
  but they were never reviewed and never used for tuning. 62 exported figures; 59 overlays opened.
- **Hold-out papers**: the seven papers of section 6.1. 60 exported figures; 52 overlays opened (8
  figures without an overlay were judged from the crop).

The counts below were recomputed from the two reviews files
(`validation/frozen_runs/qa/reviews_reserved.json`, `reviews_holdout.json`) with a recount script,
`recount_reviews.py` (not archived, like its output `recount_output.txt`). The review flag of each
figure was taken from the run's summary.csv; it equals the value the reviewers reported for all 122
figures.

### 7.2 Verdicts per figure

| verdict | reserved development (62) | hold-out (60) |
|---|---|---|
| good | 9 | 3 |
| minor defects | 17 | 8 |
| major defects | 31 | 32 |
| wrong | 2 | 8 |
| wrongly rejected | 0 | 3 |
| correctly rejected | 3 | 6 |
| seriously wrong (major, wrong or wrongly rejected) | 33 (53 %) | 43 (72 %) |
| good or minor | 26 (42 %) | 11 (18 %) |

### 7.3 The review flag against the verdicts

| | reserved development | hold-out |
|---|---|---|
| seriously wrong figures with the review flag set | 30 of 33 | 40 of 43 |
| good-or-minor figures with the review flag set | 15 of 26 | 7 of 11 |

Seriously wrong figures without the flag:

- reserved: [251] Fig. 4 (major defects; status digitized); [232] Fig. 4 (wrong; status digitized);
  [301] Fig. 2 (major defects; status failed);
- hold-out: [49] Figure 6 (wrongly rejected; status failed); [60] Figure I (wrong; status unsupported);
  [385] Figure 5 (major defects; status partial; a whole panel's two traces dropped).

The flag is set on most seriously wrong figures, but it is also set on more than half of the good-or-minor
figures. Among unflagged figures, 3 of 16 (reserved) and 3 of 11 (hold-out) were seriously wrong; among
flagged figures, 30 of 46 and 40 of 49. Of the five
development figures with status `digitized` (all five are in the reserved set), the reviewers judged
three good, one major defects ([251] Fig. 4) and one wrong ([232] Fig. 4); none of the five carries the
flag.

### 7.4 Defects

| | reserved development | hold-out |
|---|---|---|
| defects reported | 164 | 231 |
| minor (flagged by the pipeline) | 84 (43) | 84 (50) |
| major (flagged) | 74 (47) | 135 (85) |
| critical (flagged) | 6 (0) | 12 (0) |

Critical defects carry no flag by definition. The most common major or critical types:

| type | reserved | hold-out |
|---|---|---|
| missing series | 11 | 32 |
| trace identity error (series jumps or merges curves) | 7 | 17 |
| classification wrong | 3 | 17 |
| trace coverage gap | 6 | 12 |
| false series on text or drawing | 28 | 11 |
| axis title wrong | 3 | 8 |
| false series, other | 3 | 7 |

### 7.5 Every critical defect

Reserved development papers (6):

1. [203] Fig. 8: sharp apexes truncated in the exported curves (for example a printed apex of 0.655
   exported as 0.574), without a point flag.
2. [232] Fig. 4, s3: y error bars exported that do not exist; they are the dashes of the series' own
   connecting line. Status digitized, review flag false.
3. [282] Fig. 4, panel p3: an inset spectrum with its own axis mapped onto the main ppm axis (exported
   5.50-6.53 ppm; true peaks at about 6.15-6.45 ppm).
4. [301] Fig. 1, panel p1: an FTIR x axis with two scales fitted with one linear segment; every point
   left of 2000 cm-1 is compressed.
5. [301] Fig. 5, panel A, s4: a spike on the frame of an annotation rectangle becomes the series
   maximum.
6. [301] Fig. 9, panel A, s6: an annotation arrow exported as a continuous curve.

Hold-out papers (12):

1. [49] Figure 5, panel p2: the inset's critical-diagram curve exported as a chromatogram series,
   calibrated with the chromatogram's x axis.
2. [60] Figure 4, panel p1: one panel spans parts (a) and (b), so (a)'s markers are calibrated with
   (b)'s x axis (a marker read as 4.77 mL is exported as 4.48 mL).
3. [60] Figure 4, panel p2: a point on the legend key "PMMA" exported as data.
4. [60] Figure 5, panel p2, s4: two chromatograms (solid and dashed) merged into one series.
5. [61] Fig. 2: two calibration curves merged into one series; the upper solid curve left untraced
   (small in magnitude: about 2-3 s on a 150 s span).
6. [272] Figure 6, panel (a), s1: a series that follows the dashed curve, then the solid curve, then the
   dashed tail again.
7. [276] Fig. 4, panel (b), s5: legend text traced and exported as a curve.
8. [294] Fig. 6: a marker of one series exported as part of another series.
9. [385] Figure 8, s2: the frame of the legend box exported as a curve with molar masses.
10. [385] Figure 12, panel p1: contour outline and an annotation ellipse exported as curves.
11. [385] Figure 12, panel p1: log tick labels "1*10^3", "1*10^4", "1*10^5" read as linear 3, 4, 5 in
    g/mol; the exported x values are log10 M labelled as g/mol.
12. [385] Figure 12, panel p2: the same as item 10 on the second panel, with the exponent labelled g/mol.

### 7.6 The reviewers' value checks

For each check the reviewer read a feature (an apex, a marker, a curve end) from the printed axis and
compared it with the exported CSV value. The error is |CSV - reading| as percent of the axis span (last
labelled tick minus first). On a log axis it is |log10 CSV - log10 reading| as percent of the span in
decades. An axis was treated as log when the pipeline's metadata gives a log scale or the reviewer's note
on that axis says log. Checks with a non-positive value on a log axis cannot be expressed in decades and
are listed separately.

| | reserved development | hold-out |
|---|---|---|
| checks reported | 165 | 153 |
| without both values (left out) | 0 | 2 |
| non-positive value on a log axis (left out, listed below) | 1 | 1 |
| checks scored | 164 | 150 |
| median error, % of span | 0.067 | 0.155 |
| 90th percentile, % of span (linear interpolation) | 0.28 | 0.80 |
| within 1 % of span | 155 | 139 |
| over 2 % of span | 7 | 9 |

Checks over 2 % of the span:

- reserved: [301] Fig. 1 two-scale axis (11.8 %); [282] Fig. 4 inset (8.0 %); [203] Fig. 8 truncated
  apexes (7.25, 7.08, 6.75 %); [203] Fig. 6 apex (4.4 %); [203] Fig. 7 a value that belongs to another
  curve, flagged doubtful (2.03 %);
- hold-out: [385] Figure 12 exponent exported as g/mol (228 %); [276] Fig. 7b axis rescaled by a factor
  of 10 through consistent tick misreads (105 %); [294] Figs. 3 and 4 secondary-axis composition series
  exported in primary-axis units (80.4 and 85.5 %; flagged secondary_assignment_uncertain, per the
  reviewers); [385] Figure 1 panel p1 molar mass off by a factor of about 3 (46.5 %); [294] Fig. 1 two
  series on a wrong frame or quantity (39.9 and 16.9 %); [385] Figure 2 (2.5 %); [385] Figure 7, a
  value on a hatch box edge instead of the apex (2.1 %).
- left out: [232] Fig. 4 s3, an invented error-bar end of 109.2 where no bar is printed; [385] Figure 1
  panel p1, a negative molar mass (-30298) exported where the reviewer reads 20000.

Difference from the lead's digest. For the hold-out set, n, median, within-1 % and over-2 % equal the
digest (`holdout_digest.json`, not archived); its 90th percentile is 0.833, which is what the "higher"
percentile rule gives on the same 150 values (0.80 with linear interpolation). For the reserved set the
digest gives 154 within 1 %, 9 over 2 % and a 90th percentile of 0.333 (median 0.067, n 164); no
percentile rule gives 0.333 on the recounted values, so the digest scored some values differently. The
lead's log (STATUS.md, 14:40) names "two [221] points" among its checks over 2 %. The likely cause, an
inference that was not confirmed, is that two checks on [221] log axes were scored on a linear scale; on
the log10 scale of the pipeline's metadata all five [221] checks on log axes are under 0.1 %. This report
uses the recount.

What the checks show and do not show. They are spot checks chosen by the reviewer, mostly on series that
were found. Most are on series that follow the right curve; the checks that land on a structural fault
(another curve, a secondary axis, a misread scale) give the large errors listed above. They do not
measure how often series are lost or false; that is in sections 7.2-7.4.

## 8. The optional reader

`tesseract_rapid_titles` reads axis titles with RapidOCR first and uses Tesseract for everything else
(frozen `cli.py` help text). Gain over the default reader:

| measure | development (in-sample) | hold-out (out-of-sample) | touched (not out-of-sample) |
|---|---|---|---|
| axis titles close, items gained | +29 of 545 | +4 of 195 | +6 of 131 |
| axis titles all parts exact, items gained | +17 of 545 | -3 of 195 | +6 of 131 |
| tick labels recovered, items gained | 0 of 2356 | +8 of 1242 | 0 of 629 |
| panel classification, items gained | -2 of 312 | 0 of 121 | +1 of 71 |

The in-sample title gain (5.3 points of the lenient measure) shrank to 2.1 points out-of-sample, and the
strict title measure got slightly worse. The default reader stays the default.

## 9. The vision-model pilot

On 2026-11-12 and 2026-11-13 a local vision-language model, Qwen/Qwen3.8-27B-FP8 (served by vLLM 0.19.1
on one GPU of the university cluster, thinking switched off), was tried in two roles
(`validation/vlm_pilot/README.md`; reports and metrics archived in `validation/vlm_pilot/results`):

- **Reader**: from a figure crop, a structured reading of panels, axis titles, units, scales, tick
  labels and series. It never estimates data values and produced no coordinates.
- **Checker**: from the crop, the overlay and a text summary of the export, a verdict per figure
  (`ok`, `minor_issues`, `needs_review`, `wrong`).

What it was scored against matters:

- The pilot scored the output of an older pipeline version (merge1), not the frozen code. Its
  "current pipeline" column is that older version.
- The reader was scored against the census of the 17 development papers only. No hold-out paper was
  shown to the model.
- The checker was scored against an earlier blind review (114 figures of 11 development papers, on the
  older output), and on 192 control figures with known injected or real defects.
- The pilot's own "tuning" and "heldout" parts are a split of the development figures for prompt tuning
  (seed 20261110), not the census hold-out.

Reader against the census, temperature 0 (all 171 census figures answered). The counts are on the
items that were scored for both the reader and the older pipeline (the report's table "Paired,
answered items only", part "all"; "tick labels recovered" is the lenient measure, any reading of the
label):

| measure | model reader | older pipeline |
|---|---|---|
| axis titles close, of 545 | 534 | 458 |
| tick labels recovered, of 2356 | 2328 | 2232 |
| axis scales, of 581 | 569 | 544 |
| series count per panel, of 282 | 257 | 115 |
| panel count per figure, of 150 | 142 | 141 |

On all census items the reader had 543 of 554 axis titles, 2345 of 2373 tick labels, 579 of 593
scales, 257 of 282 series counts and 150 of 159 panel counts (the report's table "Each system on its
own items"; the older pipeline's own items are the 545, 2356, 581, 282 and 150 above).

With the second sampling preset (temperature 0.7, the model card's values) the reader gave 525 titles,
2301 tick labels, 563 scales and 254 series counts on the same items.

Checker against the earlier reviewers (flagged = `needs_review` or `wrong`; 78 seriously wrong figures,
17 good or minor):

| run | seriously wrong flagged | good or minor flagged |
|---|---|---|
| temperature 0, with the pipeline's flags shown | 66/78 (84.6 %) | 3/17 |
| temperature 0, flags hidden | 66/78 (84.6 %) | 2/17 |
| second sampling preset, flags shown | 55/78 (70.5 %) | 0/17 |
| baseline: pipeline raised at least one warning or error flag | 74/78 | 17/17 |
| baseline: pipeline status not `digitized` | 53/78 | 14/17 |

The report states that 17 negative figures are too few to estimate a false-alarm rate. On the controls
(temperature 0, flags shown) the checker flagged 2 of 62 clean synthetic figures and 2 of 17 redrawn real
figures. It flagged all 15 real figures with a removed series and all 11 with an injected false series,
but only 1 of 3 real and 0 of 10 synthetic figures where a series was shifted onto its neighbour, and 2 of
8 synthetic figures with low curve coverage. The real controls were made from reviewed development
figures, and the README states that control rates "do not transfer directly to the corpus".

The report gives intervals for these rates. For the checker at temperature 0 with flags shown, 66/78 has
a Wilson 95 % interval of 75.0-91.0 %. The simplest baseline, "the pipeline raised at least one warning
or error flag", reached 74/78 (Wilson 95 % 87.5-98.0 %) but also flagged all 17 good-or-minor figures.

What the pilot shows: on the development papers the model's reading agrees with the census on axis titles
and series counts far more often than the older pipeline did, and as a checker it flags most figures that
reviewers judged seriously wrong (66 of 78), including injected missing and false series. What it cannot
show: anything about the frozen code, anything about papers outside the 17 development papers, any
coordinate accuracy (the model gave none), and whether it would catch trace-identity errors (4 of the 18
critical defects of section 7.5; it missed most series shifted onto a neighbour in the controls). The
census it agrees with is itself a model reading, so agreement between two models is not accuracy.

## 10. Known limitations

Concrete failure patterns of the frozen pipeline, from the reviewers' systematic patterns and critical
defects, with a figure where each was seen. "R" marks a reserved development paper, "H" a hold-out paper.

1. Annotation text, arrows, frames, legend boxes, ellipses and legend text are traced and exported as
   series. Often flagged as doubtful, sometimes not flagged at all: R [301] Fig. 9A (arrow), R [301]
   Fig. 5A (frame spike), H [385] Figure 8 (legend frame), H [385] Figure 12 (ellipses), H [276] Fig. 4b
   (legend text), R [203] Figs. 3, 4 (peak letters as markers).
2. Legend keys are taken as data points: R [251] Figs. 12, 14, 16; H [60] Figure 4.
3. Overlapping or stacked curves are fragmented, merged or swapped; a series can follow one curve and
   then another, sometimes without an identity flag: H [60] Figure 5, H [61] Fig. 2, H [272] Figure 6,
   R [203] Figs. 6-8, R [282] Fig. 5.
4. Whole series are lost without a flag, especially black curves next to coloured ones, dotted or dashed
   curves, and curves in the top group of stacked traces: H [276] Figs. 1a, 1b, 4a, 4b; R [232] Fig. 9;
   R [301] Figs. 4, 7; H [385] Figure 5 (two traces of a panel, review flag false).
5. Insets and lettered sub-panels are not separated; an inset or a neighbouring part is calibrated with
   the wrong axis: R [282] Fig. 4, H [49] Figure 5, H [60] Figure 4; H [49] Figure 2 (nine chromatograms
   lost, only the inset kept).
6. Sharp peak apexes in raster figures are cut below the top, often without a point flag: R [203]
   Figs. 6, 8; H [49] Fig. 4; H [385] Figs. 2b, 5c.
7. Axes with two scales or exponent-style log labels are misread: R [301] Fig. 1 (two-scale FTIR axis);
   H [385] Figure 12 ("1*10^3" read as linear 3).
8. Raster tick labels are misread (dropped decimal points, extra digits, a sign); usually rejected by
   the fit, but a consistent misread can rescale an axis: H [276] Fig. 7b (factor 10). Other misreads
   were reported in the hold-out papers without naming the figure.
9. Series on a secondary axis are exported in primary-axis units (flagged
   `secondary_assignment_uncertain`): H [294] Figs. 1, 3, 4; R [251] Figs. 11, 13, 15.
10. Dashed connecting lines between markers are taken as error bars: R [232] Fig. 4 (unflagged).
11. Curve ink at an axis is read as a tick label, giving false calibration failures: R [282] Fig. 3,
    R [301] Fig. 3B.
12. Right-hand panel letters are often not read, which breaks attribution of caption clauses and leaves
    panels `uncertain`: R [282] Fig. 2, R [301] Figs. 5, 8, 11.
13. Panels whose caption names the plot type (critical diagram, calibration curves) are left
    `uncertain` although caption and axes settle them, in the reviewers' judgement: H [49] Fig. 2,
    H [60] Fig. 4a, H [61] Figs. 1, 2. Clearly printed rotated y titles reported as unreadable force the
    same outcome: H [385] Figs. 1, 8.
14. A y calibration or title is shared to a neighbouring panel that has no y axis: R [282] Fig. 2,
    R [301] Fig. 1.
15. Scanned axes with slightly uneven tick spacing fail calibration and whole panels are discarded:
    H [49] Figs. 5, 6.
16. Molar-mass distributions on a log10 M axis are rejected as schemes: H [61] Figs. 5, 6.
17. Legend labels with subscripts are garbled or not attached; inline labels next to stacked traces are
    rarely attached: hold-out papers [272] and [276] (figures not named), R [282] and [301] figures.
18. A contour plot classified as an NMR spectrum can still export a false curve: H [272] Fig. 5d;
    R [221] Fig. 4f.
19. A figure with status `digitized` and no review flag can be wrong: R [232] Fig. 4, R [251] Fig. 4.

## 11. What a user should conclude

**Where coordinates can be trusted.** Once a series is confirmed on the overlay to follow one curve of
the figure, over its whole extent, on an axis whose tick values on the overlay match the printed labels,
its positions were close to the printed axes in the reviewers' spot checks: median error 0.07 % (164
checks, reserved development papers) and 0.15 % (150 checks, hold-out) of the axis span, with 155 of 164
and 139 of 150 within 1 %. On synthetic curves the median RMSE over the covered part was 0.0846 % and
0.0842 % of the span. Peak positions along x had smaller errors than peak heights on the synthetic
benchmark (median apex x error 0.0191 % against apex height error 0.0783 % of the span, seed 20261108),
and one reviewer reported x peak positions "typically within 0.01 mL" where the trace was on the right
curve. Vector figures were strictly correct far more often than raster and scanned ones on the benchmark
(section 4).

**What must be checked against the overlay, for every figure.**

- That every series a reader can see is present, and that nothing else (text, arrows, frames, legend
  keys, ellipses) was exported.
- That each series stays on one curve where curves cross, overlap or are stacked.
- That the blue tick values on the overlay match the printed labels, that a log axis is log, and that an
  exponent is not read as a value.
- That an inset or a neighbouring panel was not calibrated with another panel's axis.
- That peak heights in raster figures are not cut.
- That series on a secondary axis are in the units of that axis.
- The class of each panel, when it matters; `uncertain` is common on new papers (30 of 121 hold-out
  panels, about 1 in 4).

Do this even when the review flag is not set and the status is `digitized`: 3 of 43 seriously wrong
hold-out figures and 3 of 33 on the reserved development papers had no flag, and 12 critical errors on the
hold-out were exported with no warning.

**What is unsupported or unmeasured.**

- Not handled, and not refused: plots with two-scale axes, insets with their own axes, and
  exponent-style log tick labels (failure patterns 5 and 7). The pipeline exports numbers for them, which
  were wrong in the cases the reviewers saw, sometimes without a flag.
- Refused as `unsupported`: the plot subtypes `contour_2d`, `bar_chart`, `schematic`, `scheme`,
  `stick_spectrum` and `perspective_3d` (frozen `classify.py`, `_UNSUPPORTED_SUBTYPES`, and `pipeline.py`).
  A contour plot that is classified as something else is not refused (failure pattern 18).
- Use of the exported numbers without looking at the overlay: on the hold-out no figure reached status
  `digitized` and 49 of 60 carry the review flag.
- Any accuracy claim on real figures beyond the reviewers' spot checks, any estimate of the variation
  between papers, and any use outside polymer-chromatography figures of the kinds in the census: none was
  measured.

## 12. The vision-model cross-check stage (`chromfig vlm`)

The stage was built after the freeze (`docs/DESIGN.md`, last section). This section says exactly what
is and is not measured for it, as of 2026-11-21. Its first version, of 2026-11-14, was written before
the stage ran on the cluster; the stage was run once later that day, on the development papers, and
its results were added here from the files archived in `validation/vlm_stage/results`.

### Limits (read first)

- **Run once, on development papers only.** On 2026-11-14 `chromfig vlm bundle`, the shipped cluster
  job (`src/chromfig/vlm/job`) and `chromfig vlm apply` were run on the frozen development run (176
  figures of the 17 development papers). Every number of that run is in-sample: the pipeline was
  developed on these papers, the model had already answered the same figure crops in the pilot, and
  the references (the census and the blind review) were made by models.
- **By the rule fixed in advance, that run did not reproduce the pilot's reader rates.** Two of four
  rates lie above the pilot's interval, and the same requests gave an identical parsed answer for
  only 31 of 176 figures (below).
- **No hold-out number for the model.** No hold-out paper was shown to the model. The two hold-out
  bundles were built on 2026-11-14 and one of them was uploaded to the cluster, but no job was
  submitted for either (`holdout_bundles_2026-11-14.txt` and `cluster_state_2026-11-20.txt` in
  `validation/vlm_stage/results`).
- **The pilot numbers describe the model as reader and checker, not the stage.** They were made on
  the output of an older pipeline version (merge1), on the 17 development papers, and scored against
  model-made references (the census and the earlier blind review). The bundle builder, the new job
  script and `apply` played no part in them. The prompts, answer schemas, client, shard merge, smoke
  report, server start script and lock file are the same bytes: the shipped files have the hashes
  that `kit_sha256.txt` of the three pilot jobs records. The shipped `model_params.sh` (server option
  sets) is not byte-identical to the copy the pilot jobs ran, but differs from it in comment lines
  only (`docs/DESIGN.md`, "The cluster job"). The job script that runs the stages did not run in
  the pilot: `run_stages.sh` and `server_env.sh` are rewritten from the kit's files, and
  `job_records.py` and `job.slurm.template` are new. These four ran on the cluster for the first
  time in the development run of 2026-11-14.
- **`apply`'s own comparisons were not measured one by one.** The pilot scored the reader against
  the census; `apply` compares the reader with the pipeline's own reading (panel pairing, series
  count, axis titles, scales, tick values, series labels). The development run gives the stage's
  warnings as a whole against the blind review of 62 figures (below). How often each single
  comparison flags a figure that is right, or misses one that is wrong, is unknown. The series-label
  comparison (`vlm_series_label_unseen`) has no pilot counterpart at all.
- **Tests show that the code does what it is meant to do, not that the model's flags are right.** They
  run on synthetic runs, the frozen benchmark run and synthetic answers.

### The development run of 2026-11-14 (in-sample)

Source of everything in this part: the files in `validation/vlm_stage/results`, listed with their
hashes in `validation/vlm_stage/README.md` (section "Results"). The two scoring scripts, their inputs
and the rule for the comparison with the pilot were fixed, and their hashes recorded, before any answer
of the run was seen (`validation/vlm_stage/results/DECLARED_HASHES.txt`, written at 14:23 on
2026-11-14, while the first job was running). When the results were archived (2026-11-20) the scripts
still had those hashes.

**What ran.** `chromfig vlm bundle` made the development bundle from the frozen development run: 176
figures, 156 with an overlay; its crops are byte-identical to those of the pilot's bundle. The shipped
job script ran it in two jobs on one GPU of the university cluster: job 300978 was stopped by its time
limit during the checker stage, and job 300980, the same script submitted again, finished the checker
("all stages done"). Model, revision, server software and sampling were those of the pilot
(Qwen/Qwen3.8-27B-FP8, vLLM 0.19.1, temperature 0, seed 1234, thinking switched off). For the 176
figures the reader took 3400 s and the checker 995 s, about 25 s per figure for both. `chromfig vlm
apply`, run on a copy of the frozen development run, applied the reader part and the checker part on
all 176 figures; 20 figures were checked only in part, because 37 panels could not be paired.

**Reader against the development census** (all census items of the split; a figure without an answer
would count as missed, and none was without one):

| measure | vision-model reader | frozen pipeline |
|---|---|---|
| axis titles close, text similarity >= 0.8 | 547/554 (98.7 %) | 464/545 (85.1 %) |
| tick labels recovered, any reading of the label | 2359/2373 (99.4 %) | 2263/2356 (96.1 %) |
| axis scales | 584/593 (98.5 %) | 549/581 (94.5 %) |
| series count per panel | 256/282 (90.8 %) | 119/282 (42.2 %) |
| panel count per figure | 150/159 (94.3 %) | 140/148 (94.6 %) |

The pipeline column equals the frozen development census of section 5, as it must. On the items scored
for both systems the reader has 539 of 545 titles, 2343 of 2356 tick labels, 574 of 581 scales, 256 of
282 series counts and 141 of 148 panel counts.

**The comparison with the pilot, and the rule.** The rule fixed in advance: the run reproduces the
pilot when, on the items scored for both the reader and the pilot's older pipeline run, each of four
rates lies inside the Wilson 95 % interval of the pilot's rate.

| measure | pilot | pilot's interval | this run | inside |
|---|---|---|---|---|
| axis titles close | 534/545 (98.0 %) | 96.42-98.87 % | 539/545 (98.9 %) | no, above |
| tick labels recovered | 2328/2356 (98.8 %) | 98.29-99.18 % | 2343/2356 (99.4 %) | no, above |
| axis scales | 569/581 (97.9 %) | 96.42-98.81 % | 574/581 (98.8 %) | yes |
| series count per panel | 257/282 (91.1 %) | 87.24-93.92 % | 256/282 (90.8 %) | yes |

By this rule the run did **not** reproduce the pilot's reader rates: two of the four rates lie above
the pilot's interval. Nothing was run again and no setting was changed. The requests were the same as
in the pilot (the same image bytes for all 176 figures, the same prompt version, model revision,
sampling and seed), yet the parsed answer is identical for only 31 of the 176 figures; 169 have the
same number of panels and of series in every panel. The model's answers therefore vary between runs at
temperature 0, as the statement of limits says. A look at the per-paper counts after the fact (not
part of the rule) shows that most of the difference comes from one paper: in [221] the reader's tick
labels went from 174 to 189 of 201 and its titles from 24 to 27 of 30, and in 11 of the 17 papers no
count changed. The Wilson intervals of the rule treat the items as independent, which tick labels of
one axis and axes of one paper are not, so they are too narrow.

**Checker verdicts** (counts only, as planned): `ok` 56, `minor_issues` 15, `needs_review` 79, `wrong`
26. The pipeline's own flag or a warning of the stage (`review_either`) is set on 141 of the 176
figures, against 126 with the pipeline's own flag (section 5).

**The stage's flags against the blind review** (not in the approved plan; declared before any answer
of the run was seen).
The 62 figures of the six reserved development papers of section 7, flagged figures by reviewer
verdict, Wilson 95 % intervals in percent:

| signal | seriously wrong (33) | good or minor (26) |
|---|---|---|
| the pipeline's own review flag | 30/33 (91 %) [76-97] | 15/26 (58 %) [39-74] |
| checker verdict `needs_review` or `wrong` | 28/33 (85 %) [69-93] | 10/26 (38 %) [22-57] |
| any warning of the stage (checker or reader comparison) | 31/33 (94 %) [80-98] | 13/26 (50 %) [32-68] |
| pipeline flag or stage warning (`review_either`) | 32/33 (97 %) [85-99] | 18/26 (69 %) [50-83] |

Of the three seriously wrong figures without the pipeline's flag (section 7.3), the stage flags two
([251] Fig. 4, [301] Fig. 2) and misses one: [232] Fig. 4, status `digitized`, judged `wrong` by the
reviewer, checker verdict `ok`. Of the eleven good-or-minor figures without the pipeline's flag, the
stage flags three; by the reviewers' verdicts these are new false alarms. The first row equals section
7.3 (30 of 33, 15 of 26).

**What the run shows.**

- The shipped commands (`chromfig vlm bundle` and `apply`, on the workstation) and the shipped job
  script (on the cluster) worked in this run, including a job that was stopped by its time limit and
  continued by the next submission.
- On the development papers the model's reading agrees with the census more often than the frozen
  pipeline's reading on axis titles, tick labels and scales, and above all on the number of series
  per panel (256 against 119 of 282). The census is a model reading, so this is agreement between two
  readings by models, not accuracy (section 9).
- On 62 reviewed figures the stage, added to the pipeline's own flag, raised the number of seriously
  wrong figures that carry a flag from 30 to 32 of 33, and the number of good-or-minor figures that
  carry one from 15 to 18 of 26.

**What it does not show.**

- Anything out-of-sample: every number above is from development papers, on which the pipeline was
  built and whose figure crops the model had already answered in the pilot.
- Accuracy: both references were made by models, the reviewers saw the pipeline's flags, and the
  model does not check coordinates.
- Stability: by the declared rule the pilot was not reproduced, and two runs with the same requests
  (the pilot's and this one) gave different parsed answers for most figures. How much the stage's
  flags change from run to run was not measured.
- Rates that could be relied on: 33 and 26 figures from six papers give wide intervals (for the
  stage's warnings on good-or-minor figures 32 to 68 %, and 15 to 85 % when papers are resampled
  instead of figures).

### Pilot numbers for the shipped setup

The shipped job runs the checker with the crop before the overlay and without the pipeline's flag
lines in the summary (`checker_with_crop` and `summary_without_flags` true), the setup of the pilot's
run `eval_noflags` (section 9 calls it "flags hidden"). Against the earlier reviewers (Part: all): 66 of
78 seriously wrong figures flagged (Wilson 95 % 75.0-91.0 %), 2 of 17 good-or-minor figures flagged
(Wilson 95 % 3.3-34.3 %). On the controls with known answers, flagged of n:

| control kind | flagged |
|---|---|
| series removed (15 real, 10 synthetic) | 24/25 (15/15, 9/10) |
| false series added (11 real, 10 synthetic) | 20/21 (10/11, 10/10) |
| legend labels swapped (10 real, 10 synthetic) | 18/20 (9/10, 9/10) |
| series shifted onto its neighbour (3 real, 10 synthetic) | 2/13 (1/3, 1/10) |
| curve only partly traced (synthetic, low coverage) | 2/8 |
| clean or redrawn, expected not flagged (62 synthetic clean, 17 redrawn real, 10 redrawn synthetic) | 6/89 (3/62, 3/17, 0/10) |

Source: `validation/vlm_pilot/results/eval_noflags/pilot_report.md` ("Part: all" and the controls
table). The statement of limits that the stage prints ("missed 11 of 13 series that had been shifted
onto a neighbouring curve and 6 of 8 curves that were only partly traced") is taken from the shift and
low-coverage rows of this table. The reader numbers of section 9 (`eval_t0`) are those of the shipped
reader setup (crop only, temperature 0). The control rates "do not transfer directly to the corpus"
(`validation/vlm_pilot/README.md`).

### What the tests cover

Full test suite on the final code of the stage (pytest logs `pytest_venv.log` and `pytest_rapid.log`
of the build, in the temporary working folder, not archived):

| environment | passed | failed | skipped |
|---|---|---|---|
| main (Tesseract only), with the regression variables | 2255 | 0 | 21: 9 that need RapidOCR, 12 that need Git Bash |
| with RapidOCR | 2259 | 0 | 17: 4 that run only when RapidOCR is not installed, 12 that need Git Bash, 1 regression re-run |

The 12 skips that need Git Bash are ten test functions (one in `tests/test_vlm_answers.py`, nine in
`tests/test_vlm_job.py`, one of them run with three parameters). They were run separately from Git
Bash: `tests/test_vlm_job.py`, `tests/test_vlm_answers.py` and `tests/test_vlm_job_records.py`,
37 passed. This last count is recorded in the lead's working log (`STATUS.md`, entry of 2026-11-14
01:55); no log file of that run was found.

The tests of the stage are in `tests/test_vlm_*.py` with helpers in `tests/vlm_helpers.py`, stubs in
`tests/vlm_stubs` and fixtures in `tests/data`: the pinned payload hashes and the package data
(`test_vlm_payload.py`), the site file (`test_vlm_site.py`), the bundle and its equality with the
pilot kit's summaries (`test_vlm_bundle.py`), reading and judging answers (`test_vlm_answers.py`), the
comparison and the flags (`test_vlm_compare.py`), `apply` and `remove` (`test_vlm_apply.py`), the
command line (`test_vlm_cli.py`), the review page (`test_vlm_review_page.py`, including a byte-for-byte
comparison of a page without the stage with a page written by the frozen code), the job's record
helpers (`test_vlm_job_records.py`) and the job script itself, run through stub programs and the pilot
kit's fake server instead of vLLM and a GPU (`test_vlm_job.py`).

### The regression guard

`tests/test_vlm_regression.py` holds three tests that skip unless their variables are set
(`docs/DESIGN.md`, "Regression guard"). In the main-environment run above none of the three was
skipped, so all three passed; the lead's log records that run as made with the regression variables
but does not name their values, and the pytest log does not record them. The earlier run of these
tests during the build (3 passed in 487.73 s, report of build task 11) used the frozen benchmark run
`bench_tess` (seed 20261108, default reader) and `validation/freeze/src_hashes.sha256`. In the
RapidOCR run the first two ran and the re-run test was skipped. What they show:

- applying and removing the stage leaves a copy of the frozen benchmark run byte-identical to the
  frozen run (with synthetic answers, not model answers);
- the frozen source files keep their hashes, except `src/chromfig/cli.py` and
  `src/chromfig/review_page.py`, which the stage edits;
- a re-run of the benchmark with the new code gives the frozen data CSVs byte for byte and the frozen
  metadata and run manifest as parsed JSON, apart from the keys for paths and clock times.

Check made for this report: the 26 entries of `validation/freeze/src_hashes.sha256` were hashed again
in the working copy: 24 are equal, `cli.py` and `review_page.py` differ, and every other file under
`src/chromfig` that is not in the list lies under `src/chromfig/vlm/`.

What the guard does not show: it re-runs the benchmark only, not the census runs; and it says nothing
about the model.

### The plan's measurement: what was done and what was not

The plan's measurement (`docs/superpowers/plans/2026-11-13-vlm-cross-check.md`, Task 12) has two
parts. The first was done on 2026-11-14 and is reported above: the stage run on the frozen
development run, the reader scored against the development census and compared with the pilot's
reader rates using 95 % Wilson intervals, and the checker's verdicts reported as counts. The second,
the frozen hold-out run made once, with the seven untouched and the four touched papers reported
separately, has not been done: the two bundles were built, the bundle of the seven untouched papers
lies on the cluster, and no job was submitted for either.
