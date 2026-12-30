"""Command line interface: ``chromfig run``, ``chromfig review``, ``chromfig benchmark`` and ``chromfig census``.

Progress goes to stderr through ``logging``. The exit status is 0 when the run
finished, even if some figures failed (those are listed in ``failures.csv``), and 2
for bad arguments, missing inputs, an OCR engine that cannot run, and a ``--pages`` or
``--figure`` selection that matched no figure. ``benchmark --rescore`` and
``census --rescore`` score the saved outputs of an earlier run again without running
the pipeline. ``chromfig vlm bundle|apply|remove`` is the optional vision-model cross-check: it
packs the figures of a run for a cluster job, flags a run with the job's answers, and takes the
flags out again (a bad bundle, answers or run folder is also exit status 2).
"""

from __future__ import annotations

import argparse
import importlib
import logging
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Optional, Sequence

from . import __version__
from .config import OCR_ENGINES, ConfigError, PipelineConfig, load_config
from .models import FIGURE_STATUSES
from .pipeline import process_paths
from .textread import OcrEngineUnavailable, require_engine

__all__ = ["main", "parse_pages"]

logger = logging.getLogger(__name__)

_USAGE_ERROR = 2
_DEFAULT_SEED = 20261108
_ENGINE_HELP = (
    "OCR engine for text in figures: tesseract (default), rapid (RapidOCR, needs the optional 'rapid' "
    "dependencies), combined (both; see docs/DESIGN.md) or tesseract_rapid_titles (Tesseract for "
    "everything except the axis titles, which RapidOCR reads first, with Tesseract used where RapidOCR "
    "finds no text; needs the 'rapid' dependencies). "
    "Overrides the configuration file."
)
# The names are checked against chromfig.benchmark.evaluate.CENSUS_SPLITS when the command runs;
# that module is imported only by the benchmark and census commands (tests/test_cli.py keeps this
# text and the tuple in step).
_SPLIT_HELP = (
    "which part of the census to use, one of dev, holdout or holdout_touched (validation/gold/split.json); "
    "the name is passed on unchanged"
)


def parse_pages(text: str) -> set[int]:
    """Parse a page selection such as ``3,5-7`` into 1-based page numbers."""
    pages: set[int] = set()
    for part in text.split(","):
        part = part.strip()
        low, dash, high = part.partition("-")
        try:
            first = int(low)
            last = int(high) if dash else first
        except ValueError:
            raise ValueError(f"invalid page selection: {part!r}") from None
        if first < 1 or last < first:
            raise ValueError(f"invalid page selection: {part!r}")
        pages.update(range(first, last + 1))
    return pages


def _build_parser() -> tuple[argparse.ArgumentParser, dict[str, argparse.ArgumentParser]]:
    parser = argparse.ArgumentParser(prog="chromfig", description="Locate, classify and digitize chromatography figures in PDFs.")
    parser.add_argument("--version", action="version", version=f"chromfig {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="digitize the figures of PDF files or directories of PDFs")
    run.add_argument("paths", nargs="+", help="PDF files or directories holding PDFs")
    run.add_argument("-o", "--output", required=True, help="output directory (created if missing; must not be a file)")
    run.add_argument("--pages", help="pages to process, for example 3,5-7")
    run.add_argument("--figure", help="process only this figure, for example Fig.6")
    run.add_argument("--workers", type=int, default=1, help="number of worker processes, one PDF per worker (default 1)")
    run.add_argument(
        "--in-process",
        action="store_true",
        help="with --workers 1, run in this process instead of one worker process: no time limits per figure or PDF "
        "and no protection against a crashing figure (for debugging)",
    )
    run.add_argument("--config", help="JSON file with configuration overrides")
    run.add_argument("--tesseract", help="path of the Tesseract executable (only this one is used; the run stops if it cannot run)")
    run.add_argument("--no-ocr", action="store_true", help="read only text embedded in the PDF")
    run.add_argument("--ocr-engine", choices=OCR_ENGINES, help=_ENGINE_HELP)
    run.add_argument("--no-audit", action="store_true", help="skip the ink audit of the exported series (on by default)")
    run.add_argument("--no-review-page", action="store_true", help="do not write review.html, the HTML review page of the run")

    review = commands.add_parser("review", help="write the HTML review page (review.html) of a finished run")
    review.add_argument("run_dir", help="output directory of a finished 'chromfig run'")
    review.add_argument("-o", "--output", help="file to write (default: review.html in RUN_DIR)")

    benchmark = commands.add_parser(
        "benchmark",
        help="generate reference PDFs with known data and score the pipeline",
        description="Generate reference PDFs, run the pipeline on them and score it (-o OUT), "
        "or score the saved outputs of an earlier benchmark again (--rescore RUN_DIR --report-dir OUT).",
    )
    benchmark.add_argument("-o", "--output", help="output directory of a new benchmark run")
    benchmark.add_argument("--subset", choices=("smoke",), help="use a small subset of the cases")
    benchmark.add_argument("--seed", type=int, help=f"seed of the reference data (default {_DEFAULT_SEED})")
    benchmark.add_argument("--workers", type=int, help="number of worker processes (default 1)")
    benchmark.add_argument("--ocr-engine", choices=OCR_ENGINES, help=_ENGINE_HELP)
    benchmark.add_argument("--rescore", metavar="RUN_DIR", help="score the saved outputs of an earlier benchmark folder again; runs nothing")
    benchmark.add_argument("--report-dir", metavar="OUT", help="with --rescore: folder for the new reports (must differ from RUN_DIR)")

    census = commands.add_parser(
        "census",
        help="score the pipeline against the visual census of real figures",
        description="Run the pipeline on the PDFs of one census split and score it (-o OUT), or score the saved "
        "outputs of an earlier census run again (--rescore RUN_DIR --report-dir OUT). Needs the gold census "
        "(validation/gold) of a source checkout.",
    )
    census.add_argument("-o", "--output", help="output directory of a new census run")
    census.add_argument("--split", required=True, help=_SPLIT_HELP)
    census.add_argument("--workers", type=int, help="number of worker processes (default 1)")
    census.add_argument("--ocr-engine", choices=OCR_ENGINES, help=_ENGINE_HELP)
    census.add_argument("--rescore", metavar="RUN_DIR", help="score the saved outputs of an earlier census folder again; runs nothing")
    census.add_argument("--report-dir", metavar="OUT", help="with --rescore: folder for the new reports (must differ from RUN_DIR)")

    vlm = commands.add_parser(
        "vlm",
        help="optional vision-model cross-check of a finished run (bundle, apply, remove)",
        description="A second reading of the figures of a run by a vision-language model that runs on a cluster. "
        "'bundle' packs the figures, 'apply' adds the model's flags to the run, 'remove' takes them out again. "
        "It only flags; no extracted data is changed.",
    )
    vlm_commands = vlm.add_subparsers(dest="vlm_command", required=True)
    vlm_bundle = vlm_commands.add_parser("bundle", help="pack the figures of a run for the cluster job")
    vlm_bundle.add_argument("run_dir", help="output directory of a finished 'chromfig run'")
    vlm_bundle.add_argument("-o", "--output", required=True, metavar="BUNDLE_DIR", help="new (or empty) folder for the bundle")
    vlm_bundle.add_argument("--pdf", action="append", default=[], metavar="NAME", help="only figures of this PDF (file name or stem); repeatable")
    vlm_bundle.add_argument("--figure", action="append", default=[], metavar="ID", help="only this figure (id such as paper__p001_fig01); repeatable")
    vlm_bundle.add_argument("--site", metavar="FILE", help="site file (KEY=value lines): render job/job.slurm for your cluster")
    vlm_bundle.add_argument("--no-job-folder", action="store_true", help="do not copy the job folder into the bundle")
    vlm_apply = vlm_commands.add_parser("apply", help="add the vision model's flags to a run")
    vlm_apply.add_argument("run_dir", help="output directory of the run the bundle was made from")
    vlm_apply.add_argument("answers", metavar="ANSWERS", help="the job's answers: archive (.tar, .tar.gz) or folder")
    vlm_apply.add_argument("--dry-run", action="store_true", help="show what would be flagged and write nothing")
    vlm_remove = vlm_commands.add_parser("remove", help="take the vision model's additions out of a run")
    vlm_remove.add_argument("run_dir", help="output directory of a run that 'chromfig vlm apply' was run on")
    return parser, {
        "run": run, "review": review, "benchmark": benchmark, "census": census,
        "vlm": vlm, "vlm bundle": vlm_bundle, "vlm apply": vlm_apply, "vlm remove": vlm_remove,
    }


def _check_output_dir(value: str, option: str, parser: argparse.ArgumentParser) -> Path:
    """An output folder may exist or not, but must not be a file, and must be creatable."""
    path = Path(value)
    if path.exists() and not path.is_dir():
        parser.error(f"{option} {value} is an existing file; give a folder (it is created if missing)")
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as error:  # a file on the way, a read-only place, an invalid name
        parser.error(f"{option} {value} cannot be created: {type(error).__name__}: {error}")
    return path


def _evaluate():
    """The evaluation module, imported only by the benchmark and census commands (it is heavy)."""
    return importlib.import_module(".benchmark.evaluate", __package__)


def _report_run(results_by_pdf: dict) -> int:
    counts = Counter(result.status for results in results_by_pdf.values() for result in results)
    total = sum(counts.values())
    parts = ", ".join(f"{counts[status]} {status}" for status in FIGURE_STATUSES)
    logger.info("%d PDF(s), %d figure(s): %s", len(results_by_pdf), total, parts)
    return total


def _run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    try:
        cfg = load_config(args.config)
    except (ConfigError, OSError) as error:
        parser.error(str(error))
    if args.tesseract:
        cfg.ocr.cmd = args.tesseract
    if args.no_ocr:
        cfg.use_ocr = False
    if args.ocr_engine:
        cfg.ocr_engine = args.ocr_engine
    if args.no_audit:
        cfg.run_audit = False
    _require_engine(cfg, parser)
    try:
        pages = parse_pages(args.pages) if args.pages else None
    except ValueError as error:
        parser.error(str(error))
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    out = _check_output_dir(args.output, "-o", parser)
    try:
        results = process_paths(args.paths, out, cfg, workers=args.workers, pages=pages, figure=args.figure, isolate=not args.in_process)
    except FileNotFoundError as error:
        parser.error(str(error))
    if not results:
        logger.error("no PDF files found in the given paths")
        return _USAGE_ERROR
    total = _report_run(results)
    if total == 0 and (pages is not None or args.figure):
        selection = " and ".join(part for part in (f"--pages {args.pages}" if args.pages else "", f"--figure {args.figure!r}" if args.figure else "") if part)
        logger.error("the selection %s matched no figure in %d PDF(s); nothing was digitized", selection, len(results))
        return _USAGE_ERROR
    if total == 0:
        # failures.csv lists only figures that were found, so it is empty here and is not named
        logger.warning("no figure was found in %d PDF(s); nothing was digitized", len(results))
    logger.info("outputs in %s", args.output)
    if not args.no_review_page:
        _write_review_page(out)
    return 0


def _write_review_page(out_dir: Path) -> None:
    """Write the review page of a finished run; a failure is a warning and never changes the run's outcome."""
    try:
        from .review_page import write_review_page

        path = write_review_page(out_dir)
    except Exception as error:  # the run's outputs are complete without the page
        logger.warning("review page not written: %s: %s", type(error).__name__, error)
        return
    logger.info("review page: %s", path)


def _review(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from .review_page import write_review_page

    try:
        path = write_review_page(Path(args.run_dir), Path(args.output) if args.output else None)
    except FileNotFoundError as error:
        parser.error(str(error))
    except OSError as error:  # for example -o names a folder or a read-only place
        parser.error(f"review page not written: {type(error).__name__}: {error}")
    print(path)
    return 0


def _require_engine(cfg: PipelineConfig, parser: argparse.ArgumentParser) -> None:
    """Stop with a clear message when the chosen OCR engine, or an explicitly named Tesseract
    (--tesseract, ocr.cmd or TESSERACT_CMD), cannot run; never fall back silently."""
    if not cfg.use_ocr:
        return
    try:
        require_engine(cfg.ocr_engine, cfg.ocr)
    except OcrEngineUnavailable as error:
        parser.error(str(error))


def _engine_config(args: argparse.Namespace, parser: argparse.ArgumentParser) -> PipelineConfig:
    cfg = PipelineConfig()
    cfg.ocr_engine = args.ocr_engine or "tesseract"
    _require_engine(cfg, parser)
    return cfg


def _workers(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    workers = 1 if args.workers is None else args.workers
    if workers < 1:
        parser.error("--workers must be at least 1")
    return workers


def _rescore_dirs(args: argparse.Namespace, parser: argparse.ArgumentParser, unused: dict[str, object], needed: Sequence[str]) -> tuple[Path, Path]:
    """Check the options of a re-scoring: RUN_DIR holds the saved outputs, OUT is a folder and differs from it."""
    given = [option for option, value in unused.items() if value is not None]
    if given:
        parser.error(f"{', '.join(given)} cannot be used with --rescore, which runs nothing; give --report-dir for the new reports")
    if not args.report_dir:
        parser.error("--rescore needs --report-dir OUT, a folder for the new reports (the saved reports of RUN_DIR are kept)")
    run_dir = Path(args.rescore)
    if not run_dir.is_dir():
        parser.error(f"--rescore {args.rescore}: no such folder")
    missing = [part for part in needed if not (run_dir / part).is_dir()]
    if missing:
        parser.error(f"--rescore {args.rescore} is not a saved run of this command: {', '.join(missing)} is missing")
    report = _check_output_dir(args.report_dir, "--report-dir", parser)
    if report.resolve() == run_dir.resolve():
        parser.error("--report-dir must differ from the --rescore folder, so that the saved reports of the run are kept")
    return run_dir, report


def _new_run_dir(args: argparse.Namespace, parser: argparse.ArgumentParser) -> Path:
    if args.report_dir is not None:
        parser.error("--report-dir is used only with --rescore; a new run writes its reports into -o")
    if not args.output:
        parser.error("-o/--output is required (or --rescore RUN_DIR --report-dir OUT to score a saved run again)")
    return _check_output_dir(args.output, "-o", parser)


def _benchmark(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    evaluate = _evaluate()
    if args.rescore is not None:
        unused = {"-o": args.output, "--subset": args.subset, "--seed": args.seed, "--workers": args.workers, "--ocr-engine": args.ocr_engine}
        run_dir, report = _rescore_dirs(args, parser, unused, ("pipeline", "reference/truth"))
        try:
            evaluate.rescore_benchmark(run_dir, report)
        except ValueError as error:
            parser.error(str(error))
        logger.info("reports of the re-scored benchmark in %s", report)
        return 0
    workers = _workers(args, parser)
    cfg = _engine_config(args, parser)  # before any folder is made
    out = _new_run_dir(args, parser)
    seed = _DEFAULT_SEED if args.seed is None else args.seed
    evaluate.run_benchmark(out, subset=args.subset, seed=seed, workers=workers, pipeline_config=cfg)
    return 0


def _gold_dir(parser: argparse.ArgumentParser) -> None:
    """The census lives in validation/gold of a source checkout; say so when it is not there."""
    from .benchmark.census_classify import default_gold_dir

    gold = default_gold_dir()
    if not (gold / "split.json").is_file():
        parser.error(
            f"'chromfig census' needs the gold census of a source checkout: {gold / 'split.json'} was not found. "
            "The census files (validation/gold/split.json and census_*.json) are not part of an installed package; "
            "run the command from a source checkout of chromfig installed in editable mode (pip install -e .)."
        )


def _census(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    evaluate = _evaluate()
    if args.split not in evaluate.CENSUS_SPLITS:
        parser.error(f"--split must be one of {', '.join(evaluate.CENSUS_SPLITS)}, got {args.split!r}")
    _gold_dir(parser)
    if args.rescore is not None:
        unused = {"-o": args.output, "--workers": args.workers, "--ocr-engine": args.ocr_engine}
        run_dir, report = _rescore_dirs(args, parser, unused, ("pipeline",))
        try:
            evaluate.rescore_census(run_dir, args.split, report)
        except ValueError as error:
            parser.error(str(error))
        logger.info("reports of the re-scored census (split %s) in %s", args.split, report)
        return 0
    workers = _workers(args, parser)
    cfg = _engine_config(args, parser)  # before any folder is made
    out = _new_run_dir(args, parser)
    from .benchmark.census_classify import default_pdf_dirs

    if not default_pdf_dirs():
        logger.warning(
            "no folder of census PDFs was found; set CHROMFIG_PDF_DIRS to the folders that hold them "
            "(separated by '%s'). Every PDF of the split will be reported as not found.",
            os.pathsep,
        )
    evaluate.run_census(out, split=args.split, workers=workers, pipeline_config=cfg)
    return 0


def _vlm_run_dir(value: str, parser: argparse.ArgumentParser) -> Path:
    run_dir = Path(value)
    if not run_dir.is_dir():
        parser.error(f"RUN_DIR {value} is not a folder")
    if not (run_dir / "summary.csv").is_file():
        parser.error(f"RUN_DIR {value} has no summary.csv; give the output directory of a finished 'chromfig run'")
    return run_dir


def _vlm_bundle(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from .vlm.bundle import BundleError, build
    from .vlm.site import SiteError

    run_dir = _vlm_run_dir(args.run_dir, parser)
    try:
        result = build(
            run_dir,
            Path(args.output),
            pdfs=args.pdf,
            figures=args.figure,
            job_folder=not args.no_job_folder,
            site_file=Path(args.site) if args.site else None,
        )
    except (BundleError, SiteError, FileNotFoundError, OSError) as error:
        parser.error(str(error))
    print(f"bundle id: {result['bundle_id']}")
    print(f"bundle name: {result['bundle_name']}")
    print(f"figures: {result['n_figures']}, with overlay: {result['n_overlays']}, skipped: {result['n_skipped']}")
    if result["job"] == "rendered":
        print(f"job folder: job/job.slurm rendered from {Path(args.site).name}")
    elif result["job"] == "template":
        print("job folder: job/job.slurm.template is not rendered; see job/README.md")
    else:
        print("job folder: not written (--no-job-folder)")
    return 0


def _vlm_apply(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from .vlm import STATEMENT_OF_LIMITS
    from .vlm.answers import AnswersError
    from .vlm.apply import ApplyError, apply_answers
    from .vlm.bundle import BundleError

    run_dir = _vlm_run_dir(args.run_dir, parser)
    try:
        result = apply_answers(run_dir, Path(args.answers), dry_run=args.dry_run)
    except (ApplyError, AnswersError, BundleError, FileNotFoundError, OSError) as error:
        parser.error(str(error))
    checked = Counter(o.checked for o in result.outcomes)
    verdicts = Counter(o.verdict or "none" for o in result.outcomes)
    print(f"bundle id: {result.bundle_id}")
    print(("dry run, nothing written; " if args.dry_run else "") + f"figures: {len(result.outcomes)}")
    print("checked: " + ", ".join(f"{name} {checked[name]}" for name in sorted(checked)))
    print("verdicts: " + ", ".join(f"{name} {verdicts[name]}" for name in sorted(verdicts)))
    partly = sum(1 for o in result.outcomes if o.partly)
    if partly:
        print(f"checked only in part (one part not applied, or a panel not paired): {partly}; listed in vlm_report.md")
    for warning in result.warnings:
        print(f"warning: {warning}")
    if args.dry_run:
        for outcome in result.outcomes:
            if outcome.flags:
                print(f"{outcome.figure_id}: " + ", ".join(flag.code for flag in outcome.flags))
    print(STATEMENT_OF_LIMITS)
    print(f'run "chromfig review {args.run_dir}" to show the cross-check on the review page')
    return 0


def _vlm_remove(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from .vlm.apply import MANIFEST_PATH, ApplyError, remove_answers

    run_dir = _vlm_run_dir(args.run_dir, parser)
    try:
        result = remove_answers(run_dir)
    except (ApplyError, FileNotFoundError, OSError, ValueError) as error:
        parser.error(str(error))
    if not result.removed and not result.mismatched:
        print("nothing to remove")
        return 0
    for rel in result.removed:
        print(f"removed: {rel}")
    for rel in result.mismatched:
        stored, now = result.hashes.get(rel, ("?", None))
        print(f"not restored to the pipeline's bytes: {rel} (SHA-256 when apply ran {stored}, now {now or 'missing or unreadable'})")
    if result.unreadable:
        print("these metadata files cannot be read, so the vlm block may still be in them: " + ", ".join(result.unreadable)
              + f"; {MANIFEST_PATH} is kept. Repair or restore them, then run 'chromfig vlm remove {args.run_dir}' again")
    elif result.mismatched:
        print(f"the vlm stage is out of the run and {MANIFEST_PATH} was removed, but the files above changed after "
              "apply (for example a pipeline rerun into this folder, or an edit), so they are not the bytes apply saw; "
              "check them. The stage can be applied again")
    if (run_dir / "review.html").is_file():
        print(f'review.html may still show the cross-check: run "chromfig review {args.run_dir}" again to write it without it')
    return 1 if result.mismatched or result.unreadable else 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the command line; returns the process exit status."""
    parser, subparsers = _build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(message)s")
    key = args.command if args.command != "vlm" else f"vlm {args.vlm_command}"
    handler = {
        "run": _run, "review": _review, "benchmark": _benchmark, "census": _census,
        "vlm bundle": _vlm_bundle, "vlm apply": _vlm_apply, "vlm remove": _vlm_remove,
    }[key]
    return handler(args, subparsers[key])
