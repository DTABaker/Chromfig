"""Guard of the hold-out papers of the census.

The papers listed under "holdout" in ``validation/gold/split.json`` must never be opened,
run or used while the package is developed, so that a measurement on them is out-of-sample.
These tests work from the names in ``split.json`` alone: they never open a hold-out PDF and
never read a hold-out census entry.

- No file under ``src/`` or ``tests/`` may name a hold-out paper, in its contents or in its
  own name (or the name of a folder on its path). A paper is named by its bracketed corpus
  number together with its file-name stem ("[7] Smith2001"); the stem alone is not enough,
  because several papers share an author-year stem.
- No list of real papers that a test module builds may contain a hold-out paper, and the
  census loaders return no hold-out entry for the "dev" or "holdout_touched" split.
- The one exception is the exclusion set: a module global named ``HOLDOUT``
  (``EXCLUSION_SET_NAME``) that a test module uses to filter hold-out papers out. The guard
  accepts it only if it is a frozenset equal to the hold-out list of ``split.json`` (or None,
  when the split cannot be read); any other content fails. No parametrized test of the
  module may run a hold-out paper, whatever global its list came from.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable

import pytest

from chromfig.benchmark import census_classify as cc
from chromfig.benchmark import evaluate as ev

PACKAGE = Path(__file__).resolve().parents[1]
SPLIT_FILE = PACKAGE / "validation" / "gold" / "split.json"
SCANNED_ROOTS = (PACKAGE / "src", PACKAGE / "tests")
TEXT_SUFFIXES = {".py", ".md", ".txt", ".json", ".toml", ".cfg", ".ini", ".yaml", ".yml", ".csv", ".rst"}
_NAME = re.compile(r"^\s*\[\s*(\d+)\s*\]\s*(.+?)\s*$")
# Agreed name of the module global that holds the hold-out names a test module filters out.
EXCLUSION_SET_NAME = "HOLDOUT"


def _split() -> dict[str, Any]:
    return json.loads(SPLIT_FILE.read_text(encoding="utf-8"))


def _holdout_names() -> list[str]:
    return list(_split().get("holdout") or [])


def _name_pattern(pdf_name: str) -> re.Pattern[str]:
    """A pattern that finds "[number] stem" of a paper, with any spacing inside the brackets."""
    match = _NAME.match(Path(pdf_name).stem)
    assert match, f"hold-out name without a bracketed number: {pdf_name!r}"
    number, stem = match.groups()
    # A digit right after the stem would make it another name ("Smith20012"); anything else may follow.
    return re.compile(rf"\[\s*{number}\s*\]\s*{re.escape(stem)}(?!\d)", re.IGNORECASE)


def _offending_files(roots: Iterable[Path], names: Iterable[str]) -> list[str]:
    patterns = [(name, _name_pattern(name)) for name in names]
    hits: list[str] = []
    for root in roots:
        for path in sorted(root.rglob("*")):
            if "__pycache__" in path.parts:
                continue
            # The name of every file and folder, whatever its type (a PDF fixture named after a paper).
            hits.extend(f"{path}: {name} (in the file name)" for name, pattern in patterns if pattern.search(path.name))
            if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            hits.extend(f"{path}: {name}" for name, pattern in patterns if pattern.search(text))
    return hits


def test_split_file_has_the_three_splits_and_a_nonempty_holdout() -> None:
    split = _split()
    assert set(ev.CENSUS_SPLITS) <= set(split)
    assert _holdout_names(), "the hold-out list is empty"
    for name in _holdout_names():
        _name_pattern(name)  # every hold-out name carries a bracketed number


def test_no_file_under_src_or_tests_names_a_holdout_paper() -> None:
    assert _offending_files(SCANNED_ROOTS, _holdout_names()) == []


def test_the_scan_finds_a_planted_name_and_ignores_a_shared_stem(tmp_path: Path) -> None:
    (tmp_path / "planted.py").write_text('PDF = "[ 7 ] Smith2001.pdf"\n', encoding="utf-8")
    (tmp_path / "other.py").write_text('PDF = "[8] Smith2001.pdf"  # same stem, another paper\n', encoding="utf-8")
    (tmp_path / "longer.md").write_text("[7] Smith20012.pdf\n", encoding="utf-8")
    hits = _offending_files([tmp_path], ["[7] Smith2001.pdf"])
    assert len(hits) == 1 and "planted.py" in hits[0]


def test_the_scan_finds_a_holdout_name_in_a_file_or_folder_name(tmp_path: Path) -> None:
    (tmp_path / "fixtures").mkdir()
    (tmp_path / "fixtures" / "[7] Smith2001.pdf").write_bytes(b"%PDF-1.4 stand-in")  # binary: contents not scanned
    (tmp_path / "[ 7 ]Smith2001 pages").mkdir()
    (tmp_path / "[ 7 ]Smith2001 pages" / "notes.txt").write_text("nothing here", encoding="utf-8")
    (tmp_path / "[8] Smith2001.pdf").write_bytes(b"another paper")
    hits = _offending_files([tmp_path], ["[7] Smith2001.pdf"])
    assert len(hits) == 2 and all("(in the file name)" in h for h in hits)
    assert any(h.endswith("Smith2001.pdf: [7] Smith2001.pdf (in the file name)") and "fixtures" in h for h in hits)


def _strings(value: Any, depth: int = 0) -> Iterable[str]:
    """Paper-like strings in a module global: strings and paths, inside lists, tuples, sets and dicts."""
    if depth > 3:
        return
    if isinstance(value, (str, Path)):
        yield value.name if isinstance(value, Path) else value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _strings(key, depth + 1)
            yield from _strings(item, depth + 1)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            yield from _strings(item, depth + 1)


def _holdout_mentions(module: Any, holdout: list[str]) -> list[str]:
    """Hold-out papers a module could run: in its globals or in the parameters of its tests.

    The exclusion set ``EXCLUSION_SET_NAME`` is skipped only when it is exactly the hold-out
    list of split.json, as a frozenset (or None when the split cannot be read); with any
    other content it is reported like every other global.
    """
    patterns = [_name_pattern(n) for n in holdout]
    found: list[str] = []
    for attr, value in vars(module).items():
        if attr.startswith("__"):
            continue
        if attr == EXCLUSION_SET_NAME:
            if value is None or (isinstance(value, frozenset) and value == frozenset(holdout)):
                continue
            found.append(f"{attr}: not the exclusion set of split.json ({type(value).__name__})")
        found.extend(f"{attr}: {text}" for text in _strings(value) if any(p.search(text) for p in patterns))
        for mark in getattr(value, "pytestmark", None) or []:  # parametrized tests: the papers they would run
            if getattr(mark, "name", "") == "parametrize" and len(mark.args) >= 2:
                found.extend(f"{attr} parameters: {text}" for text in _strings(list(mark.args[1])) if any(p.search(text) for p in patterns))
    return sorted(found)


def _corpus_test_modules() -> list[Path]:
    """Test modules that build lists of real papers (they refer to the corpus folders)."""
    marker = re.compile(r'Full-Set|/ "data"|CHROMFIG_PDF_DIRS')
    here = Path(__file__).resolve()
    return [p for p in sorted((PACKAGE / "tests").glob("test_*.py")) if p.resolve() != here and marker.search(p.read_text(encoding="utf-8"))]


@pytest.mark.parametrize("module_path", _corpus_test_modules(), ids=lambda p: p.stem)
def test_real_paper_lists_of_a_test_module_hold_no_holdout_paper(module_path: Path) -> None:
    """Every list of papers a corpus test module builds at import is free of hold-out papers.

    This covers lists made from a folder (``sorted(folder.iterdir())``) as well as written-out
    names. Only file names are compared; nothing is opened.
    """
    name = f"_holdout_guard_{module_path.stem}"
    spec = importlib.util.spec_from_file_location(name, module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name, None)
    assert _holdout_mentions(module, _holdout_names()) == []


def test_the_module_check_skips_only_the_exact_exclusion_set_and_catches_lists_to_run() -> None:
    import types

    holdout = ["[7] Smith2001.pdf", "[9] Jones1999.pdf"]
    module = types.ModuleType("stand_in")
    module.HOLDOUT = frozenset(holdout)  # the exclusion set: allowed
    module.DEV = ["[1] a.pdf"]
    assert _holdout_mentions(module, holdout) == []
    module.TO_RUN = [Path("data") / "[7] Smith2001.pdf"]  # a list that would be run
    assert _holdout_mentions(module, holdout) == ["TO_RUN: [7] Smith2001.pdf"]
    del module.TO_RUN
    module.HOLDOUT = ["[7] Smith2001.pdf", "[9] Jones1999.pdf"]  # a list under the agreed name
    assert any("not the exclusion set" in f for f in _holdout_mentions(module, holdout))
    module.HOLDOUT = frozenset(holdout[:1])  # a subset is no exclusion set either
    assert len(_holdout_mentions(module, holdout)) == 2
    module.HOLDOUT = frozenset(holdout)

    @pytest.mark.parametrize("pdf", sorted(module.HOLDOUT))
    def test_runs(pdf: str) -> None:  # parametrized over the exclusion set itself
        pass

    module.test_runs = test_runs
    assert _holdout_mentions(module, holdout) == ["test_runs parameters: [7] Smith2001.pdf", "test_runs parameters: [9] Jones1999.pdf"]


def _synthetic_gold(tmp_path: Path) -> Path:
    """A gold folder with the real split file and census entries that carry only the PDF names."""
    split = _split()
    gold = tmp_path / "gold"
    gold.mkdir()
    (gold / "split.json").write_text(json.dumps(split), encoding="utf-8")
    names = [n for key in ev.CENSUS_SPLITS for n in split.get(key) or []]
    (gold / "census_names_only.json").write_text(json.dumps([{"pdf": n, "figures": []} for n in names]), encoding="utf-8")
    return gold


@pytest.mark.parametrize("split", ["dev", "holdout_touched"])
def test_census_loaders_return_no_holdout_paper_outside_the_holdout_split(tmp_path: Path, split: str) -> None:
    gold = _synthetic_gold(tmp_path)
    holdout = set(_holdout_names())
    entries = ev.load_census_split([gold / "census_names_only.json"], gold / "split.json", split)
    assert entries and not {e["pdf"] for e in entries} & holdout
    assert {e["pdf"] for e in entries} == set(_split()[split])
    if split in cc.SPLITS:  # census_classify.SPLITS is evaluate.CENSUS_SPLITS, so this holds for both splits
        assert not {e["pdf"] for e in cc.load_census(split, gold)} & holdout
