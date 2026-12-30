"""Shared pytest setup. Matplotlib must use the non-interactive backend in tests."""

from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")

# The census of real papers and the split of the papers (validation/gold) are kept in the development
# repository and are not part of this one. The tests named here read those files, or run
# "chromfig census", which stops without them. They are skipped while the folder is absent and run
# again when it is there.
_GOLD = Path(__file__).resolve().parents[1] / "validation" / "gold"
_NEED_THE_CENSUS = {
    "test_classify.py": {"test_dev_census_titles_alone_never_give_a_critical_diagram_or_a_wrong_chromatogram"},
    "test_cli.py": {
        "test_census_split_accepts_exactly_the_evaluation_splits_and_passes_them_unchanged",
        "test_census_rescore_passes_the_split_unchanged",
        "test_rescore_refuses_unusable_options",
        "test_report_dir_without_rescore_and_missing_output_are_refused",
        "test_benchmark_and_census_check_an_explicit_tesseract_too",
    },
    "test_evaluate.py": {
        "test_run_census_uses_the_gold_folder_and_the_requested_split",
        "test_the_real_split_file_defines_the_three_splits_without_overlap",
    },
    "test_holdout_guard.py": {
        "test_split_file_has_the_three_splits_and_a_nonempty_holdout",
        "test_no_file_under_src_or_tests_names_a_holdout_paper",
        "test_real_paper_lists_of_a_test_module_hold_no_holdout_paper",
        "test_census_loaders_return_no_holdout_paper_outside_the_holdout_split",
    },
    "test_pipeline.py": {"test_benchmark_and_census_commands_call_the_evaluation_lazily"},
}


def pytest_collection_modifyitems(config, items):
    if (_GOLD / "split.json").is_file() and any(_GOLD.glob("census_*.json")):
        return
    skip = pytest.mark.skip(reason="needs validation/gold (the census and the split of the papers), which is not in this repository")
    for item in items:
        if getattr(item, "originalname", None) in _NEED_THE_CENSUS.get(Path(str(item.fspath)).name, ()):
            item.add_marker(skip)
