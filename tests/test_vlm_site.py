"""Site file reading and job script rendering for the vision-model cross-check."""

from pathlib import Path

import pytest

from chromfig.vlm import job_payload
from chromfig.vlm.site import (
    SITE_KEYS,
    SiteError,
    bundle_name,
    read_site,
    render_job_slurm,
    render_site_env,
)

REVISION = "c3a462cc3d38cf351f3b26cbd763469eeb74ef81"
MINIMAL = (
    "PARTITION=bigTiger\n"
    "GPU_REQUEST=gpu:rtx_6000:1\n"
    "ROOT=/project/acct/chromfig_vlm\n"
    f"MODEL_REVISION={REVISION}\n"
    "SERVER_BASE_PYTHON=/project/acct/miniconda3/bin/python\n"
)


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "site.env"
    path.write_bytes(text.encode("utf-8"))
    return path


def _template() -> str:
    return (job_payload() / "job.slurm.template").read_text(encoding="utf-8")


def test_defaults_and_required_keys(tmp_path):
    site = read_site(_write(tmp_path, MINIMAL))
    assert set(site) == set(SITE_KEYS)
    assert site["CPUS"] == "8"
    assert site["MEMORY"] == "64G"
    assert site["TIME_LIMIT"] == "01:30:00"
    assert site["NICE"] == "100"
    assert site["SHARDS"] == "4"
    assert site["MODEL_ID"] == "Qwen/Qwen3.8-27B-FP8"
    assert site["HF_HOME"] == site["ROOT"] + "/hf"
    assert site["CLIENT_PYTHON"] == "/usr/bin/python3"
    without = MINIMAL.replace(f"MODEL_REVISION={REVISION}\n", "")
    with pytest.raises(SiteError) as err:
        read_site(_write(tmp_path, without))
    assert "MODEL_REVISION" in str(err.value)


def test_unknown_and_duplicate_keys_are_refused(tmp_path):
    with pytest.raises(SiteError) as err:
        read_site(_write(tmp_path, MINIMAL + "PARITION=x\n"))
    assert "PARITION" in str(err.value)
    with pytest.raises(SiteError):
        read_site(_write(tmp_path, MINIMAL + "PARTITION=other\n"))


def test_unsafe_site_values_are_refused(tmp_path):
    for bad in ("big Tiger", "a'b", 'a"b', "$HOME", "`id`", "x;y"):
        text = MINIMAL.replace("PARTITION=bigTiger", "PARTITION=" + bad)
        with pytest.raises(SiteError) as err:
            read_site(_write(tmp_path, text))
        assert "PARTITION" in str(err.value)
    with pytest.raises(SiteError) as err:
        read_site(_write(tmp_path, MINIMAL.replace("/project/acct/chromfig_vlm", "relative/path")))
    assert "ROOT" in str(err.value)
    for bad in ("0", "100"):
        with pytest.raises(SiteError) as err:
            read_site(_write(tmp_path, MINIMAL + "SHARDS=" + bad + "\n"))
        assert "SHARDS" in str(err.value)


def test_site_file_from_a_windows_editor_renders_lf(tmp_path):
    text = MINIMAL.replace("PARTITION=bigTiger", "PARTITION = bigTiger ").replace("\n", "\r\n")
    path = tmp_path / "site.env"
    path.write_bytes(b"\xef\xbb\xbf# site\r\n\r\n" + text.encode("utf-8"))
    site = read_site(path)
    assert site["PARTITION"] == "bigTiger"
    slurm = render_job_slurm(_template(), site, "bundle_0123456789ab")
    assert "\r" not in slurm
    assert "{{" not in slurm
    assert "#SBATCH --partition=bigTiger\n" in slurm
    assert "#SBATCH --time=01:30:00\n" in slurm
    assert "/bundles/bundle_0123456789ab}" in slurm
    env = render_site_env(site)
    assert "\r" not in env
    assert f': "${{MODEL_REVISION:={REVISION}}}"' in env
    assert "export MODEL_REVISION\n" in env


def test_example_site_is_refused_until_edited(tmp_path):
    example = job_payload() / "site.itiger.example"
    with pytest.raises(SiteError) as err:
        read_site(Path(str(example)))
    assert "ROOT" in str(err.value)
    edited = _write(tmp_path, example.read_text(encoding="utf-8").replace("<account>", "acct"))
    site = read_site(edited)
    assert site["PARTITION"] == "bigTiger"
    assert site["GPU_REQUEST"] == "gpu:rtx_6000:1"


def test_template_placeholder_without_value_is_refused(tmp_path):
    site = read_site(_write(tmp_path, MINIMAL))
    with pytest.raises(SiteError):
        render_job_slurm("{{NOPE}}", site, "b")


def test_bundle_name():
    assert bundle_name("0123456789abcdef0123") == "bundle_0123456789ab"
