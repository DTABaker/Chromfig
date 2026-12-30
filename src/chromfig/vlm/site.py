"""Site file of the cluster (partition, paths, model revision) and the job script it produces.

Standard library only. The site file is a plain ``KEY=value`` list; every value is
restricted to a character set that is safe inside a shell script and an ``#SBATCH`` line.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Mapping, Optional

# key -> default; None means required. "<ROOT>/hf" for HF_HOME is filled in read_site.
SITE_KEYS: dict[str, Optional[str]] = {
    "PARTITION": None,
    "GPU_REQUEST": None,
    "CPUS": "8",
    "MEMORY": "64G",
    "TIME_LIMIT": "01:30:00",
    "NICE": "100",
    "ROOT": None,
    "MODEL_ID": "Qwen/Qwen3.8-27B-FP8",
    "MODEL_REVISION": None,
    "HF_HOME": "<ROOT>/hf",
    "SHARDS": "4",
    "SERVER_BASE_PYTHON": None,
    "CLIENT_PYTHON": "/usr/bin/python3",
}

_VALUE = re.compile(r"[A-Za-z0-9._/:@%+=,-]+")
_PLACEHOLDER = re.compile(r"\{\{([A-Z_]+)\}\}")

# (exported name, site key), in the order written to the environment file
_ENV_NAMES = (
    ("CHROMFIG_VLM_ROOT", "ROOT"),
    ("MODEL_ID", "MODEL_ID"),
    ("MODEL_NAME", "MODEL_ID"),
    ("MODEL_REVISION", "MODEL_REVISION"),
    ("HF_HOME", "HF_HOME"),
    ("SHARDS", "SHARDS"),
    ("SERVER_BASE_PYTHON", "SERVER_BASE_PYTHON"),
    ("CLIENT_PYTHON", "CLIENT_PYTHON"),
)


class SiteError(ValueError):
    """The site file or the job template cannot be used."""


def bundle_name(bundle_id: str) -> str:
    return "bundle_" + bundle_id[:12]


def read_site(path: Path) -> dict[str, str]:
    """Read and validate a site file; returns every key with defaults filled in."""
    text = Path(path).read_text(encoding="utf-8-sig")
    found: dict[str, str] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not sep:
            raise SiteError(f"{path}: line {number} is not KEY=value")
        if key not in SITE_KEYS:
            raise SiteError(f"{path}: unknown key {key} (line {number})")
        if key in found:
            raise SiteError(f"{path}: key {key} is given twice (line {number})")
        found[key] = value

    site: dict[str, str] = {}
    for key, default in SITE_KEYS.items():
        if key in found:
            value = found[key]
        elif default is None:
            raise SiteError(f"{path}: required key {key} is missing")
        else:
            value = default.replace("<ROOT>", site.get("ROOT", ""))
        if not _VALUE.fullmatch(value):
            raise SiteError(f"{path}: value of {key} is empty or has characters outside [A-Za-z0-9._/:@%+=,-]")
        if key == "ROOT" and not value.startswith("/"):
            raise SiteError(f"{path}: ROOT must be an absolute POSIX path")
        site[key] = value
    if not site["SHARDS"].isdigit() or not 1 <= int(site["SHARDS"]) <= 99:
        raise SiteError(f"{path}: SHARDS must be an integer from 1 to 99")
    return site


def render_job_slurm(template: str, site: Mapping[str, str], bundle_name: str) -> str:
    """Fill the {{KEY}} placeholders of the job template; the result uses LF line ends."""
    values = dict(site)
    values["BUNDLE_NAME"] = bundle_name

    def fill(match: "re.Match[str]") -> str:
        key = match.group(1)
        if key not in values:
            raise SiteError(f"template placeholder {{{{{key}}}}} has no value")
        return values[key]

    rendered = _PLACEHOLDER.sub(fill, template)
    return "\n".join(rendered.splitlines()) + "\n"


def render_site_env(site: Mapping[str, str]) -> str:
    """Shell lines that set the site's values unless the submission environment already did."""
    lines = []
    for name, key in _ENV_NAMES:
        lines.append(f': "${{{name}:={site[key]}}}"')
        lines.append(f"export {name}")
    return "\n".join(lines) + "\n"
