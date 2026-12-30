"""Optional vision-model cross-check ("chromfig vlm").

This module holds only constants and the access to the job payload (the files that
run on the cluster). Standard library imports only, so that importing it stays light.
"""

from __future__ import annotations

import importlib.resources
import importlib.util
import sys
import types

READER_PROMPT_VERSION = "reader-d5e013603974"
CHECKER_PROMPT_VERSION = "checker-8485fdfaba2b"
PROMPT_VERSIONS: dict[str, str] = {
    "reader": READER_PROMPT_VERSION,
    "checker": CHECKER_PROMPT_VERSION,
}

STATEMENT_OF_LIMITS = (
    "This is a second reading by a vision-language model, not a verification. "
    "It does not check coordinates. In the pilot it missed 11 of 13 series that had been "
    "shifted onto a neighbouring curve and 6 of 8 curves that were only partly traced. "
    "A figure with no vision-model flag is not verified. "
    "Answers can differ between runs even at temperature 0."
)

# Relative payload path -> SHA-256 of the pilot file shipped byte for byte.
PAYLOAD_PINNED: dict[str, str] = {
    "vlm_client.py": "ca783d0fdd72429407367424928cf550ba7ea49e23281b0b5a4d36e71447656c",
    "merge_shards.py": "f55f5af21b68f7641ee2f9052587c47a3c4f79f2e179c321344af39997c439c7",
    "smoke_report.py": "0217c922e8cdf940bc9f86ddcc106ebc71c359594e59d9551fd27ff298e149c6",
    "fake_server.py": "4f47fe23e5722c3a105a7d1a6643bb926b22589b4a24064650095e61708d1ee7",
    "model_params.sh": "2ec70084e12764ded0c462732f2ebb2cdab8dd5503ac453beb7ac9e89387281a",
    "start_server.sh": "87a7170d9f56707145fc542f6093fa9f83bfe96f17b97ca733c477f5bca58c96",
    "vllm0191_cu129.lock": "b0ca2e240e77553a8bbc136ddda512c0011e6495704ec5db7eb82c2db9db4052",
    "prompts/reader_prompt.txt": "56bad0779482fdfb9475fea6b6b634e9113e7189211400f4de49c89fb4c6573e",
    "prompts/reader_schema.json": "628d71711bbd353497f1291b225705b3e87a7da294a914d40b1defa5ec0d1469",
    "prompts/checker_prompt.txt": "317cd9e4428749a221b17d612e4f354e9f5642b3be11c45d0bf9f6d46c1eb5f8",
    "prompts/checker_schema.json": "f7a0a162be525f17fcbd67306e28b63f344dafaa5dd0a595638f6677a5dbc2f9",
}


def job_payload() -> "importlib.resources.abc.Traversable":
    """The packaged folder of files that run inside the cluster job."""
    return importlib.resources.files("chromfig.vlm") / "job"


def load_job_module(name: str) -> types.ModuleType:
    """Load ``job/<name>.py`` under a private module name, without writing bytecode.

    The source is compiled and executed into a fresh module whose ``__file__`` is the
    real path (the client derives its prompt folder from it), so nothing is written
    into the payload folder.
    """
    with importlib.resources.as_file(job_payload() / f"{name}.py") as path:
        source = path.read_text(encoding="utf-8")
        module_name = f"_chromfig_vlm_job_{name}"
        spec = importlib.util.spec_from_file_location(module_name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            exec(compile(source, str(path), "exec"), module.__dict__)
        except BaseException:
            sys.modules.pop(module_name, None)
            raise
        return module
