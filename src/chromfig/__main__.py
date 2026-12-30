"""Entry point for ``python -m chromfig``."""

from __future__ import annotations

from .cli import main

if __name__ == "__main__":  # worker processes re-import this module and must not start a new run
    raise SystemExit(main())
