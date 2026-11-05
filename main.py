"""ABC 2027 multi-radar UWB fall detection and temporal localisation (script entry point).

One execution checked the recording splits, trained the models, evaluated the
validation results, generated the test predictions and benchmarked inference.
All figures, tables, models, logs and ``submission.csv`` were written to
``results/py``.

Usage
-----
    python main.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

# A non-interactive backend was selected so that figures were only written to disk.
matplotlib.use("Agg")

from falltrack.pipeline import run_all  # noqa: E402  (imported after the backend was set)


def main() -> None:
    """The complete six-stage pipeline was executed in script mode."""
    run_all(Path(__file__).resolve().parent, mode="py")


if __name__ == "__main__":
    main()
