"""Logging and result presentation shared by every pipeline module.

Two output modes were supported:

* **Script mode** (``python main.py``): figures and summary tables were written
  to ``results/py`` and every message was logged to the console and to a
  timestamped log file under ``results/py/logs``.
* **Notebook mode** (``ABC2027 UWB pipeline.ipynb``): figures and summary tables
  were displayed directly on the notebook page and were not written to disk.
  Only the artefacts that the pipeline itself or the challenge required
  (models, prediction CSVs, decoder-search records, ``submission.csv``) were
  stored under ``results/ipynb``.

No numerical routine depended on the output mode.
"""
from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import pandas as pd

if TYPE_CHECKING:  # pragma: no cover - imported for type hints only
    from .experiment_state import ExperimentState

LOGGER_NAME = "falltrack"
SEPARATOR = "=" * 76
SUBSEPARATOR = "-" * 76
LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)-26s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# The output mode was held in one module-level switch so that every stage
# presented its results consistently.
_INLINE_DISPLAY = False


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
def configure_logging(log_dir: Path | None = None, level: int = logging.INFO) -> Path | None:
    """The package logger was configured for console output and, optionally, a log file.

    Existing handlers were removed first so that re-running a notebook cell did
    not duplicate messages. The path of the created log file was returned.
    """
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    logger.addHandler(console)

    log_path = None
    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"run_{datetime.now():%Y%m%d_%H%M%S}.log"
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    return log_path


def get_logger(module_name: str) -> logging.Logger:
    """A child logger of the package logger was returned for one module."""
    short_name = module_name.rsplit(".", 1)[-1]
    return logging.getLogger(f"{LOGGER_NAME}.{short_name}")


def fmt_metric(value, digits: int = 4) -> str:
    """A metric was formatted for logging; missing (None/NaN) values were shown as ``n/a``."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 'n/a'
    return 'n/a' if number != number else f'{number:.{digits}f}'


def log_block(logger: logging.Logger, title: str, text: str) -> None:
    """A titled multi-line block (for example a table) was written to the log."""
    logger.info("%s\n%s", title, text)


# --------------------------------------------------------------------------- #
# Output mode
# --------------------------------------------------------------------------- #
def set_inline_display(enabled: bool) -> None:
    """Notebook (inline) or script (file) presentation was selected."""
    global _INLINE_DISPLAY
    _INLINE_DISPLAY = bool(enabled)


def inline_display_enabled() -> bool:
    """The currently selected presentation mode was reported."""
    return _INLINE_DISPLAY


def _display(obj) -> None:
    """An object was rendered on the notebook page through IPython."""
    from IPython.display import display

    display(obj)


def _display_heading(text: str) -> None:
    """A small bold heading was rendered above an inline result."""
    from IPython.display import Markdown, display

    display(Markdown(f"**{text}**"))


def _relative_label(path: Path) -> str:
    """A short ``name | folder`` label was produced for log messages."""
    return f"{path.name} | folder: {path.parent.name}"


# --------------------------------------------------------------------------- #
# Figures and tables
# --------------------------------------------------------------------------- #
def save_chart(
    experiment: "ExperimentState",
    figure,
    filename: str,
    *,
    directory: Path | None = None,
    dpi: int = 180,
    bbox_inches: str | None = "tight",
) -> Path | None:
    """A generated chart was displayed inline (notebook) or written to disk (script).

    The default destination was ``REPORT_DIR/figures``; the original per-chart
    folder, resolution and bounding-box settings were passed through unchanged.
    The figure was always closed afterwards to release memory.
    """
    logger = get_logger(__name__)
    try:
        if _INLINE_DISPLAY:
            _display(figure)
            logger.info("[CHART] %s displayed inline", filename)
            return None
        chart_dir = Path(directory) if directory is not None else experiment.REPORT_DIR / "figures"
        chart_dir.mkdir(parents=True, exist_ok=True)
        output_path = chart_dir / filename
        if bbox_inches is None:
            figure.savefig(output_path, dpi=dpi)
        else:
            figure.savefig(output_path, dpi=dpi, bbox_inches=bbox_inches)
        logger.info("[CHART] %s", _relative_label(output_path))
        return output_path
    finally:
        plt.close(figure)


def save_table(
    experiment: "ExperimentState",
    table: pd.DataFrame,
    filename: str,
    *,
    index: bool = False,
    title: str | None = None,
    directory: Path | None = None,
    log_contents: bool = False,
    float_digits: int | None = None,
) -> Path | None:
    """A results table was displayed inline (notebook) or written as CSV (script).

    In script mode the table could also be echoed to the log; ``float_digits``
    only affected that echoed/displayed copy, never the stored values.
    """
    logger = get_logger(__name__)
    shown = table.round(float_digits) if float_digits is not None else table
    if _INLINE_DISPLAY:
        _display_heading(title or filename)
        _display(shown)
        return None
    output_path = (Path(directory) if directory is not None else experiment.REPORT_DIR) / filename
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_path, index=index)
    if log_contents:
        log_block(logger, title or filename, shown.to_string(index=index))
    logger.info("[TABLE] %s", _relative_label(output_path))
    return output_path


def record_file(path: Path, kind: str = "FILE") -> None:
    """A stored artefact (model, configuration, record CSV) was announced in the log."""
    get_logger(__name__).info("[%s] %s", kind, _relative_label(Path(path)))
