"""Quick structural inspection of one ABC2027 HDF5 recording.

The datasets, shapes, data types and radar summary of a recording were logged.

Usage
-----
    python tools/inspect_test_recording.py                      # streams/test/stream_00.h5
    python tools/inspect_test_recording.py streams/val/stream_01.h5
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import h5py

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RECORDING = PROJECT_ROOT / "streams" / "test" / "stream_00.h5"

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S")
log = logging.getLogger("inspect_recording")


def inspect(path: Path) -> None:
    """The datasets and radar CIR layout of one recording were reported."""
    with h5py.File(path, "r") as f:
        log.info("File: %s", path.name)
        log.info("Datasets: %s", list(f.keys()))

        # Every dataset and its metadata were listed.
        for name, data in f.items():
            log.info("%s | shape=%s | dimensions=%d | dtype=%s | description=%s",
                     name, data.shape, data.ndim, data.dtype,
                     data.attrs.get("description", "Not available"))

        # The radar CIR array was summarised (I and Q halves of each range profile).
        cir = f["cir"]
        radars, frames, values = cir.shape
        log.info("--- Radar summary ---")
        log.info("Number of radars: %d", radars)
        log.info("Number of frames: %d", frames)
        log.info("Values per frame: %d | complex range bins: %d", values, values // 2)
        log.info("I component shape: %s", cir[:, :1, :values // 2].shape)
        log.info("Q component shape: %s", cir[:, :1, values // 2:].shape)
        log.info("Radar serial numbers: %s", f["radar_serials"][:])
        log.info("Recording duration (s): %s", round(float(f["t"][-1] - f["t"][0]), 3))


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_RECORDING
    if not target.is_absolute():
        target = (PROJECT_ROOT / target) if not target.exists() else target
    inspect(target)
