"""Named experiment artefacts shared by the six explicit pipeline stages.

Unlike a ``SimpleNamespace``, the available fields were declared and documented
here so that the inputs and outputs of each stage were discoverable. Stage
functions received an :class:`ExperimentState` and populated its typed outputs.
The original numerical routines were preserved; only their data dependencies
were made visible.

Note
----
The model-tuning neural overrides (``NN_TUNED_OPTIMIZER``, ``NN_TUNED_DEPTH_VARIANT``,
``NN_TUNED_DROPOUT`` ...) were deliberately *not* declared as fields. The
trainer read them with ``getattr(..., default)`` and model tuning removed them again
with ``delattr``; declaring them with a ``None`` default would have replaced
the intended defaults.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ExperimentState:
    """Inputs and stage outputs of a single reproducible experiment."""

    project_root: Path                 # Folder holding streams/, src/abc2027 and metadata CSVs.
    settings: dict[str, Any]           # Parsed config.yaml.
    output_root: Path | None = None    # results/py or results/ipynb (defaults to project_root).

    # ---- Paths and configuration ---------------------------------------- #
    CACHE_DIR: Path = None
    COMPOSITION_CSV: Path = None
    EVENTS_CSV: Path = None
    MODEL_DIR: Path = None
    NN_SAVED_MODELS_DIR: Any = None
    OUTPUT_ROOT: Path = None
    PREVIEW_DIR: Any = None
    REPORT_DIR: Path = None
    STREAMS_DIR: Path = None
    SUBMISSION_DIR: Any = None
    SUBMISSION_FIELDS: Any = None
    TEST_DIR: Path = None
    TRAIN_DIR: Path = None
    WORK_ROOT: Path = None

    # ---- Input streams and features ------------------------------------- #
    FEATURE_VERSION: Any = None
    NN_INPUT_FEATURES: Any = None
    NN_LABELS: Any = None
    TEST_FEATURES: Any = None
    TEST_PATHS: Any = None
    TRAIN_IDS: Any = None
    VAL_DURATIONS: Any = None
    VAL_IDS: Any = None
    X_all: dict[str, Any] = None
    test_paths: Any = None
    train_paths: Any = None
    truth: Any = None
    val_paths: Any = None

    # ---- Model training and calibration --------------------------------- #
    BOUNDARY_MARGIN_S: Any = None
    CLASSICAL_CAL_GRIDS: Any = None
    CLASSICAL_CAL_REPORTS: Any = None
    CLASSICAL_CORRECTIONS: Any = None
    CLASSICAL_DECODERS: Any = None
    CLASSICAL_MODELS: Any = None
    DECODER_CANDIDATES: Any = None
    FUSION_DECODER: Any = None
    FUSION_MEMBERS: Any = None
    FUSION_NAME: Any = None
    FUSION_WEIGHTS: Any = None
    MODEL_NAMES: Any = None
    NN_BATCH_SIZE: Any = None
    NN_BIN_S: Any = None
    NN_CALIB_EARLY_SAMPLES: Any = None
    NN_CALIB_IDS: Any = None
    NN_CAL_PROBS: Any = None
    NN_CAL_REPORTS: Any = None
    NN_DEVICE: Any = None
    NN_FACTORIES: Any = None
    NN_FIT_IDS: Any = None
    NN_INFERENCE_BATCH: Any = None
    NN_LEARNING_CURVES: dict[str, Any] = None
    NN_LEARNING_RATE: Any = None
    NN_MAX_EPOCHS: Any = None
    NN_MEAN: Any = None
    NN_MODEL_NAMES: Any = None
    NN_NORMALIZED: Any = None
    NN_PATIENCE: Any = None
    NN_REPORTS: Any = None
    NN_SAMPLES_PER_EPOCH: Any = None
    NN_SEED: Any = None
    NN_SELECTED_CORRECTIONS: Any = None
    NN_SELECTED_DECODERS: Any = None
    NN_STD: Any = None
    NN_TRAINED: dict[str, Any] = None
    NN_TRAIN_ALLOWED: Any = None
    NN_WEIGHT_DECAY: Any = None
    NN_WINDOW_BINS: Any = None
    PURGE_MARGIN_S: Any = None
    TUNING_TOP4: Any = None
    TUNED_PARAMETERS: dict[str, Any] = field(default_factory=dict)

    # ---- Results and reporting ------------------------------------------ #
    ALL_MODEL_NAMES: Any = None
    BENCHMARK_STREAM_ID: Any = None
    SUBMISSION_MODELS: Any = None
    TEST_RESULTS: dict[str, Any] = None
    TEST_TOP3_TABLE: Any = None
    VALIDATION_EXPORTS: Any = None
    VALIDATION_RESULTS: dict[str, Any] = None
    VALIDATION_TABLE: Any = None
    INFERENCE_TABLE: Any = None
    TEST_INFERENCE_SUMMARY: Any = None
    FINE_BIN_TABLE: Any = None          # Stage 7: 0.2 s vs 0.1 s comparison.

    # ---- Runtime settings and helper functions -------------------------- #
    BIN_S: Any = None
    CHUNK_FRAMES: Any = None
    DEVICE: Any = None
    FORCE_RECOMPUTE: Any = None
    FRAMES_PER_BIN: Any = None
    IGNORE_MARGIN_S: Any = None
    PREVIEW_EVENT_NUMBER: Any = None
    PREVIEW_MARGIN: Any = None
    PREVIEW_MAX_EVENTS: Any = None
    PREVIEW_STREAM: Any = None
    RANDOM_SEED: int = None
    RANGE_BINS: Any = None
    RATE_HZ: Any = None
    REQUIRED_RADARS: Any = None
    REUSE_SAVED_NEURAL_CHECKPOINTS: Any = None
    RUN_FULL_TRAINING: Any = None
    SECONDS_AFTER: Any = None
    SECONDS_BEFORE: Any = None
    TAU_S: Any = None
    X_train: Any = None
    _match_stream: Any = None
    benchmark_features: Any = None
    benchmark_ids: Any = None
    calib_early_loader: Any = None
    composition_by_sid: Any = None
    difference_energy: Any = None
    durations: Any = None
    ema_alpha: Any = None
    ev_end: Any = None
    ev_start: Any = None
    evaluate: Any = None
    load_ground_truth: Any = None
    nn_fit_dataset: Any = None
    residual_energy: Any = None
    start_joins: Any = None
    subtract_background: Any = None
    times: Any = None
    validate_predictions: Any = None
    weight_tensor: Any = None
    y_train: Any = None
