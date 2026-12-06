"""Seven-stage orchestration shared by ``main.py`` and the Jupyter notebook.

Stage 1  Recording split checks        Stage 4  Top-four tuning and validation
Stage 2  Dataset inspection            Stage 5  Test predictions and submission
Stage 3  Features and model training   Stage 6  Inference-time benchmarking
Stage 7  0.1 s bin experiment with the two best individual models (runs last;
         Stages 1-6 and the submission are not affected)

Each step was executed through :func:`run_step`, which logged its title,
duration and outcome.
"""
from __future__ import annotations

import warnings
from pathlib import Path
from time import perf_counter

import yaml

from falltrack.feature_ablation import run_feature_ablation

from .data_processing import (
    configure,
    extract_recording_features,
    inspect_training_preview,
    summarise_dataset,
    visualise_radar_features,
)
from .evaluation import (
    analyse_onset_errors,
    benchmark_model_inference,
    benchmark_test_inference,
    display_test_results,
    evaluate_validation,
    export_submissions,
    plot_neural_learning_curves,
    plot_test_predictions,
    plot_validation_results,
    plot_validation_timelines,
    run_test_inference,
)
from .experiment_state import ExperimentState
from .modeling import (
    calibrate_fusion,
    calibrate_neural_decoders,
    compare_gradient_boosting_holdout,
    configure_event_decoding,
    configure_neural_training,
    configure_overlap_purging,
    fit_neural_models,
    inspect_neural_architectures,
    prepare_neural_datasets,
    train_gradient_boosting_stage,
    train_logistic_regression,
    train_random_forest_stage,
)
from .reporting import (
    SEPARATOR,
    SUBSEPARATOR,
    configure_logging,
    get_logger,
    inline_display_enabled,
    set_inline_display,
)
from .fine_bin_experiment import run_fine_bin_experiment
from .model_tuning import run_model_tuning

log = get_logger(__name__)


# =========================================================================== #
# Set-up helpers
# =========================================================================== #
def load_settings(path: Path) -> dict:
    """The experiment settings were read from ``config.yaml``."""
    with Path(path).open("r", encoding="utf-8") as config_file:
        settings = yaml.safe_load(config_file) or {}
    if not isinstance(settings, dict):
        raise ValueError("Configuration must be a YAML mapping")
    return settings


def build_experiment(project_dir: Path, mode: str = "py") -> ExperimentState:
    """Logging, presentation mode and the experiment state were prepared for one run.

    ``mode="py"`` wrote results (and a log file) to ``results/py``;
    ``mode="ipynb"`` displayed figures and tables inline and stored only the
    required artefacts in ``results/ipynb``.
    """
    if mode not in {"py", "ipynb"}:
        raise ValueError("mode must be 'py' or 'ipynb'")
    warnings.filterwarnings("ignore")
    project_dir = Path(project_dir).resolve()
    output_root = project_dir / "results" / mode
    output_root.mkdir(parents=True, exist_ok=True)

    set_inline_display(mode == "ipynb")
    log_file = configure_logging(output_root / "logs" if mode == "py" else None)

    settings = load_settings(project_dir / "config.yaml")
    data_root = Path(settings.get("data_root", "."))
    if not data_root.is_absolute():
        data_root = (project_dir / data_root).resolve()

    print_header()
    log.info("Configuration: %s", project_dir / "config.yaml")
    log.info("Run mode: %s | results folder: %s", mode, output_root)
    if log_file is not None:
        log.info("Log file: %s", log_file)
    return ExperimentState(project_root=data_root, settings=settings, output_root=output_root)


def print_header() -> None:
    """The experiment banner and stage overview were logged."""
    log.info(SEPARATOR)
    log.info("ABC 2027 | MULTI-RADAR UWB FALL DETECTION")
    log.info("Continuous detection and temporal localisation")
    log.info("STREAM CHECKS -> DATA -> TRAINING -> VALIDATION -> PREDICTION -> BENCHMARK")
    log.info(SEPARATOR)


def print_stage(title: str) -> None:
    """A banner separating the main experiment stages was logged."""
    log.info(SEPARATOR)
    log.info(title.upper())
    log.info(SEPARATOR)


def run_step(label: str, function, experiment: ExperimentState) -> None:
    """One pipeline step was executed and its duration or failure was reported."""
    log.info(SUBSEPARATOR)
    log.info("> %s", label)
    started = perf_counter()

    try:
        function(experiment)
    except Exception as exc:
        elapsed = perf_counter() - started
        log.error("[FAILED] %s (%.3fs): %s", label, elapsed, exc)
        raise

    elapsed = perf_counter() - started
    log.info("[COMPLETE] %s (%.3fs)", label, elapsed)


# =========================================================================== #
# The seven stages
# =========================================================================== #
def stage_1(experiment: ExperimentState) -> None:
    """Stage 1: dataset paths, recording splits and experimental set-up were checked."""
    print_stage("Stage 1 | Recording split checks")
    run_step("Dataset paths, recording splits and experimental setup", configure, experiment)


def stage_2(experiment: ExperimentState) -> None:
    """Stage 2: annotations were loaded and the dataset was inspected."""
    print_stage("Stage 2 | Dataset inspection")

    # Low-quality and needs-review events were treated as ignore zones,
    # matching the official test-scoring rule.
    experiment.truth = experiment.load_ground_truth(
        experiment.EVENTS_CSV,
        ignore_flagged=True,
    )
    run_step("Recording metadata and fall-event distributions", summarise_dataset, experiment)
    run_step("Annotated fall preview and background diagnostics", inspect_training_preview, experiment)


# Stage 3 was split into five ordered parts so that the notebook could show
# each part in its own cell; ``stage_3`` ran them in exactly the same order.
def stage_3a_features(experiment: ExperimentState) -> None:
    """Stage 3a: the 56 radar-motion features and diagnostic visualisations were prepared."""
    print_stage("Stage 3 | Feature extraction and model training")
    run_step("Radar preprocessing and 56-feature extraction", extract_recording_features, experiment)
    run_step("Radar signals, motion features and feature heatmap", visualise_radar_features, experiment)


def stage_3b_decoding_setup(experiment: ExperimentState) -> None:
    """Stage 3b: event post-processing and source-overlap protection were configured."""
    run_step("Event decoder configuration", configure_event_decoding, experiment)
    run_step("Training overlap and calibration controls", configure_overlap_purging, experiment)


def stage_3c_classical(experiment: ExperimentState) -> None:
    """Stage 3c: the classical classifiers were fitted and their event decoders calibrated."""
    run_step("Logistic Regression training and decoder calibration", train_logistic_regression, experiment)
    run_step("Gradient Boosting out-of-fold calibration", train_gradient_boosting_stage, experiment)
    run_step("Random Forest training and decoder calibration", train_random_forest_stage, experiment)
    run_step("Original Gradient Boosting held-out calibration", compare_gradient_boosting_holdout, experiment)


def stage_3d_neural(experiment: ExperimentState) -> None:
    """Stage 3d: temporal windows were prepared and the seven neural architectures trained."""
    run_step("Neural experiment configuration", configure_neural_training, experiment)
    run_step("Temporal window datasets", prepare_neural_datasets, experiment)
    run_step("Neural architecture and input verification", inspect_neural_architectures, experiment)
    run_step("CNN, TCN and recurrent model training", fit_neural_models, experiment)
    run_step("Neural training and calibration curves", plot_neural_learning_curves, experiment)


def stage_3e_calibration(experiment: ExperimentState) -> None:
    """Stage 3e: the neural decoders and the calibrated probability fusion were frozen."""
    run_step("Neural event-decoder calibration", calibrate_neural_decoders, experiment)
    run_step("Multi-model probability fusion", calibrate_fusion, experiment)


def stage_3(experiment: ExperimentState) -> None:
    """Stage 3: features were extracted and all classical and neural models were trained and calibrated."""
    stage_3a_features(experiment)
    stage_3b_decoding_setup(experiment)
    stage_3c_classical(experiment)
    stage_3d_neural(experiment)
    stage_3e_calibration(experiment)


def stage_4a_tuning(experiment: ExperimentState) -> None:
    """Stage 4a: the top four models were shortlisted and tuned with grouped 3-fold CV."""
    print_stage("Stage 4 | Top-four model selection, 3-fold GridSearchCV and validation")
    run_step("Select top four and tune classical/CNN-based models (3 folds)", run_model_tuning, experiment)


def stage_4b_validation(experiment: ExperimentState) -> None:
    """Stage 4b: all frozen models were evaluated on the held-out validation recordings."""
    run_step("Model-wise validation metrics", evaluate_validation, experiment)
    run_step("Validation comparisons and temporal-IoU charts", plot_validation_results, experiment)
    run_step("Fall probabilities and validation event timelines", plot_validation_timelines, experiment)
    run_step("BiLSTM onset-error distribution", analyse_onset_errors, experiment)


def stage_4(experiment: ExperimentState) -> None:
    """Stage 4: the top four models were tuned and all frozen models were validated."""
    stage_4a_tuning(experiment)
    stage_4b_validation(experiment)


def stage_5a_ablation(experiment: ExperimentState) -> None:
    """Stage 5a: the best neural model was retrained without each feature group (report-only)."""
    print_stage("Stage 5 | Additional experiments: feature ablation and 0.1 s bins")
    run_step("Retrain the best model without each feature group", run_feature_ablation, experiment)


def stage_5b_fine_bin(experiment: ExperimentState) -> None:
    """Stage 5b: the top two individual models were re-run with 0.1 s feature bins."""
    run_step("Retrain, recalibrate and validate the top two models at 0.1 s", run_fine_bin_experiment, experiment)


def stage_5(experiment: ExperimentState) -> None:
    """Stage 5: the feature ablation and the 0.1 s bin experiment were run (both report-only)."""
    stage_5a_ablation(experiment)
    stage_5b_fine_bin(experiment)


def stage_6(experiment: ExperimentState) -> None:
    """Stage 6: submission files were exported and the test recordings were predicted."""
    print_stage("Stage 6 | Held-out testing and submission predictions")

    run_step("Validation and submission prediction exports", export_submissions, experiment)
    run_step("Inference on available test recordings", run_test_inference, experiment)
    run_step("Top three models: test prediction summary", display_test_results, experiment)

    if experiment.test_paths:
        run_step("First and last predicted test-event visualisations", plot_test_predictions, experiment)
    else:
        log.info("[SKIPPED] Test-event visualisations: no test recordings available.")


def stage_7(experiment: ExperimentState) -> None:
    """Stage 7: inference time was benchmarked for every final model."""
    print_stage("Stage 7 | Inference-time benchmarking")

    experiment.ALL_MODEL_NAMES = [
        *experiment.MODEL_NAMES,
        *experiment.NN_MODEL_NAMES,
        experiment.FUSION_NAME,
    ]
    run_step("Model inference-time table and bar chart", benchmark_model_inference, experiment)
    run_step("Average inference on all test streams", benchmark_test_inference, experiment)


STAGES = (stage_1, stage_2, stage_3, stage_4, stage_5, stage_6, stage_7)


def report_artifacts(experiment: ExperimentState, started: float | None = None) -> None:
    """The saved charts, tables and model files of the run were summarised."""
    output_root = experiment.OUTPUT_ROOT
    report_root = output_root / "reports"
    charts = sorted(report_root.rglob("*.png")) if report_root.exists() else []
    tables = sorted(report_root.rglob("*.csv")) if report_root.exists() else []
    submission = output_root / "submission.csv"

    log.info(SEPARATOR)
    log.info("EXPERIMENT COMPLETED")
    log.info(SEPARATOR)
    if inline_display_enabled():
        log.info("Charts             : displayed inline (not saved)")
    else:
        log.info("Charts saved       : %d", len(charts))
    log.info("CSV files saved    : %d", len(tables))
    log.info("Results folder     : %s", output_root)
    log.info("Models folder      : %s", experiment.MODEL_DIR)
    log.info("Submission file    : %s", submission if submission.is_file() else "not created (no test streams)")
    if started is not None:
        log.info("Total execution time: %.2f minutes", (perf_counter() - started) / 60)
    log.info(SEPARATOR)


def run_all(project_dir: Path, mode: str = "py") -> ExperimentState:
    """All seven stages were executed in order and the generated artefacts were reported."""
    started = perf_counter()
    experiment = build_experiment(project_dir, mode)
    for stage in STAGES:
        stage(experiment)
    report_artifacts(experiment, started)
    return experiment
