"""ABC 2027 multi-radar UWB fall detection and temporal localisation.

One execution checks the recording splits, trains the models, evaluates
validation results, generates test predictions and benchmarks inference.
"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from experiment_state import ExperimentState
import warnings

import yaml

from data_processing import (
    configure,
    extract_recording_features,
    inspect_training_preview,
    summarise_dataset,
    visualise_radar_features,
)

from modeling import (
    calibrate_fusion,
    calibrate_neural_decoders,
    compare_gradient_boosting_holdout,
    configure_event_decoding,
    configure_neural_training,
    configure_overlap_purging,
    fit_neural_models,
    inspect_neural_architectures,
    prepare_neural_datasets,
    save_selected_configuration,
    train_gradient_boosting_stage,
    train_logistic_regression,
    train_random_forest_stage,
)

from stage4_tuning import run_stage4_tuning

from evaluation import (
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

warnings.filterwarnings("ignore")

SEPARATOR = "=" * 76
SUBSEPARATOR = "-" * 76


def print_header() -> None:
    """Show the complete experiment workflow."""
    print(f"\n{SEPARATOR}")
    print("  ABC 2027 | MULTI-RADAR UWB FALL DETECTION")
    print("  Continuous detection and temporal localisation")
    print(SEPARATOR)
    print("  STREAM CHECKS -> DATA -> TRAINING -> VALIDATION -> PREDICTION -> BENCHMARK")
    print(f"{SEPARATOR}\n", flush=True)


def print_stage( title: str) -> None:
    """Separate the main experiment stages."""
    print(f"\n{SEPARATOR}")
    print(f"  {title.upper()}")
    print(f"{SEPARATOR}", flush=True)


def run_step(label: str, function, experiment: ExperimentState) -> None:
    """Execute an operation and report its duration or failure."""
    print(f"\n  {SUBSEPARATOR}")
    print(f"  {label}")
    print(f"  {SUBSEPARATOR}", flush=True)
    started = perf_counter()

    try:
        function(experiment)
    except Exception as exc:
        elapsed = perf_counter() - started
        print(f"  [FAILED] {label} ({elapsed:.3f}s): {exc}", flush=True)
        raise

    elapsed = perf_counter() - started
    print(f"  [COMPLETE] {label} ({elapsed:.3f}s)", flush=True)


def load_settings(path: Path) -> dict:
    """Read the experiment settings from config.yaml."""
    with path.open("r", encoding="utf-8") as config_file:
        settings = yaml.safe_load(config_file) or {}
    if not isinstance(settings, dict):
        raise ValueError("Configuration must be a YAML mapping")
    return settings


def report_artifacts(experiment) -> None:
    """Summarise the experiment's saved charts and tables."""
    report_root = experiment.WORK_ROOT / "reports"
    charts = sorted(report_root.rglob("*.png")) if report_root.exists() else []
    tables = sorted(report_root.rglob("*.csv")) if report_root.exists() else []

    print(f"\n{SEPARATOR}")
    print("  EXPERIMENT COMPLETED")
    print(SEPARATOR)
    print(f"  Charts saved       : {len(charts)}")
    print(f"  CSV files saved    : {len(tables)}")
    print(f"  Reports folder     : {report_root.name}")
    print(f"  Models folder      : {experiment.MODEL_DIR.name}")
    print(f"{SEPARATOR}\n", flush=True)


def stage_1(experiment: ExperimentState) -> None:
    """Execute the documented pipeline stage 1."""
    print_stage("Recording split checks")
    run_step("Dataset paths, recording splits and experimental setup", configure, experiment)


def stage_2(experiment: ExperimentState) -> None:
    """Execute the documented pipeline stage 2."""
    print_stage("Dataset inspection")

    experiment.truth = experiment.load_ground_truth(
        experiment.EVENTS_CSV,
        ignore_flagged=True,
    )
    run_step("Recording metadata and fall-event distributions", summarise_dataset, experiment)
    run_step("Annotated fall preview and background diagnostics", inspect_training_preview, experiment)


def stage_3(experiment: ExperimentState) -> None:
    """Execute the documented pipeline stage 3."""
    print_stage("Feature extraction and model training")

    # Prepare the 56 radar-motion features and diagnostic visualisations.
    run_step("Radar preprocessing and 56-feature extraction", extract_recording_features, experiment)
    run_step("Radar signals, motion features and feature heatmap", visualise_radar_features, experiment)

    # Configure event postprocessing and source-overlap protection.
    run_step("Event decoder configuration", configure_event_decoding, experiment)
    run_step("Training overlap and calibration controls", configure_overlap_purging, experiment)

    # Fit the classical classifiers and calibrate their event decoders.
    run_step("Logistic Regression training and decoder calibration", train_logistic_regression, experiment)
    run_step("Gradient Boosting out-of-fold calibration", train_gradient_boosting_stage, experiment)
    run_step("Random Forest training and decoder calibration", train_random_forest_stage, experiment)
    run_step("Original Gradient Boosting held-out calibration", compare_gradient_boosting_holdout, experiment)

    # Prepare temporal windows and train the seven neural architectures.
    run_step("Neural experiment configuration", configure_neural_training, experiment)
    run_step("Temporal window datasets", prepare_neural_datasets, experiment)
    run_step("Neural architecture and input verification", inspect_neural_architectures, experiment)
    run_step("CNN, TCN and recurrent model training", fit_neural_models, experiment)
    run_step("Neural training and calibration curves", plot_neural_learning_curves, experiment)

    # Freeze the neural decoders and calibrated probability fusion.
    run_step("Neural event-decoder calibration", calibrate_neural_decoders, experiment)
    run_step("Multi-model probability fusion", calibrate_fusion, experiment)


def stage_4(experiment: ExperimentState) -> None:
    """Execute the documented pipeline stage 4."""
    print_stage("Top-four model selection, 3-fold GridSearchCV and validation")
    run_step("Select top four and tune classical/CNN-based models (3 folds)", run_stage4_tuning, experiment)

    run_step("Model-wise validation metrics", evaluate_validation, experiment)
    run_step("Validation comparisons and temporal-IoU charts", plot_validation_results, experiment)
    run_step("Fall probabilities and validation event timelines", plot_validation_timelines, experiment)


def stage_5(experiment: ExperimentState) -> None:
    """Execute the documented pipeline stage 5."""
    print_stage("Held-out testing and submission predictions")

    run_step("Validation and submission prediction exports", export_submissions, experiment)
    run_step("Inference on available test recordings", run_test_inference, experiment)
    run_step("Top three models: test prediction summary", display_test_results, experiment)

    if experiment.test_paths:
        run_step("First and last predicted test-event visualisations", plot_test_predictions, experiment)
    else:
        print("\n  [SKIPPED] Test-event visualisations: no test recordings available.", flush=True)


def stage_6(experiment: ExperimentState) -> None:
    """Execute the documented pipeline stage 6."""
    print_stage("Inference-time benchmarking")

    experiment.ALL_MODEL_NAMES = [
        *experiment.MODEL_NAMES,
        *experiment.NN_MODEL_NAMES,
        experiment.FUSION_NAME,
    ]
    run_step("Model inference-time table and bar chart", benchmark_model_inference, experiment)
    run_step("Average inference on all test streams", benchmark_test_inference, experiment)


def main() -> None:
    """Run explicit stages with typed experiment artifacts."""
    started = perf_counter()
    print_header()

    # Initialise the project paths and experiment settings.
    project_dir = Path(__file__).resolve().parent
    config_path = project_dir / "config.yaml"
    settings = load_settings(config_path)
    data_root = Path(settings.get("data_root", "."))

    if not data_root.is_absolute():
        data_root = (project_dir / data_root).resolve()

    experiment = ExperimentState(project_root=data_root, settings=settings)

    for stage in (stage_1, stage_2, stage_3, stage_4, stage_5, stage_6):
        stage(experiment)

    # Report generated files and the overall execution time.
    report_artifacts(experiment)
    print(f"  Total execution time: {(perf_counter() - started) / 60:.2f} minutes\n")

if __name__ == "__main__":
    main()
