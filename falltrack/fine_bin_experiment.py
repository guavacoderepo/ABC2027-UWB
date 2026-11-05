"""Stage 7: 0.1-second bin experiment with the two best individual models.

The two best individual models of the main 0.2 s run (ranked by held-out
validation F1; the fusion model was excluded) were retrained and recalibrated
at a finer feature resolution, and their validation results were compared with
the 0.2 s versions.

Design (fixed for this experiment):

* Features: the same 56 features, computed from 5-frame (0.1 s) bins. All
  smoothing windows of the feature extractor were defined in seconds and so
  kept the same time spans.
* Neural window: the temporal context of the main run was kept. 31 bins x 0.2 s
  = 6.2 s became 61 bins x 0.1 s = 6.1 s (the nearest odd window), so only
  the time resolution changed.
* Decoder grid: identical thresholds, minimum durations and merge gaps (all in
  seconds); probability smoothing used 1/5/9/13 bins, approximately the same
  durations as 1/3/5/7 bins at 0.2 s.
* Training protocol, seeds, calibration streams, source-overlap purging and
  any hyper-parameters accepted during model tuning were carried over unchanged.
* The experiment was report-only: the submission and all Stage 1-6 results were
  kept from the 0.2 s run.

The experiment ran on a shallow copy of the experiment state with fresh
containers, so no result of Stages 1-6 (models, decoders, submission) changed.
Its outputs were written to ``reports/fine_bin_100ms`` and ``models/fine_bin_100ms``.
"""
from __future__ import annotations

import copy
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .data_processing import extract_features, stream_id_from_path
from .evaluation import evaluate_frozen, summary_row
from .experiment_state import ExperimentState
from .hyperparameter_tuning import fit_tuned
from .modeling import (
    NN_ARCHITECTURES,
    build_decoder_grid,
    calibrate_neural_decoders,
    compare_gradient_boosting_holdout,
    configure_neural_training,
    fit_and_save_classical,
    prepare_neural_datasets,
    prepare_training_data,
    save_neural_checkpoint,
    train_neural_model,
)
from .reporting import fmt_metric, get_logger, save_chart, save_table

log = get_logger(__name__)

FINE_SMOOTHING_WINDOWS = (1, 5, 9, 13)
COMPARISON_METRICS = ['Ranking F1', 'False alarms/h', 'Median start error (s)',
                      'F1 0.1', 'F1 0.3', 'F1 0.5', 'F1 0.7']


def select_top_models(experiment: ExperimentState, count: int) -> list[str]:
    """The best individual models were selected by validation ranking F1 (fusion excluded)."""
    individual = [*experiment.MODEL_NAMES, *experiment.NN_MODEL_NAMES]
    ranked = experiment.VALIDATION_TABLE.loc[individual].sort_values(
        ['Ranking F1', 'False alarms/h', 'Median start error (s)'],
        ascending=[False, True, True],
        na_position='last',
    )
    return list(ranked.index[:count])


def _fine_state(experiment: ExperimentState, bin_s: float) -> ExperimentState:
    """A copy of the experiment state was prepared for the finer bin resolution.

    Every container written by the training routines was replaced, so the main
    experiment's models, decoders and tables were never modified.
    """
    fine = copy.copy(experiment)
    tag = f'fine_bin_{int(round(bin_s * 1000))}ms'
    fine.BIN_S = bin_s
    fine.FRAMES_PER_BIN = int(round(bin_s * experiment.RATE_HZ))
    fine.REPORT_DIR = experiment.REPORT_DIR.parent / tag
    fine.MODEL_DIR = experiment.MODEL_DIR / tag
    fine.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    fine.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    fine.MODEL_NAMES = []
    fine.CLASSICAL_MODELS = {}
    fine.CLASSICAL_DECODERS = {}
    fine.CLASSICAL_CORRECTIONS = {}
    fine.CLASSICAL_CAL_REPORTS = {}
    fine.CLASSICAL_CAL_GRIDS = {}
    fine.NN_TRAINED = {}
    fine.NN_LEARNING_CURVES = {}
    fine.NN_SELECTED_DECODERS = {}
    fine.NN_SELECTED_CORRECTIONS = {}
    fine.NN_FACTORIES = NN_ARCHITECTURES
    fine.DECODER_CANDIDATES = build_decoder_grid(FINE_SMOOTHING_WINDOWS)
    return fine


def _extract_fine_features(fine: ExperimentState) -> None:
    """The 56 features of every training and validation stream were extracted at the fine resolution."""
    fine.X_all, fine.durations = {}, {}
    for path in fine.train_paths + fine.val_paths:
        sid = stream_id_from_path(fine, path)
        fine.X_all[sid], fine.durations[sid] = extract_features(
            fine, path, bin_s=fine.BIN_S, cache_dir=fine.CACHE_DIR,
            chunk_frames=fine.CHUNK_FRAMES, force=fine.FORCE_RECOMPUTE,
        )
    fine.VAL_DURATIONS = {sid: fine.durations[sid] for sid in fine.VAL_IDS}
    log.info('Fine-resolution feature streams: %d | bin: %s s | bins in %s: %d',
             len(fine.X_all), fine.BIN_S, fine.TRAIN_IDS[0], len(fine.X_all[fine.TRAIN_IDS[0]]))


def _train_classical(fine: ExperimentState, name: str) -> None:
    """A classical model was retrained and recalibrated with the Stage-3 protocol at the fine resolution."""
    family = 'GradientBoosting' if name.startswith('GradientBoosting') else name
    if name == 'GradientBoostingHoldout':
        # The hold-out variant shared the Gradient Boosting classifier, which was fitted first.
        if 'GradientBoosting' not in fine.CLASSICAL_MODELS:
            fit_and_save_classical(fine, 'GradientBoosting', partial(fit_tuned, fine, family), tune_boundary=True)
        compare_gradient_boosting_holdout(fine)
    else:
        fit_and_save_classical(fine, name, partial(fit_tuned, fine, family),
                               tune_boundary=(name == 'GradientBoosting'))


def _tuned_overrides(experiment: ExperimentState, name: str) -> dict:
    """Any model-tuning hyper-parameters accepted for a neural model were read from its 0.2 s checkpoint."""
    path = experiment.NN_SAVED_MODELS_DIR / f'{name}_model.pt'
    if not path.is_file():
        return {}
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    return dict(checkpoint.get('training_info', {}).get('tuned_hyperparameters', {}))


def context_window_bins(experiment: ExperimentState, bin_s: float) -> int:
    """The odd number of fine bins closest to the main run's window duration was returned (31 x 0.2 s -> 61 x 0.1 s)."""
    bins = int(round(experiment.NN_WINDOW_BINS * experiment.BIN_S / bin_s))
    return bins if bins % 2 else bins - 1


def _train_neural(experiment: ExperimentState, fine: ExperimentState, names: list[str]) -> None:
    """The selected neural models were retrained with AP early stopping and recalibrated."""
    configure_neural_training(fine)
    # The window was widened so that the networks saw the same ~6 s of context.
    fine.NN_WINDOW_BINS = context_window_bins(experiment, fine.BIN_S)
    fine.NN_MODEL_NAMES = list(names)          # Only the selected architectures were trained.
    prepare_neural_datasets(fine)
    for name in names:
        overrides = _tuned_overrides(experiment, name)
        for key, value in overrides.items():
            setattr(fine, key, value)
        if overrides:
            log.info('%s | tuned settings carried over: %s', name, overrides)
        log.info('Training %s at %s s bins (window %d bins = %.1f s)',
                 name, fine.BIN_S, fine.NN_WINDOW_BINS, fine.NN_WINDOW_BINS * fine.BIN_S)
        torch.manual_seed(fine.NN_SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(fine.NN_SEED)
        model, curve, info = train_neural_model(fine, name)
        if overrides:
            info['tuned_hyperparameters'] = overrides
        save_neural_checkpoint(fine, name, model, curve, info)
        fine.NN_TRAINED[name] = model
        fine.NN_LEARNING_CURVES[name] = curve
        # The overrides applied only to this model.
        for key in overrides:
            if key in vars(experiment):
                setattr(fine, key, getattr(experiment, key))
            elif key in vars(fine):
                delattr(fine, key)
    calibrate_neural_decoders(fine)


def run_fine_bin_experiment(experiment: ExperimentState) -> None:
    """The top two individual models were retrained at 0.1 s bins and compared with their 0.2 s results."""
    cfg = experiment.settings
    if not bool(cfg.get('fine_bin_experiment', True)):
        log.info('[SKIPPED] Fine-bin experiment disabled in config.yaml.')
        return
    bin_s = float(cfg.get('fine_bin_seconds', 0.1))
    count = int(cfg.get('fine_bin_top_models', 2))
    top_models = select_top_models(experiment, count)
    log.info('Fine-bin experiment | bin: %s s | models: %s', bin_s, ', '.join(top_models))

    fine = _fine_state(experiment, bin_s)
    _extract_fine_features(fine)
    fine.X_train, fine.y_train = prepare_training_data(fine, fine.train_paths, fine.X_all, fine.truth, fine.BIN_S)

    classical = [n for n in top_models if n not in experiment.NN_MODEL_NAMES]
    neural = [n for n in top_models if n in experiment.NN_MODEL_NAMES]
    for name in classical:
        _train_classical(fine, name)
    if neural:
        _train_neural(experiment, fine, neural)
    else:
        fine.NN_NORMALIZED = {}

    # Validation used the frozen fine-resolution models and the official evaluator.
    features = {sid: fine.X_all[sid] for sid in fine.VAL_IDS}
    normalized = {sid: fine.NN_NORMALIZED[sid] for sid in fine.VAL_IDS} if neural else {}
    rows = []
    for name in top_models:
        result = evaluate_frozen(fine, name, features, normalized, fine.VAL_DURATIONS,
                                 fine.truth, output_dir=fine.REPORT_DIR)
        coarse = experiment.VALIDATION_TABLE.loc[name, COMPARISON_METRICS].to_dict()
        fine_row = summary_row(fine, name, result['report'])
        rows.append({'Model': name, 'Bin (s)': experiment.BIN_S, **coarse})
        rows.append({'Model': name, 'Bin (s)': bin_s, **{k: fine_row[k] for k in COMPARISON_METRICS}})
        log.info('%-24s validation F1: %s s -> %s | %s s -> %s', name,
                 experiment.BIN_S, fmt_metric(coarse['Ranking F1']), bin_s, fmt_metric(fine_row['Ranking F1']))
    table = pd.DataFrame(rows).set_index(['Model', 'Bin (s)'])
    experiment.FINE_BIN_TABLE = table
    save_table(experiment, table, 'fine_bin_comparison.csv', index=True,
               title=f'Validation: {experiment.BIN_S} s vs {bin_s} s bins (top {count} models)',
               log_contents=True, float_digits=4)
    _plot_comparison(experiment, table, bin_s)


def _plot_comparison(experiment: ExperimentState, table: pd.DataFrame, bin_s: float) -> None:
    """Validation F1, false alarms and onset error were compared for both resolutions."""
    panels = [('Ranking F1', 'Ranking F1'), ('False alarms/h', 'False alarms / hour'),
              ('Median start error (s)', 'Median start error (s)')]
    models = list(dict.fromkeys(table.index.get_level_values('Model')))
    x = np.arange(len(models))
    width = 0.38
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    for axis, (column, label) in zip(axes, panels):
        for offset, resolution in ((-width / 2, experiment.BIN_S), (width / 2, bin_s)):
            values = [table.loc[(m, resolution), column] for m in models]
            values = [np.nan if v is None else float(v) for v in values]
            axis.bar(x + offset, values, width, label=f'{resolution:g} s bins')
        axis.set_xticks(x, models, rotation=20)
        axis.set(title=label, ylabel=label)
        axis.grid(axis='y', alpha=0.2)
    axes[0].legend()
    fig.suptitle('Feature-bin resolution experiment (held-out validation)')
    save_chart(experiment, fig, 'fine_bin_comparison.png')
