"""Stage 5a: feature-group ablation of the selected model (report-only)."""
from __future__ import annotations

import copy

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .evaluation import evaluate_frozen, summary_row
from .experiment_state import ExperimentState
from .fine_bin_experiment import _tuned_overrides
from .modeling import (
    NN_ARCHITECTURES,
    calibrate_neural_decoders,
    configure_neural_training,
    prepare_neural_datasets,
    train_neural_model,
)
from .reporting import fmt_metric, get_logger, save_chart, save_table

log = get_logger(__name__)

# Column ranges follow the order of data_processing.extract_recording_features.
FEATURE_GROUPS = {
    'Energy summaries': range(0, 12),
    'Temporal averages': range(12, 30),
    'Local variability': range(30, 36),
    'Local maxima': range(36, 42),
    'Temporal derivatives': range(42, 48),
    'Inter-radar statistics': range(48, 56),
}
ABLATION_METRICS = ['Ranking F1', 'False alarms/h', 'Median start error (s)', 'F1 0.1', 'F1 0.3', 'F1 0.5']


def _ablation_state(experiment: ExperimentState, group: str, keep: np.ndarray) -> ExperimentState:
    """A copy of the experiment state without one feature group was prepared."""
    state = copy.copy(experiment)
    tag = 'no_' + group.lower().replace(' ', '_').replace('-', '_')
    state.REPORT_DIR = experiment.REPORT_DIR.parent / 'feature_ablation' / tag
    state.MODEL_DIR = experiment.MODEL_DIR / 'feature_ablation' / tag
    state.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    state.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    state.X_all = {sid: np.ascontiguousarray(x[:, keep]) for sid, x in experiment.X_all.items()}
    state.X_train = np.ascontiguousarray(experiment.X_train[:, keep])
    state.NN_TRAINED = {}
    state.NN_LEARNING_CURVES = {}
    state.NN_SELECTED_DECODERS = {}
    state.NN_SELECTED_CORRECTIONS = {}
    state.NN_FACTORIES = NN_ARCHITECTURES
    for key in [k for k in vars(state) if k.startswith('NN_TUNED_')]:
        delattr(state, key)
    return state


def select_best_neural_model(experiment: ExperimentState) -> str:
    """The individual neural model with the best validation ranking was selected (fusion excluded)."""
    ranked = experiment.VALIDATION_TABLE.loc[experiment.NN_MODEL_NAMES].sort_values(
        ['Ranking F1', 'False alarms/h', 'Median start error (s)'],
        ascending=[False, True, True],
        na_position='last',
    )
    return str(ranked.index[0])


def run_feature_ablation(experiment: ExperimentState) -> None:
    """The selected model was retrained without each feature group and compared with the full model."""
    cfg = experiment.settings
    if not bool(cfg.get('feature_ablation', True)):
        log.info('[SKIPPED] Feature ablation disabled in config.yaml.')
        return
    name = cfg.get('feature_ablation_model') or select_best_neural_model(experiment)
    if name not in experiment.NN_MODEL_NAMES:
        raise ValueError(f'Feature ablation supports neural models only, got {name}')
    overrides = _tuned_overrides(experiment, name)
    n_features = experiment.X_train.shape[1]
    if n_features != 56:
        raise ValueError(f'Expected 56 features, found {n_features}')

    full = experiment.VALIDATION_TABLE.loc[name, ABLATION_METRICS].to_dict()
    rows = [{'Removed group': 'None (all 56 features)', 'Features': n_features, **full}]
    log.info('Feature ablation | best model: %s | tuned settings: %s | groups: %d',
             name, overrides or 'none', len(FEATURE_GROUPS))

    for group, columns in FEATURE_GROUPS.items():
        keep = np.setdiff1d(np.arange(n_features), np.asarray(list(columns)))
        state = _ablation_state(experiment, group, keep)
        configure_neural_training(state)
        state.NN_MODEL_NAMES = [name]
        prepare_neural_datasets(state)
        for key, value in overrides.items():
            setattr(state, key, value)
        torch.manual_seed(state.NN_SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(state.NN_SEED)
        log.info('Training %s without %s (%d of %d features)', name, group, len(keep), n_features)
        model, curve, _ = train_neural_model(state, name)
        state.NN_TRAINED[name] = model
        state.NN_LEARNING_CURVES[name] = curve
        calibrate_neural_decoders(state)

        features = {sid: state.X_all[sid] for sid in state.VAL_IDS}
        normalized = {sid: state.NN_NORMALIZED[sid] for sid in state.VAL_IDS}
        result = evaluate_frozen(state, name, features, normalized, state.VAL_DURATIONS,
                                 state.truth, output_dir=state.REPORT_DIR)
        row = summary_row(state, name, result['report'])
        rows.append({'Removed group': group, 'Features': len(keep),
                     **{k: row[k] for k in ABLATION_METRICS}})
        log.info('%-24s removed | validation F1: %s (full %s) | false alarms/h: %s | decoder: %s',
                 group, fmt_metric(row['Ranking F1']), fmt_metric(full['Ranking F1']),
                 fmt_metric(row['False alarms/h'], 2), state.NN_SELECTED_DECODERS[name])

    table = pd.DataFrame(rows).set_index('Removed group')
    table['Delta ranking F1'] = table['Ranking F1'] - full['Ranking F1']
    experiment.FEATURE_ABLATION_TABLE = table
    save_table(experiment, table, 'feature_ablation.csv', index=True,
               title=f'Feature-group ablation ({name}, validation)', log_contents=True, float_digits=4)
    _plot_ablation(experiment, table, name)


def _plot_ablation(experiment: ExperimentState, table: pd.DataFrame, name: str) -> None:
    """The change in validation ranking F1 for each removed feature group was plotted."""
    delta = table['Delta ranking F1'].iloc[1:]
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    ax.barh(delta.index, delta.values, color=['tab:red' if v < 0 else 'tab:green' for v in delta.values])
    ax.axvline(0, color='black', linewidth=0.8)
    ax.invert_yaxis()
    ax.set(xlabel='Change in validation ranking F1 vs all 56 features',
           title=f'{name}: feature-group ablation')
    ax.grid(axis='x', alpha=0.2)
    save_chart(experiment, fig, 'feature_ablation.png')
