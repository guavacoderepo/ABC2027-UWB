"""Classical and neural model training with event-decoder calibration.
Calibration uses the original training-only separation and model settings."""
from __future__ import annotations
from experiment_state import ExperimentState

from collections import defaultdict
from dataclasses import asdict, dataclass
from functools import partial
from itertools import product
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, f1_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import joblib
import shutil
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from hyperparameter_tuning import fit_tuned

from data_processing import (
    create_fall_labels,
    load_training_composition,
    purge_shared_intervals,
    save_chart,
    save_table,
    stream_id_from_path,
)

@dataclass(frozen=True)
class Decoder:
    threshold: float = 0.5
    min_duration: float = 0.4
    merge_gap: float = 0.4
    smooth_bins: int = 3


@dataclass(frozen=True)
class BoundaryCorrection:
    start_s: float = 0.0
    end_s: float = 0.0


class CenterWindowDataset(Dataset):
    """Return a temporal radar window and its centre-bin fall label."""

    def __init__(self, ids, normalized, labels, eligible, window_bins):
        if window_bins < 1 or window_bins % 2 == 0:
            raise ValueError('window_bins must be a positive odd integer')
        self.radius = window_bins // 2
        self.window_bins = window_bins
        self.stream_ids = list(ids)
        self.stacked = [np.pad(
            normalized[sid],
            ((self.radius, self.radius), (0, 0)),
            mode='edge'
        ) for sid in self.stream_ids]
        self.targets = [labels[sid] for sid in self.stream_ids]
        pairs = []
        for stream_idx, sid in enumerate(self.stream_ids):
            valid = np.flatnonzero(eligible[sid])
            pairs.extend(((stream_idx, int(t)) for t in valid))
        self.pairs = np.asarray(pairs, dtype=np.int32).reshape(-1, 2)
        if len(self.pairs) == 0:
            raise ValueError('No eligible samples found')
        self.y = np.asarray([self.targets[int(s)][int(t)] for s, t in self.pairs], dtype=np.float32)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        stream_idx, t = self.pairs[int(index)]
        window = self.stacked[stream_idx][t:t + self.window_bins].T.copy()
        target = self.y[int(index)]
        return (torch.from_numpy(window), torch.tensor(target, dtype=torch.float32))


class IndexSubset(Dataset):
    """Select particular samples from an existing dataset."""

    def __init__(self, base, indices):
        self.base = base
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.base[int(self.indices[index])]


class CNN_Small(nn.Module):
    """Three temporal convolution layers with centre-bin classification."""

    def __init__(self, channels=56, depth_variant=0):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(channels, 48, 7, padding=3),
            nn.BatchNorm1d(48),
            nn.GELU(),
            nn.Conv1d(48, 64, 5, padding=2),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64, 64, 3, padding=1),
            nn.GELU()
        )
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(128, 48), nn.GELU(), nn.Linear(48, 1))

        self.extra_layers = nn.Sequential(*[nn.Sequential(
            nn.Conv1d(64, 64, 3, padding=1), nn.GELU()
        ) for _ in range(int(depth_variant))]) if depth_variant else None

    # Optional extra convolutional layers; depth_variant=0 reproduces original architecture.
    def _refine(self, h):
        return h + self.extra_layers(h) if self.extra_layers else h

    def forward(self, x):
        h = self._refine(self.layers(x))
        centre = h[:, :, h.shape[-1] // 2]
        pooled = h.mean(dim=-1)
        return self.head(torch.cat((centre, pooled), dim=1)).squeeze(-1)


class CNN_MultiScale(nn.Module):
    """Parallel temporal filters for short-, medium- and longer-term motion."""

    def __init__(self, channels=56, depth_variant=0):
        super().__init__()
        self.branches = nn.ModuleList([nn.Conv1d(
            channels,
            24,
            k,
            padding=k // 2
        ) for k in (3, 7, 11)])
        self.norm = nn.BatchNorm1d(72)
        self.refinement = nn.Sequential(
            nn.Conv1d(72, 72, 5, padding=2),
            nn.BatchNorm1d(72),
            nn.GELU(),
            nn.Conv1d(72, 72, 3, padding=1)
        )
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(144, 64), nn.GELU(), nn.Linear(64, 1))

        self.extra_layers = nn.Sequential(*[nn.Sequential(
            nn.Conv1d(72, 72, 3, padding=1), nn.GELU()
        ) for _ in range(int(depth_variant))]) if depth_variant else None

    # Optional extra convolutional layers; depth_variant=0 reproduces original architecture.
    def _refine(self, h):
        return h + self.extra_layers(h) if self.extra_layers else h

    def forward(self, x):
        h = torch.cat([branch(x) for branch in self.branches], dim=1)
        h = F.gelu(self.norm(h))
        h = self._refine(F.gelu(h + self.refinement(h)))
        centre = h[:, :, h.shape[-1] // 2]
        pooled = h.mean(dim=-1)
        return self.head(torch.cat((centre, pooled), dim=1)).squeeze(-1)


class DilatedResidualBlock(nn.Module):
    """Pre-norm dilated residual block with dropout."""

    def __init__(self, channels, dilation, dropout=0.1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation),
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation),
            nn.GroupNorm(8, channels),
        )

    def forward(self, x):
        return F.gelu(x + self.body(x))


class TCN(nn.Module):
    """Non-causal TCN: local stem, dilated residual blocks, centre+mean+max head."""

    def __init__(self, channels=56, depth_variant=0):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Conv1d(channels, 64, 5, padding=2),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(*[DilatedResidualBlock(64, 2 ** i)
            for i in range((3, 2, 4)[int(depth_variant)])])
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(192, 48), nn.GELU(), nn.Linear(48, 1))

    def forward(self, x):
        h = self.blocks(self.in_proj(x))
        centre = h[:, :, h.shape[-1] // 2]
        pooled = h.mean(dim=-1)
        peak = h.amax(dim=-1)
        return self.head(torch.cat((centre, pooled, peak), dim=1)).squeeze(-1)


class BiLSTM(nn.Module):
    """Bidirectional LSTM using past and future radar-motion context."""

    def __init__(self, channels=56, depth_variant=0):
        super().__init__()
        self.rnn = nn.LSTM(
            input_size=channels,
            hidden_size=64,
            num_layers=(2, 1, 3)[int(depth_variant)],
            dropout=0.0 if depth_variant == 1 else 0.2,
            bidirectional=True,
            batch_first=True
        )
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x):
        h, _ = self.rnn(x.transpose(1, 2))
        centre = h[:, h.shape[1] // 2, :]
        pooled = h.mean(dim=1)
        return self.head(torch.cat((centre, pooled), dim=1)).squeeze(-1)


class ResidualBlock1D(nn.Module):
    """Residual convolutional block with an optional channel projection."""

    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()
        padding = kernel_size // 2
        self.layers = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding),
            nn.BatchNorm1d(out_channels),
            nn.GELU(),
            nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding),
            nn.BatchNorm1d(out_channels)
        )
        self.shortcut = nn.Identity() if in_channels == out_channels else nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=1
        )

    def forward(self, x):
        return F.gelu(self.layers(x) + self.shortcut(x))


class ResNet1D(nn.Module):
    """Residual temporal CNN for learning radar-motion patterns."""

    def __init__(self, channels=56, depth_variant=0):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(channels, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.GELU()
        )
        self.blocks = nn.Sequential(
            ResidualBlock1D(64, 64),
            ResidualBlock1D(64, 64),
            ResidualBlock1D(64, 128),
            ResidualBlock1D(128, 128),
            ResidualBlock1D(128, 128)
        )
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 1))

        self.extra_layers = nn.Sequential(*[nn.Sequential(
            nn.Conv1d(128, 128, 3, padding=1), nn.GELU()
        ) for _ in range(int(depth_variant))]) if depth_variant else None

    # Optional extra convolutional layers; depth_variant=0 reproduces original architecture.
    def _refine(self, h):
        return h + self.extra_layers(h) if self.extra_layers else h

    def forward(self, x):
        h = self._refine(self.blocks(self.stem(x)))
        centre = h[:, :, h.shape[-1] // 2]
        pooled = h.mean(dim=-1)
        return self.head(torch.cat((centre, pooled), dim=1)).squeeze(-1)


class VGG1D(nn.Module):
    """VGG-inspired temporal CNN using stacked small-kernel convolutions."""

    def __init__(self, channels=56, depth_variant=0):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Conv1d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True)
        )
        self.head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, 1)
        )

        self.extra_layers = nn.Sequential(*[nn.Sequential(
            nn.Conv1d(256, 256, 3, padding=1), nn.GELU()
        ) for _ in range(int(depth_variant))]) if depth_variant else None

    # Optional extra convolutional layers; depth_variant=0 reproduces original architecture.
    def _refine(self, h):
        return h + self.extra_layers(h) if self.extra_layers else h

    def forward(self, x):
        h = self._refine(self.features(x))
        centre = h[:, :, h.shape[-1] // 2]
        pooled = h.mean(dim=-1)
        return self.head(torch.cat((centre, pooled), dim=1)).squeeze(-1)


class AlexNet1D(nn.Module):
    """AlexNet-inspired temporal CNN with progressively smaller kernels."""

    def __init__(self, channels=56, depth_variant=0):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(channels, 64, kernel_size=7, padding=3),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Conv1d(128, 192, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(192, 192, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(192, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, 1)
        )

        self.extra_layers = nn.Sequential(*[nn.Sequential(
            nn.Conv1d(128, 128, 3, padding=1), nn.GELU()
        ) for _ in range(int(depth_variant))]) if depth_variant else None

    # Optional extra convolutional layers; depth_variant=0 reproduces original architecture.
    def _refine(self, h):
        return h + self.extra_layers(h) if self.extra_layers else h

    def forward(self, x):
        h = self._refine(self.features(x))
        centre = h[:, :, h.shape[-1] // 2]
        pooled = h.mean(dim=-1)
        return self.head(torch.cat((centre, pooled), dim=1)).squeeze(-1)


def prepare_training_data(experiment: ExperimentState, paths, features_cache, truth, bin_s: float=0.2):
    """Combine labelled, valid bins at the selected temporal resolution."""
    all_features = []
    all_labels = []
    for path in paths:
        stream_id = stream_id_from_path(experiment, path)
        features = features_cache[stream_id]
        labels, valid_mask = create_fall_labels(
            experiment,
            stream_id,
            len(features),
            truth,
            bin_s=bin_s
        )
        all_features.append(features[valid_mask])
        all_labels.append(labels[valid_mask])
    X_train = np.concatenate(all_features, axis=0).astype(np.float32)
    y_train = np.concatenate(all_labels, axis=0).astype(np.uint8)
    counts = np.bincount(y_train, minlength=2)
    if np.any(counts == 0):
        raise ValueError(f'Training requires both classes. Counts: {counts}')
    print(f'Training samples: {len(y_train):,}')
    print(f'Fall bins: {counts[1]:,}')
    print(f'Non-fall bins: {counts[0]:,}')
    print(f'Features: {X_train.shape[1]}')
    return (X_train, y_train)


def train_gradient_boosting(experiment: ExperimentState, X_train, y_train):
    """Train a weighted classifier for fall/non-fall prediction."""
    positives = np.sum(y_train == 1)
    negatives = np.sum(y_train == 0)
    positive_weight = np.clip(np.sqrt(negatives / positives), 3.0, 12.0)
    sample_weights = np.where(y_train == 1, positive_weight, 1.0)
    model = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.06,
        max_leaf_nodes=15,
        min_samples_leaf=35,
        l2_regularization=5.0,
        max_bins=127,
        early_stopping=False,
        random_state=experiment.RANDOM_SEED
    )
    model.fit(X_train, y_train, sample_weight=sample_weights)
    print('\nGradient Boosting training completed.')
    print(f'Positive class weight: {positive_weight:.2f}')
    return model


def fit_purged_fold(experiment: ExperimentState, model_fit, fitting_paths, held_paths):
    held_ids = {stream_id_from_path(experiment, p) for p in held_paths}
    held_sources = defaultdict(list)
    for sid in held_ids:
        for segment in experiment.composition_by_sid[sid]:
            held_sources[segment['path']].append((segment['source_t0'], segment['source_t1']))
    x_parts, y_parts = ([], [])
    eligible_count, purged_count = (0, 0)
    for path in fitting_paths:
        sid = stream_id_from_path(experiment, path)
        labels, valid = create_fall_labels(
            experiment,
            sid,
            len(experiment.X_all[sid]),
            experiment.truth,
            experiment.BIN_S
        )
        source_valid, _ = purge_shared_intervals(
            experiment,
            sid,
            len(experiment.X_all[sid]),
            experiment.composition_by_sid,
            held_sources,
            experiment.PURGE_MARGIN_S
        )
        eligible_count += int(valid.sum())
        purged_count += int((valid & ~source_valid).sum())
        keep = valid & source_valid
        if keep.any():
            x_parts.append(experiment.X_all[sid][keep])
            y_parts.append(labels[keep])
    if not x_parts:
        raise ValueError('No data remained after overlap purging')
    features = np.concatenate(x_parts)
    labels = np.concatenate(y_parts)
    if len(np.unique(labels)) != 2:
        raise ValueError('Both classes are needed after source purging')
    return (model_fit(features, labels), {
        'Eligible bins': eligible_count,
        'Purged bins': purged_count,
        'Fall bins': int(labels.sum()),
        'Non-fall bins': int((labels == 0).sum())
    })


def training_oof_scores(experiment: ExperimentState, model_fit, n_folds=3):
    all_scores, fold_records = ({}, [])
    for fold in range(n_folds):
        held = experiment.train_paths[fold::n_folds]
        fit = [p for p in experiment.train_paths if p not in held]
        model, report = fit_purged_fold(experiment, model_fit, fit, held)
        fold_records.append({'Fold': fold + 1, **report})
        for path in held:
            sid = stream_id_from_path(experiment, path)
            all_scores[sid] = model.predict_proba(experiment.X_all[sid])[:, 1].astype(np.float32)
    if set(all_scores) != set(experiment.TRAIN_IDS):
        raise RuntimeError('Incomplete training out-of-fold predictions')
    return (all_scores, pd.DataFrame(fold_records))


def fit_and_save_classical(experiment: ExperimentState, name, estimator_fit, tune_boundary=False):
    path = experiment.MODEL_DIR / f'{name.lower()}_motion.joblib'
    if experiment.RUN_FULL_TRAINING:
        oof_scores, fold_table = training_oof_scores(experiment, estimator_fit)
        selected, report, grid = select_decoder(
            experiment,
            oof_scores,
            {sid: experiment.durations[sid] for sid in experiment.TRAIN_IDS},
            experiment.truth
        )
        correction = select_boundary_correction(
            experiment,
            oof_scores,
            selected,
            {sid: experiment.durations[sid] for sid in experiment.TRAIN_IDS},
            [e for e in experiment.truth if e['stream_id'] in experiment.TRAIN_IDS]
        ) if tune_boundary else BoundaryCorrection()
        classifier = estimator_fit(experiment.X_train, experiment.y_train)
        joblib.dump({
            'classifier': classifier,
            'decoder': asdict(selected),
            'correction': asdict(correction),
            'feature_version': experiment.FEATURE_VERSION,
            'n_features': experiment.X_train.shape[1],
            'bin_seconds': experiment.BIN_S,
            'model_name': name
        }, path)
        grid.to_csv(experiment.REPORT_DIR / f'{name}_decoder_search.csv', index=False)
        fold_table.to_csv(experiment.REPORT_DIR / f'{name}_oof_folds.csv', index=False)
    else:
        if not path.is_file():
            raise FileNotFoundError(path)
        payload = joblib.load(path)
        if (
            payload['feature_version'] != experiment.FEATURE_VERSION
            or payload['n_features'] != experiment.X_train.shape[1]
            or not np.isclose(payload['bin_seconds'], experiment.BIN_S)
            or payload['model_name'] != name
        ):
            raise ValueError(f'{name}: saved model is incompatible with the current features')
        classifier = payload['classifier']
        selected = Decoder(**payload['decoder'])
        correction = BoundaryCorrection(**payload['correction'])
        report, grid = (None, pd.DataFrame())
    experiment.CLASSICAL_MODELS[name] = classifier
    experiment.CLASSICAL_DECODERS[name] = selected
    experiment.CLASSICAL_CORRECTIONS[name] = correction
    experiment.CLASSICAL_CAL_REPORTS[name] = report
    experiment.CLASSICAL_CAL_GRIDS[name] = grid
    print(name, '| Decoder:', selected, '| Boundary correction:', correction)


def configure_overlap_purging(experiment: ExperimentState):
    """Composition metadata were used to exclude overlapping source material during calibration."""
    experiment.composition_by_sid = load_training_composition(experiment, experiment.COMPOSITION_CSV)


def train_logistic_regression(experiment: ExperimentState):
    """Logistic Regression was trained using the original baseline utility and calibrated independently."""
    experiment.CLASSICAL_MODELS = {}
    experiment.CLASSICAL_DECODERS = {}
    experiment.CLASSICAL_CORRECTIONS = {}
    experiment.CLASSICAL_CAL_REPORTS = {}
    experiment.CLASSICAL_CAL_GRIDS = {}
    experiment.MODEL_NAMES = ['LogisticRegression', 'GradientBoosting', 'RandomForest']
    experiment.X_train, experiment.y_train = prepare_training_data(
        experiment,
        experiment.train_paths,
        experiment.X_all,
        experiment.truth,
        experiment.BIN_S
    )
    print('Full training matrix:', experiment.X_train.shape)
    fit_and_save_classical(experiment, 'LogisticRegression', partial(fit_tuned, experiment, 'LogisticRegression'))
    logistic_regression_best_decoder = experiment.CLASSICAL_DECODERS['LogisticRegression']


def train_gradient_boosting_stage(experiment: ExperimentState):
    """Gradient Boosting was trained and assigned its own selected event decoder."""
    fit_and_save_classical(
        experiment,
        'GradientBoosting',
        partial(fit_tuned, experiment, 'GradientBoosting'),
        tune_boundary=True
    )
    gradient_boosting_best_decoder = experiment.CLASSICAL_DECODERS['GradientBoosting']
    class_counts = pd.Series(experiment.y_train).value_counts().reindex([0, 1], fill_value=0)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(['Non-fall', 'Fall'], class_counts.to_numpy())
    ax.set(xlabel='Class', ylabel='Valid 0.2-second bins', title='Training labels')
    save_chart(experiment, fig, 'training_class_distribution.png')
    plt.close(fig)


def train_random_forest_stage(experiment: ExperimentState):
    """Train the third GridSearchCV-tuned classifier with the same OOF decoder protocol."""
    fit_and_save_classical(experiment, 'RandomForest', partial(fit_tuned, experiment, 'RandomForest'))


def compare_gradient_boosting_holdout(experiment: ExperimentState):
    """Calibrate the original held-out Gradient Boosting decoder using train-only recordings.
    The shared full-training classifier is kept fixed; only postprocessing differs.
    """
    if not bool(experiment.settings.get('compare_gradient_boosting_holdout', True)):
        return

    name = 'GradientBoostingHoldout'
    config_path = experiment.MODEL_DIR / 'gradient_boosting_holdout_decoder.json'

    if experiment.RUN_FULL_TRAINING:
        calibration_paths = experiment.train_paths[2::4]
        calibration_ids = {stream_id_from_path(experiment, path) for path in calibration_paths}
        fit_paths = [path for path in experiment.train_paths if path not in calibration_paths]
        if not fit_paths or not calibration_paths:
            raise ValueError('Gradient Boosting hold-out calibration requires separate training streams')

        features, labels = prepare_training_data(
            experiment, fit_paths, experiment.X_all, experiment.truth, experiment.BIN_S
        )
        calibration_model = fit_tuned(experiment, 'GradientBoosting', features, labels)
        calibration_scores = {
            sid: calibration_model.predict_proba(experiment.X_all[sid])[:, 1].astype(np.float32)
            for sid in sorted(calibration_ids)
        }
        decoder, report, grid = select_decoder(
            experiment,
            calibration_scores,
            {sid: experiment.durations[sid] for sid in calibration_ids},
            experiment.truth,
        )
        payload = {
            'model_name': name,
            'feature_version': experiment.FEATURE_VERSION,
            'decoder': asdict(decoder),
            'calibration_streams': sorted(calibration_ids),
            'calibration_f1': float(report['ranking_score']['f1_mean']),
        }
        config_path.write_text(json.dumps(payload, indent=2), encoding='utf-8')
        grid.to_csv(experiment.REPORT_DIR / 'GradientBoostingHoldout_decoder_search.csv', index=False)
        print(f"  [CONFIG] {config_path.name} | folder: {config_path.parent.name}")
        print(f"  {name} calibration F1: {payload['calibration_f1']:.4f}")
    else:
        payload = json.loads(config_path.read_text(encoding='utf-8'))
        if payload['feature_version'] != experiment.FEATURE_VERSION:
            raise ValueError('Gradient Boosting holdout decoder feature version mismatch')
        decoder = Decoder(**payload['decoder'])

    # Both variants use identical fitted weights but independently chosen decoders.
    experiment.CLASSICAL_MODELS[name] = experiment.CLASSICAL_MODELS['GradientBoosting']
    experiment.CLASSICAL_DECODERS[name] = decoder
    experiment.CLASSICAL_CORRECTIONS[name] = BoundaryCorrection()
    experiment.MODEL_NAMES.append(name)


def configure_neural_training(experiment: ExperimentState):
    """Neural training and held-out calibration streams were selected without source overlap."""
    experiment.NN_MODEL_NAMES = [
        'CNN_Small',
        'CNN_MultiScale',
        'TCN',
        'BiLSTM',
        'ResNet1D',
        'VGG1D',
        'AlexNet1D'
    ]
    experiment.NN_CALIB_IDS = ['train_02', 'train_06', 'train_10']
    experiment.NN_FIT_IDS = [sid for sid in experiment.TRAIN_IDS if sid not in experiment.NN_CALIB_IDS]
    experiment.NN_BIN_S = experiment.BIN_S
    experiment.NN_WINDOW_BINS = 31
    experiment.NN_INPUT_FEATURES = experiment.X_train.shape[1]
    experiment.NN_MAX_EPOCHS = int(experiment.settings.get('neural_max_epochs', 12))
    experiment.NN_PATIENCE = 4
    experiment.NN_BATCH_SIZE = int(experiment.settings.get('neural_batch_size', 256))
    experiment.NN_LEARNING_RATE = 0.001
    experiment.NN_WEIGHT_DECAY = 0.0001
    experiment.NN_SAMPLES_PER_EPOCH = int(experiment.settings.get('neural_samples_per_epoch', 12000))
    experiment.NN_CALIB_EARLY_SAMPLES = int(experiment.settings.get('neural_calibration_samples', 10000))
    experiment.NN_INFERENCE_BATCH = 1024
    NN_PURGE_MARGIN_SECONDS = 10.0
    NN_PURGE_OVERLAP = True
    NN_MASK_IGNORE_CONTEXT = False
    experiment.NN_SEED = experiment.RANDOM_SEED
    experiment.NN_DEVICE = experiment.DEVICE
    experiment.NN_SAVED_MODELS_DIR = experiment.MODEL_DIR / 'neural_networks'
    experiment.NN_REPORTS = experiment.REPORT_DIR / 'neural_networks'
    experiment.NN_SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    experiment.NN_REPORTS.mkdir(parents=True, exist_ok=True)
    if not set(experiment.NN_CALIB_IDS).issubset(experiment.TRAIN_IDS):
        raise ValueError('Neural calibration streams are missing from TRAIN')
    print('Models:', experiment.NN_MODEL_NAMES, '| Held-out training streams:', experiment.NN_CALIB_IDS)
    NN_ALL_TRAIN_IDS = [stream_id_from_path(experiment, p) for p in experiment.train_paths]
    assert set(experiment.NN_CALIB_IDS).issubset(NN_ALL_TRAIN_IDS)
    experiment.NN_FIT_IDS = [sid for sid in NN_ALL_TRAIN_IDS if sid not in experiment.NN_CALIB_IDS]
    NN_COMP_BY_STREAM = experiment.composition_by_sid
    NN_HELD_SOURCES = defaultdict(list)
    for sid in experiment.NN_CALIB_IDS:
        for segment in NN_COMP_BY_STREAM[sid]:
            NN_HELD_SOURCES[segment['path']].append((segment['source_t0'], segment['source_t1']))
    experiment.NN_TRAIN_ALLOWED = {}
    experiment.NN_LABELS = {}
    NN_SELECTION_ROWS = []
    for sid in NN_ALL_TRAIN_IDS:
        features = experiment.X_all[sid]
        labels, allowed = create_fall_labels(
            experiment,
            sid,
            len(features),
            experiment.truth,
            bin_s=experiment.NN_BIN_S
        )
        experiment.NN_LABELS[sid] = labels
        mask = allowed.copy()
        dropped = 0
        if sid in experiment.NN_FIT_IDS and NN_PURGE_OVERLAP:
            source_ok, overlaps = purge_shared_intervals(
                experiment,
                sid,
                len(features),
                NN_COMP_BY_STREAM,
                NN_HELD_SOURCES,
                NN_PURGE_MARGIN_SECONDS
            )
            dropped = int((mask & ~source_ok).sum())
            mask &= source_ok
        if sid in experiment.NN_FIT_IDS and NN_MASK_IGNORE_CONTEXT:
            ignore_near = maximum_filter1d(
                (~allowed).astype(np.uint8),
                size=experiment.NN_WINDOW_BINS,
                mode='nearest'
            ) > 0
            mask &= ~ignore_near
        experiment.NN_TRAIN_ALLOWED[sid] = mask
        NN_SELECTION_ROWS.append({
            'Stream': sid,
            'Use': 'fit' if sid in experiment.NN_FIT_IDS else 'calibration',
            'Available': int(allowed.sum()),
            'Retained': int(mask.sum()),
            'Positive retained': int((mask & (labels == 1)).sum()),
            'Purged by reuse': dropped
        })
    NN_SELECTION_TABLE = pd.DataFrame(NN_SELECTION_ROWS)
    save_table(experiment, NN_SELECTION_TABLE, "neural_training_selection.csv")
    if NN_SELECTION_TABLE.query("Use == 'fit'")['Positive retained'].sum() < 20:
        raise ValueError('Too few fall samples remain after purging')
    NN_FIT_ROWS = np.concatenate([experiment.X_all[sid][experiment.NN_TRAIN_ALLOWED[sid]] for sid in experiment.NN_FIT_IDS], axis=0)
    experiment.NN_MEAN = NN_FIT_ROWS.astype(np.float64).mean(axis=0).astype(np.float32)
    experiment.NN_STD = np.maximum(NN_FIT_ROWS.astype(np.float64).std(axis=0), 0.0001).astype(np.float32)
    del NN_FIT_ROWS


def prepare_neural_datasets(experiment: ExperimentState):
    """Neural inputs were normalised and sampled in temporal windows with centre-bin labels."""
    experiment.NN_NORMALIZED = {sid: normalise_features(experiment, features) for sid, features in experiment.X_all.items()}
    print('Fitting streams:', experiment.NN_FIT_IDS)
    print('Calibration streams:', experiment.NN_CALIB_IDS)
    print('Input features:', len(experiment.NN_MEAN))
    print('Normalised streams:', len(experiment.NN_NORMALIZED))
    print('Feature standardisation completed.')
    experiment.nn_fit_dataset = CenterWindowDataset(
        ids=experiment.NN_FIT_IDS,
        normalized=experiment.NN_NORMALIZED,
        labels=experiment.NN_LABELS,
        eligible=experiment.NN_TRAIN_ALLOWED,
        window_bins=experiment.NN_WINDOW_BINS
    )
    NN_CALIB_ALLOWED = {}
    for sid in experiment.NN_CALIB_IDS:
        labels, valid = create_fall_labels(
            experiment,
            stream_id=sid,
            n_bins=len(experiment.X_all[sid]),
            truth=experiment.truth,
            bin_s=experiment.NN_BIN_S
        )
        NN_CALIB_ALLOWED[sid] = valid
    nn_calib_dataset = CenterWindowDataset(
        ids=experiment.NN_CALIB_IDS,
        normalized=experiment.NN_NORMALIZED,
        labels=experiment.NN_LABELS,
        eligible=NN_CALIB_ALLOWED,
        window_bins=experiment.NN_WINDOW_BINS
    )
    fit_pos = int(experiment.nn_fit_dataset.y.sum())
    fit_neg = len(experiment.nn_fit_dataset) - fit_pos
    print(f'Training centres: {len(experiment.nn_fit_dataset):,}')
    print(f'Fall centres: {fit_pos:,}')
    print(f'Non-fall centres: {fit_neg:,}')
    print(f'Calibration centres: {len(nn_calib_dataset):,}')
    assert fit_pos > 0 and fit_neg > 0
    assert not set(experiment.NN_FIT_IDS) & set(experiment.NN_CALIB_IDS)
    example_x, example_y = experiment.nn_fit_dataset[0]
    print('Input shape:', tuple(example_x.shape))
    print('Target:', example_y.item())
    rng = np.random.default_rng(experiment.NN_SEED)
    calib_pos = np.flatnonzero(nn_calib_dataset.y == 1)
    calib_neg = np.flatnonzero(nn_calib_dataset.y == 0)
    max_neg = max(0, experiment.NN_CALIB_EARLY_SAMPLES - len(calib_pos))
    chosen_neg = rng.choice(calib_neg, size=min(len(calib_neg), max_neg), replace=False)
    calib_idx = np.sort(np.concatenate([calib_pos, chosen_neg]))
    experiment.calib_early_loader = DataLoader(
        IndexSubset(nn_calib_dataset, calib_idx),
        batch_size=experiment.NN_INFERENCE_BATCH,
        shuffle=False,
        num_workers=0,
        pin_memory=experiment.NN_DEVICE.type == 'cuda'
    )
    print('Early-stopping samples:', len(calib_idx))
    print('Calibration fall samples:', len(calib_pos))
    print('Selected non-fall samples:', len(chosen_neg))
    positive_draw_weight = np.clip(np.sqrt(fit_neg / fit_pos), 3.0, 12.0)
    weights = np.where(experiment.nn_fit_dataset.y == 1, positive_draw_weight, 1.0).astype(np.float64)
    experiment.weight_tensor = torch.tensor(weights, dtype=torch.double)


def fit_neural_models(experiment: ExperimentState):
    """Seven neural architectures were fitted or restored from compatible saved checkpoints."""
    experiment.NN_LEARNING_CURVES = {}
    NN_TRAIN_INFO = {}
    for name in experiment.NN_MODEL_NAMES:
        checkpoint_path = experiment.NN_SAVED_MODELS_DIR / f'{name}_model.pt'
        if experiment.REUSE_SAVED_NEURAL_CHECKPOINTS and (not checkpoint_path.exists()):
            raise FileNotFoundError(f'Missing neural checkpoint: {checkpoint_path}')
        if experiment.REUSE_SAVED_NEURAL_CHECKPOINTS and checkpoint_path.exists():
            print(f'\nRestoring {name}')
            model, curve, info = load_neural_checkpoint(experiment, name)
        else:
            print(f"\n{'=' * 20} TRAIN {name} {'=' * 20}")
            torch.manual_seed(experiment.NN_SEED)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(experiment.NN_SEED)
            model, curve, info = train_neural_model(experiment, name)
            save_neural_checkpoint(experiment, name, model, curve, info)
        experiment.NN_TRAINED[name] = model
        experiment.NN_LEARNING_CURVES[name] = curve
        NN_TRAIN_INFO[name] = info
    print('\nModels ready:', list(experiment.NN_TRAINED))


def find_fall_intervals(experiment: ExperimentState, mask: np.ndarray, max_gap_bins: int):
    """Find consecutive fall detections and merge short gaps."""
    indices = np.flatnonzero(mask)
    if len(indices) == 0:
        return []
    breaks = np.flatnonzero(np.diff(indices) > 1)
    starts = indices[np.r_[0, breaks + 1]]
    ends = indices[np.r_[breaks, len(indices) - 1]] + 1
    intervals = []
    for start, end in zip(starts, ends):
        start, end = (int(start), int(end))
        if intervals and start - intervals[-1][1] <= max_gap_bins:
            intervals[-1] = (intervals[-1][0], end)
        else:
            intervals.append((start, end))
    return intervals


def decode_falls(
    experiment: ExperimentState,
    stream_id: str,
    probabilities: np.ndarray,
    duration_s: float,
    config: Decoder=Decoder(),
    bin_s: float=0.2
) -> list[dict]:
    """Convert fall probabilities into temporal fall events."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.ndim != 1:
        raise ValueError('Expected a one-dimensional probability array')
    if len(probabilities) == 0:
        return []
    if not np.all(np.isfinite(probabilities)):
        raise ValueError('Probabilities contain NaN or infinity')
    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError('Probabilities must be between 0 and 1')
    if bin_s <= 0:
        raise ValueError('bin_s must be positive')
    if not 0 <= config.threshold <= 1:
        raise ValueError('Threshold must be between 0 and 1')
    if config.min_duration < 0 or config.merge_gap < 0:
        raise ValueError('Duration and gap must be non-negative')
    if config.smooth_bins < 1 or config.smooth_bins % 2 == 0:
        raise ValueError('smooth_bins must be a positive odd integer')
    smoothed = uniform_filter1d(probabilities, size=config.smooth_bins, mode='nearest')
    fall_mask = smoothed >= config.threshold
    max_gap_bins = int(round(config.merge_gap / bin_s))
    intervals = find_fall_intervals(experiment, fall_mask, max_gap_bins)
    predictions = []
    for first, last in intervals:
        start_time = first * bin_s
        end_time = min(last * bin_s, duration_s)
        if end_time <= start_time:
            continue
        if end_time - start_time < config.min_duration - 1e-10:
            continue
        predictions.append({
            'stream_id': stream_id,
            't_start': round(start_time, 3),
            't_end': round(end_time, 3),
            'score': float(np.max(smoothed[first:last])),
            't_alarm': None
        })
    return predictions


def decoder_rank(experiment: ExperimentState, report):
    score = report['ranking_score']

    def finite(value, fallback):
        return float(value) if value is not None and np.isfinite(value) else fallback
    return (
        finite(score['f1_mean'], -np.inf),
        -finite(score['start_error_median_abs'], np.inf),
        -finite(score['false_alarms_per_hour'], np.inf)
    )


def decode_streams(
    experiment: ExperimentState,
    score_by_stream,
    decoder,
    stream_durations_map,
    correction=None,
    bin_s=None
):
    if bin_s is None:
        bin_s = experiment.BIN_S
    events = []
    for sid, scores in score_by_stream.items():
        detected = decode_falls(
            experiment,
            sid,
            scores,
            stream_durations_map[sid],
            decoder,
            bin_s=bin_s
        )
        if correction is not None:
            detected = apply_boundary_correction(
                experiment,
                detected,
                stream_durations_map[sid],
                correction,
                bin_s
            )
        events.extend(detected)
    return events


def select_decoder(experiment: ExperimentState, score_by_stream, stream_durations_map, reference_events, bin_s=None):
    if bin_s is None:
        bin_s = experiment.BIN_S
    chosen, chosen_report, best_key = (None, None, (-np.inf, -np.inf, -np.inf))
    rows = []
    stream_ids = set(score_by_stream)
    subset_durations = {sid: stream_durations_map[sid] for sid in stream_ids}
    subset_truth = [e for e in reference_events if e['stream_id'] in stream_ids]
    for config in experiment.DECODER_CANDIDATES:
        events = decode_streams(experiment, score_by_stream, config, subset_durations, bin_s=bin_s)
        report = experiment.evaluate(subset_truth, events, subset_durations)
        score = report['ranking_score']
        rows.append({
            **asdict(config),
            'Ranking F1': score['f1_mean'],
            'False alarms/h': score['false_alarms_per_hour'],
            'Start error (s)': score['start_error_median_abs']
        })
        rank = decoder_rank(experiment, report)
        if chosen is None or rank > best_key:
            chosen, chosen_report, best_key = (config, report, rank)
    return (
        chosen,
        chosen_report,
        pd.DataFrame(rows).sort_values(['Ranking F1', 'Start error (s)', 'False alarms/h'], ascending=[False, True, True], na_position='last').reset_index(drop=True)
    )


def apply_boundary_correction(experiment: ExperimentState, predictions, duration_s, correction, bin_s=None):
    if bin_s is None:
        bin_s = experiment.BIN_S
    corrected = []
    for event in predictions:
        start = float(np.clip(event['t_start'] - correction.start_s, 0, duration_s))
        end = float(np.clip(event['t_end'] - correction.end_s, 0, duration_s))
        if end - start < bin_s:
            start, end = (event['t_start'], event['t_end'])
        if start < end:
            corrected.append({
                **event,
                't_start': round(start, 3),
                't_end': round(end, 3),
                # Preserve the alarm timestamp. Boundary adjustment changes
                # localisation only, never when an alarm was raised.
            })
    return corrected


def select_boundary_correction(
    experiment: ExperimentState,
    calibration_scores,
    decoder,
    calibration_durations,
    reference_events
):
    raw = decode_streams(experiment, calibration_scores, decoder, calibration_durations)
    errors = {'start': [], 'end': []}
    for sid in calibration_scores:
        actual = [e for e in reference_events if e['stream_id'] == sid]
        predicted = [e for e in raw if e['stream_id'] == sid]
        matches = experiment._match_stream(actual, predicted, theta=0.3)
        for prediction_idx, truth_idx, _ in matches['pairs']:
            event, ref = (predicted[prediction_idx], matches['scored'][truth_idx])
            errors['start'].append(event['t_start'] - ref['t_start'])
            errors['end'].append(event['t_end'] - ref['t_end'])

    def bias(values):
        return round(float(np.clip(
            0.75 * np.median(values),
            -0.4,
            0.4
        )), 3) if len(values) >= 8 else 0.0
    proposed = BoundaryCorrection(bias(errors['start']), bias(errors['end']))
    baseline_report = experiment.evaluate(reference_events, raw, calibration_durations)
    adjusted = decode_streams(experiment, calibration_scores, decoder, calibration_durations, proposed)
    adjusted_report = experiment.evaluate(reference_events, adjusted, calibration_durations)
    baseline = baseline_report['ranking_score']
    adjusted = adjusted_report['ranking_score']
    baseline_f1, adjusted_f1 = baseline['f1_mean'], adjusted['f1_mean']
    if baseline_f1 is None or adjusted_f1 is None:
        return BoundaryCorrection()
    if not np.isfinite([baseline_f1, adjusted_f1]).all():
        return BoundaryCorrection()

    # Never trade detection F1 away for a nicer localisation statistic.
    if adjusted_f1 < baseline_f1 - 1e-10:
        return BoundaryCorrection()
    if adjusted_f1 >= baseline_f1 + 0.005:
        return proposed

    # If event F1 is unchanged, require a measurable improvement in onset
    # localisation without materially worsening the false-alarm rate.
    old_error = baseline.get('start_error_median_abs')
    new_error = adjusted.get('start_error_median_abs')
    old_fa = baseline.get('false_alarms_per_hour')
    new_fa = adjusted.get('false_alarms_per_hour')
    if any(v is None or not np.isfinite(v)
           for v in (old_error, new_error, old_fa, new_fa)):
        return BoundaryCorrection()
    if new_error <= old_error - 0.02 and new_fa <= old_fa + 1e-8:
        return proposed
    return BoundaryCorrection()


def configure_event_decoding(experiment: ExperimentState):
    """The event decoder candidate grid and boundary-correction settings were configured."""
    THRESHOLDS = (0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9)
    MINIMUM_DURATIONS = (0.2, 0.4, 0.6, 0.8)
    MERGE_GAPS = (0.0, 0.2, 0.4, 0.6)
    SMOOTHING_WINDOWS = (1, 3, 5, 7)
    experiment.DECODER_CANDIDATES = [Decoder(*config) for config in product(
        THRESHOLDS,
        MINIMUM_DURATIONS,
        MERGE_GAPS,
        SMOOTHING_WINDOWS
    )]


def calibrate_neural_decoders(experiment: ExperimentState):
    """Calibrate neural decoders and boundary corrections using TRAIN data."""

    experiment.NN_CAL_PROBS = {}
    experiment.NN_SELECTED_DECODERS = {}
    experiment.NN_SELECTED_CORRECTIONS = {}

    NN_CAL_REPORTS = {}
    NN_DECODER_GRIDS = {}

    calibration_durations = {
        sid: experiment.durations[sid]
        for sid in experiment.NN_CALIB_IDS
    }

    calibration_truth = [
        event for event in experiment.truth
        if event["stream_id"] in experiment.NN_CALIB_IDS
    ]

    for name in experiment.NN_MODEL_NAMES:
        scores = {
            sid: predict_continuous(
                experiment,
                experiment.NN_TRAINED[name],
                experiment.NN_NORMALIZED[sid]
            )
            for sid in experiment.NN_CALIB_IDS
        }

        # 1. Select decoder parameters
        decoder, report, grid = select_decoder(
            experiment,
            scores,
            calibration_durations,
            calibration_truth
        )

        # 2. Select start/end boundary correction
        correction = select_boundary_correction(
            experiment,
            scores,
            decoder,
            calibration_durations,
            calibration_truth
        )

        # 3. Store the selected parameters
        experiment.NN_CAL_PROBS[name] = scores
        experiment.NN_SELECTED_DECODERS[name] = decoder
        experiment.NN_SELECTED_CORRECTIONS[name] = correction

        corrected_events = decode_streams(
            experiment, scores, decoder, calibration_durations, correction
        )
        final_report = experiment.evaluate(
            calibration_truth, corrected_events, calibration_durations
        )
        NN_CAL_REPORTS[name] = final_report
        NN_DECODER_GRIDS[name] = grid

        grid.to_csv(
            experiment.NN_REPORTS / f"{name}_decoder_search.csv",
            index=False
        )

        print(
            f"{name:16} "
            f"F1={final_report['ranking_score']['f1_mean']:.4f} | "
            f"Decoder={decoder} | "
            f"Correction={correction}"
        )

    experiment.NN_CAL_REPORTS = NN_CAL_REPORTS





def calibrate_fusion(experiment: ExperimentState):
    """Fusion weights and event-decoder parameters were selected from disjoint calibration recordings."""

    # Rank neural networks using their event-level calibration F1.
    ranked_models = sorted(
        experiment.NN_MODEL_NAMES,
        key=lambda name: (
            experiment.NN_CAL_REPORTS[name]['ranking_score']['f1_mean']
            if experiment.NN_CAL_REPORTS[name]['ranking_score']['f1_mean'] is not None
            else -1.0
        ),
        reverse=True
    )

    experiment.FUSION_MEMBERS = tuple(ranked_models[:3])
    experiment.FUSION_NAME = "_".join(experiment.FUSION_MEMBERS) + "_Fusion"

    FUSION_WEIGHT_IDS = ('train_06',)
    FUSION_DECODER_IDS = ('train_10',)
    FUSION_WEIGHT_LIBRARY = {
        'equal': (1 / 3, 1 / 3, 1 / 3),
        'cnn_focused': (0.6, 0.2, 0.2),
        'tcn_focused': (0.2, 0.6, 0.2),
        'lstm_focused': (0.2, 0.2, 0.6),
        'cnn_tcn': (0.5, 0.5, 0.0),
        'cnn_lstm': (0.5, 0.0, 0.5),
        'tcn_lstm': (0.0, 0.5, 0.5)
    }
    FUSION_FIXED_WEIGHT_DECODER = Decoder(0.5, 0.6, 0.4, 3)
    if set(FUSION_WEIGHT_IDS) & set(FUSION_DECODER_IDS):
        raise ValueError('Weight and decoder selection must use separate training streams')
    weight_predictions = {name: {sid: experiment.NN_CAL_PROBS[name][sid] for sid in FUSION_WEIGHT_IDS} for name in experiment.FUSION_MEMBERS}
    weight_durations = {sid: experiment.durations[sid] for sid in FUSION_WEIGHT_IDS}
    fusion_weight_results = []
    for label, weights in FUSION_WEIGHT_LIBRARY.items():
        scores = blend_probabilities(experiment, weight_predictions, weights)
        predicted = decode_streams(experiment, scores, FUSION_FIXED_WEIGHT_DECODER, weight_durations)
        report = experiment.evaluate(
            [e for e in experiment.truth if e['stream_id'] in FUSION_WEIGHT_IDS],
            predicted,
            weight_durations
        )
        fusion_weight_results.append({
            'Candidate': label,
            'Weights': weights,
            'Ranking F1': report['ranking_score']['f1_mean'],
            'False alarms/h': report['ranking_score']['false_alarms_per_hour']
        })
    FUSION_WEIGHT_RESULTS = pd.DataFrame(fusion_weight_results).sort_values(['Ranking F1', 'False alarms/h'], ascending=[False, True]).reset_index(drop=True)
    FUSION_WEIGHT_LABEL = FUSION_WEIGHT_RESULTS.iloc[0]['Candidate']
    experiment.FUSION_WEIGHTS = FUSION_WEIGHT_LIBRARY[FUSION_WEIGHT_LABEL]
    fusion_decoder_scores = blend_probabilities(
        experiment,
        {name: {sid: experiment.NN_CAL_PROBS[name][sid] for sid in FUSION_DECODER_IDS} for name in experiment.FUSION_MEMBERS},
        experiment.FUSION_WEIGHTS
    )
    experiment.FUSION_DECODER, FUSION_CAL_REPORT, FUSION_DECODER_GRID = select_decoder(
        experiment,
        fusion_decoder_scores,
        {sid: experiment.durations[sid] for sid in FUSION_DECODER_IDS},
        experiment.truth
    )
    FUSION_WEIGHT_RESULTS.to_csv(experiment.REPORT_DIR / 'fusion_weights.csv', index=False)
    FUSION_DECODER_GRID.to_csv(experiment.REPORT_DIR / 'fusion_decoder_search.csv', index=False)
    print(
        'Fusion:',
        FUSION_WEIGHT_LABEL,
        '| Weights:',
        experiment.FUSION_WEIGHTS,
        '| Decoder:',
        experiment.FUSION_DECODER
    )
    save_table(experiment, FUSION_WEIGHT_RESULTS, "fusion_weight_comparison.csv")


def save_selected_configuration(experiment: ExperimentState):
    """Frozen decoder and fusion settings were saved with the trained checkpoints."""
    manifest = {
        'feature_version': experiment.FEATURE_VERSION,
        'bin_seconds': experiment.BIN_S,
        'neural_decoders': {name: asdict(config) for name, config in experiment.NN_SELECTED_DECODERS.items()},
        "neural_boundary_corrections": {
            name: asdict(correction)
            for name, correction
            in experiment.NN_SELECTED_CORRECTIONS.items()
        },
        'fusion_name': experiment.FUSION_NAME,
        'fusion_members': list(experiment.FUSION_MEMBERS),
        'fusion_weights': list(experiment.FUSION_WEIGHTS),
        'fusion_decoder': asdict(experiment.FUSION_DECODER)
    }
    path = experiment.MODEL_DIR / 'selected_decoders.json'
    path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'  [CONFIG] {path.name} | folder: {path.parent.name}')


def load_selected_configuration(experiment: ExperimentState):
    """Trained decoders and fusion parameters were restored without recalibration."""
    path = experiment.MODEL_DIR / 'selected_decoders.json'
    if not path.is_file():
        raise FileNotFoundError(f'Missing decoder selection file: {path}. Run training first.')
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if manifest['feature_version'] != experiment.FEATURE_VERSION or not np.isclose(manifest['bin_seconds'], experiment.BIN_S):
        raise ValueError('Decoder configuration does not match the current features')
    experiment.NN_SELECTED_DECODERS = {name: Decoder(**value) for name, value in manifest['neural_decoders'].items()}
    if set(experiment.NN_SELECTED_DECODERS) != set(experiment.NN_MODEL_NAMES):
        raise ValueError('Incomplete neural decoder configuration')
    experiment.FUSION_NAME = manifest['fusion_name']
    experiment.FUSION_MEMBERS = tuple(manifest['fusion_members'])
    experiment.FUSION_WEIGHTS = tuple(manifest['fusion_weights'])
    experiment.FUSION_DECODER = Decoder(**manifest['fusion_decoder'])
    experiment.NN_SELECTED_CORRECTIONS = {
        name: BoundaryCorrection(**values)
        for name, values in
        manifest.get("neural_boundary_corrections", {}).items()
    }


def normalise_features(experiment: ExperimentState, X):
    """Standardise and clip 56 radar features."""
    X = np.asarray(X, dtype=np.float32)
    normalised = np.clip((X - experiment.NN_MEAN) / experiment.NN_STD, -8, 8)
    return np.ascontiguousarray(normalised, dtype=np.float32)


def early_calibration_ap(experiment: ExperimentState, model, loader):
    """Calculate average precision on held-out TRAIN calibration windows."""
    model.eval()
    y_true, y_prob = ([], [])
    with torch.inference_mode():
        for xb, yb in loader:
            logits = model(xb.to(experiment.NN_DEVICE))
            probabilities = torch.sigmoid(logits).cpu().numpy()
            y_prob.extend(probabilities.tolist())
            y_true.extend(yb.numpy().tolist())
    if len(set(y_true)) < 2:
        return float('nan')
    return float(average_precision_score(y_true, y_prob))


def early_calibration_f1(experiment: ExperimentState, model, loader):
    """Bin-level F1 on held-out TRAIN calibration windows (fixed threshold 0.5)."""
    model.eval()
    y_true, predictions = [], []
    with torch.inference_mode():
        for xb, yb in loader:
            p = torch.sigmoid(model(xb.to(experiment.NN_DEVICE))).cpu().numpy()
            predictions.extend((p.reshape(-1) >= 0.5).astype(int).tolist())
            y_true.extend(yb.cpu().numpy().astype(int).tolist())
    if len(set(y_true)) < 2:
        return float('nan')
    return float(f1_score(y_true, predictions, zero_division=0))


@torch.inference_mode()
def predict_continuous(experiment: ExperimentState, model, normalized_X, batch_size=None):
    """Predict fall probability for every 0.2-second bin."""
    if batch_size is None:
        batch_size = experiment.NN_INFERENCE_BATCH
    model.eval()
    radius = experiment.NN_WINDOW_BINS // 2
    padded = np.pad(normalized_X, ((radius, radius), (0, 0)), mode='edge')
    windows = np.lib.stride_tricks.sliding_window_view(
        padded,
        window_shape=experiment.NN_WINDOW_BINS,
        axis=0
    )
    assert windows.shape == (len(normalized_X), normalized_X.shape[1], experiment.NN_WINDOW_BINS)
    probabilities = np.empty(len(normalized_X), dtype=np.float32)
    for start in range(0, len(probabilities), batch_size):
        batch = np.ascontiguousarray(windows[start:start + batch_size])
        xb = torch.from_numpy(batch).to(experiment.NN_DEVICE)
        scores = torch.sigmoid(model(xb)).cpu().numpy()
        probabilities[start:start + len(scores)] = scores
    return probabilities


def train_neural_model(experiment: ExperimentState, name):
    """Train a neural network with weighted sampling and early stopping."""
    from stage4_tuning import configure_neural_architecture
    model = configure_neural_architecture(
        experiment.NN_FACTORIES[name](channels=experiment.NN_INPUT_FEATURES,
            depth_variant=int(getattr(experiment, "NN_TUNED_DEPTH_VARIANT", 0))),
        dropout=getattr(experiment, 'NN_TUNED_DROPOUT', 0.2),
        kernel_size=getattr(experiment, 'NN_TUNED_KERNEL_SIZE', None),
        activation=getattr(experiment, 'NN_TUNED_ACTIVATION', None),
    ).to(experiment.NN_DEVICE)
    optimizer_cls = {'Adam': torch.optim.Adam, 'AdamW': torch.optim.AdamW,
                     'SGD': torch.optim.SGD, 'RMSprop': torch.optim.RMSprop,
                     'NAdam': torch.optim.NAdam}[
        getattr(experiment, 'NN_TUNED_OPTIMIZER', 'AdamW')]
    optimizer_name = getattr(experiment, 'NN_TUNED_OPTIMIZER', 'AdamW')
    extra = {'momentum': getattr(experiment, 'NN_TUNED_MOMENTUM', 0.9)} if optimizer_name in ('SGD','RMSprop') else {}
    optimizer = optimizer_cls(model.parameters(), lr=experiment.NN_LEARNING_RATE,
                              weight_decay=experiment.NN_WEIGHT_DECAY, **extra)
    pos_weight = getattr(experiment, 'NN_TUNED_POSITIVE_WEIGHT', 1.0)
    if pos_weight == 'balanced':
        pos_weight = min(20., max(1., float((experiment.weight_tensor.numel() -
            (experiment.weight_tensor > 1).sum().item()) / max(1, (experiment.weight_tensor > 1).sum().item()))))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([float(pos_weight)],device=experiment.NN_DEVICE))
    sampler = WeightedRandomSampler(
        experiment.weight_tensor,
        num_samples=min(len(experiment.nn_fit_dataset), experiment.NN_SAMPLES_PER_EPOCH),
        replacement=True
    )
    loader = DataLoader(
        experiment.nn_fit_dataset,
        batch_size=experiment.NN_BATCH_SIZE,
        sampler=sampler,
        num_workers=0,
        pin_memory=experiment.NN_DEVICE.type == 'cuda'
    )
    # Use Average Precision for neural checkpoint selection and early stopping.
    # This preserves the original training objective across all architectures.
    checkpoint_metric = 'AP'
    best_f1 = -1.0
    best_state = None
    best_epoch = 0
    stale = 0
    records = []
    for epoch in range(1, experiment.NN_MAX_EPOCHS + 1):
        model.train()
        running_loss = 0.0
        total_samples = 0
        started = time.perf_counter()
        for xb, yb in loader:
            xb = xb.to(experiment.NN_DEVICE)
            yb = yb.to(experiment.NN_DEVICE)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(getattr(experiment, "NN_TUNED_GRADIENT_CLIP", 2.0)))
            optimizer.step()
            running_loss += loss.item() * len(yb)
            total_samples += len(yb)
        train_loss = running_loss / max(total_samples, 1)
        calibration_f1 = (early_calibration_ap(experiment, model, experiment.calib_early_loader)
                          if checkpoint_metric == 'AP'
                          else early_calibration_f1(experiment, model, experiment.calib_early_loader))
        records.append({
            'epoch': epoch,
            'train_bce': train_loss,
            ('calibration_AP' if checkpoint_metric == 'AP' else 'calibration_F1'): calibration_f1,
            'seconds': time.perf_counter() - started
        })
        print(f"{name:<15} Epoch {epoch:02d}/{experiment.NN_MAX_EPOCHS} | BCE={train_loss:.4f} | Calibration {checkpoint_metric}={calibration_f1:.4f} | {records[-1]['seconds']:.1f}s", flush=True)
        if np.isfinite(calibration_f1) and calibration_f1 > best_f1 + 0.0001:
            best_f1 = calibration_f1
            best_epoch = epoch
            stale = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= experiment.NN_PATIENCE:
                print(f'Early stopping: calibration {checkpoint_metric} stopped improving.')
                break
    if best_state is None:
        raise RuntimeError(f'{name} did not produce a valid checkpoint')
    model.load_state_dict(best_state)
    model.eval()
    info = {'best_epoch': best_epoch, f'best_calibration_{checkpoint_metric}': best_f1,
            'checkpoint_metric': checkpoint_metric}
    return (model, pd.DataFrame(records), info)


def save_neural_checkpoint(experiment: ExperimentState, name, model, curve, info):
    """Save model weights, training configuration and normalisation."""
    path = experiment.NN_SAVED_MODELS_DIR / f'{name}_model.pt'
    if path.is_file():
        backup = path.with_name(f'{path.stem}_previous{path.suffix}')
        if not backup.exists():
            shutil.copy2(path, backup)
            print(f'  [BACKUP] {backup.name} | folder: {backup.parent.name}')
    torch.save({
        'model_name': name,
        'state_dict': model.state_dict(),
        'feature_version': experiment.FEATURE_VERSION,
        'window_bins': experiment.NN_WINDOW_BINS,
        'bin_s': experiment.NN_BIN_S,
        'input_features': experiment.NN_INPUT_FEATURES,
        'feature_mean': torch.from_numpy(experiment.NN_MEAN.copy()),
        'feature_std': torch.from_numpy(experiment.NN_STD.copy()),
        'calibration_ids': experiment.NN_CALIB_IDS,
        'training_info': info
    }, path)
    curve.to_csv(experiment.NN_SAVED_MODELS_DIR / f'{name}_learning_curve.csv', index=False)
    print(f'  [MODEL] {path.name} | folder: {path.parent.name}')


def load_neural_checkpoint(experiment: ExperimentState, name):
    """Restore a previously trained neural network."""
    path = experiment.NN_SAVED_MODELS_DIR / f'{name}_model.pt'
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint['model_name'] != name:
        raise ValueError(f'Incorrect checkpoint model: {name}')
    if checkpoint['feature_version'] != experiment.FEATURE_VERSION:
        raise ValueError(f'{name}: feature version mismatch')
    if checkpoint['window_bins'] != experiment.NN_WINDOW_BINS:
        raise ValueError(f'{name}: temporal window mismatch')
    if not np.isclose(checkpoint['bin_s'], experiment.NN_BIN_S):
        raise ValueError(f'{name}: feature resolution mismatch')
    if checkpoint['input_features'] != experiment.NN_INPUT_FEATURES:
        raise ValueError(f'{name}: input feature mismatch')
    if checkpoint.get('calibration_ids') != experiment.NN_CALIB_IDS:
        raise ValueError(f'{name}: calibration split mismatch')
    if not np.allclose(checkpoint['feature_mean'].cpu().numpy(), experiment.NN_MEAN):
        raise ValueError(f'{name}: normalisation mean mismatch')
    if not np.allclose(checkpoint['feature_std'].cpu().numpy(), experiment.NN_STD):
        raise ValueError(f'{name}: normalisation std mismatch')
    from stage4_tuning import configure_neural_architecture
    options = checkpoint.get('training_info', {}).get('tuned_hyperparameters', {})
    model = configure_neural_architecture(
        experiment.NN_FACTORIES[name](channels=experiment.NN_INPUT_FEATURES,
            depth_variant=int(options.get('NN_TUNED_DEPTH_VARIANT', 0))),
        dropout=options.get('NN_TUNED_DROPOUT', 0.2),
        kernel_size=options.get('NN_TUNED_KERNEL_SIZE', None),
        activation=options.get('NN_TUNED_ACTIVATION', None),
    ).to(experiment.NN_DEVICE)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    curve_path = experiment.NN_SAVED_MODELS_DIR / f'{name}_learning_curve.csv'
    curve = pd.read_csv(curve_path) if curve_path.exists() else pd.DataFrame()
    return (model, curve, checkpoint.get('training_info', {}))


def blend_probabilities(experiment: ExperimentState, prob_dict, weights, members=None):
    if members is None:
        members = experiment.FUSION_MEMBERS
    if set(members) - set(prob_dict):
        raise KeyError('One or more fusion models are missing.')
    stream_ids = set(prob_dict[members[0]])
    if any((set(prob_dict[name]) != stream_ids for name in members)):
        raise ValueError('Fusion models must cover identical streams.')
    if len(weights) != len(members):
        raise ValueError('Number of fusion weights must match the number of models.')
    if any((w < 0 for w in weights)) or not np.isclose(sum(weights), 1.0):
        raise ValueError('Fusion weights must be non-negative and sum to one.')
    blended = {}
    for sid in sorted(stream_ids):
        arrays = [np.asarray(prob_dict[name][sid], dtype=np.float64) for name in members]
        if len({len(arr) for arr in arrays}) != 1:
            raise ValueError(f'Temporal alignment mismatch: {sid}')
        blended[sid] = np.clip(
            sum((weight * arr for weight, arr in zip(weights, arrays))),
            0.0,
            1.0
        ).astype(np.float32)
    return blended


def model_scores(experiment: ExperimentState, name, features_by_stream, normalized_by_stream):
    if name in experiment.CLASSICAL_MODELS:
        return {sid: experiment.CLASSICAL_MODELS[name].predict_proba(features)[:, 1].astype(np.float32) for sid, features in features_by_stream.items()}
    if name in experiment.NN_TRAINED:
        return {sid: predict_continuous(
            experiment,
            experiment.NN_TRAINED[name],
            normalized_by_stream[sid]
        ) for sid in features_by_stream}
    if name == experiment.FUSION_NAME:
        members = {member: model_scores(
            experiment,
            member,
            features_by_stream,
            normalized_by_stream
        ) for member in experiment.FUSION_MEMBERS}
        return blend_probabilities(experiment, members, experiment.FUSION_WEIGHTS)
    raise KeyError(name)


def model_decoder(experiment: ExperimentState, name):
    if name in experiment.CLASSICAL_MODELS:
        return (experiment.CLASSICAL_DECODERS[name], experiment.CLASSICAL_CORRECTIONS[name])
    if name in experiment.NN_SELECTED_DECODERS:
        return (
            experiment.NN_SELECTED_DECODERS[name],
            experiment.NN_SELECTED_CORRECTIONS.get(
                name, BoundaryCorrection()
            )
        )
    if name == experiment.FUSION_NAME:
        return (experiment.FUSION_DECODER, None)
    raise KeyError(name)


def inspect_neural_architectures(experiment: ExperimentState):
    """The CNN, TCN, recurrent and image-inspired architectures were validated against the input shape."""
    experiment.NN_FACTORIES = {
        'CNN_Small': CNN_Small,
        'CNN_MultiScale': CNN_MultiScale,
        'TCN': TCN,
        'BiLSTM': BiLSTM,
        'ResNet1D': ResNet1D,
        'VGG1D': VGG1D,
        'AlexNet1D': AlexNet1D
    }
    NN_ARCH_ROWS = []
    for name in experiment.NN_MODEL_NAMES:
        model = experiment.NN_FACTORIES[name](channels=experiment.NN_INPUT_FEATURES)
        model.eval()
        with torch.no_grad():
            example = torch.zeros(2, experiment.NN_INPUT_FEATURES, experiment.NN_WINDOW_BINS)
            logits = model(example)
        assert logits.shape == (2,), f'{name}: Invalid output {logits.shape}'
        NN_ARCH_ROWS.append({
            'Model': name,
            'Parameters': sum((p.numel() for p in model.parameters() if p.requires_grad)),
            'Input': f'(N, {experiment.NN_INPUT_FEATURES}, {experiment.NN_WINDOW_BINS})',
            'Output': str(tuple(logits.shape))
        })
    NN_ARCH_TABLE = pd.DataFrame(NN_ARCH_ROWS)
    save_table(experiment, NN_ARCH_TABLE, "neural_architecture_summary.csv")
    experiment.NN_TRAINED = {}