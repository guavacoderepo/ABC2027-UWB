"""Model tuning (pipeline Stage 4a): top-four selection and recording-grouped three-fold GridSearchCV.

The pre-trained model families were ranked on TRAIN calibration recordings; the
four leading families were then tuned with a source-overlap-purged, stream-
grouped three-fold search. A tuned model replaced its baseline only when the
out-of-fold (OOF) F1 improvement guard passed. Neither validation nor test
recordings were used during tuning or selection.
"""
from __future__ import annotations

import json
from functools import partial
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .data_processing import collect_held_sources, create_fall_labels, purge_shared_intervals
from .experiment_state import ExperimentState
from .hyperparameter_tuning import model_space
from .modeling import (
    NN_ARCHITECTURES,
    build_optimizer,
    calibrate_fusion,
    calibrate_neural_decoders,
    model_scores,
    save_selected_configuration,
)
from .reporting import get_logger, save_table

log = get_logger(__name__)


# =========================================================================== #
# Architecture options and the sklearn-compatible neural wrapper
# =========================================================================== #
def configure_neural_architecture(model, dropout=0.2, kernel_size=None, activation=None):
    """Tunable dropout, activation and temporal kernel width were applied to an existing model.

    Only temporal convolutions were changed (1x1 projections were preserved),
    and dilation-aware padding kept the temporal dimension unchanged. With the
    default arguments the model was returned functionally unchanged.
    """
    if not (0 <= float(dropout) < 1):
        raise ValueError('dropout must be in [0, 1)')
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = float(dropout)
        if isinstance(module, nn.LSTM) and module.num_layers > 1:
            module.dropout = float(dropout)
    if activation is not None:
        activations = {'GELU': nn.GELU, 'ReLU': nn.ReLU, 'SiLU': nn.SiLU}
        if activation not in activations:
            raise ValueError(f'Unsupported activation: {activation}')
        def change_activations(parent):
            for key, child in list(parent.named_children()):
                if isinstance(child, (nn.GELU, nn.ReLU, nn.SiLU)):
                    setattr(parent, key, activations[activation]())
                else:
                    change_activations(child)
        change_activations(model)
    if kernel_size is not None:
        k = int(kernel_size)
        if k < 3 or k % 2 != 1:
            raise ValueError('kernel_size must be odd and at least 3')
        def replace(module):
            for name, child in list(module.named_children()):
                if isinstance(child, nn.Conv1d) and child.kernel_size[0] > 1:
                    new = nn.Conv1d(child.in_channels, child.out_channels, k,
                                    stride=child.stride, padding=((k-1)*child.dilation[0])//2,
                                    dilation=child.dilation, groups=child.groups,
                                    bias=child.bias is not None,
                                    padding_mode=child.padding_mode)
                    setattr(module, name, new)
                else:
                    replace(child)
        replace(model)
    return model


def neural_parameter_grid(cfg, name):
    """The neural search grid was built: 3 depths x 2 optimizers x 2 learning rates = 12 candidates.

    Weight decay and the 12 training epochs were fixed to contain CPU cost.
    Depth 0 reproduced the original architecture; depths 1 and 2 explored
    shallower/deeper TCN and BiLSTM variants, and extra refinement layers for
    the convolutional networks.
    """
    return {
        'depth_variant': list(cfg.get('gridsearch_neural_depth_variants', [0, 1, 2])),
        'optimizer_name': list(cfg.get('gridsearch_neural_optimizers', ['AdamW', 'NAdam'])),
        'lr': list(cfg.get('gridsearch_neural_learning_rates', [0.0003, 0.001])),
    }


class NeuralWindowEstimator(ClassifierMixin, BaseEstimator):
    """A cloneable sklearn estimator wrapping a native architecture, with fold-specific standardisation."""
    def __init__(self, architecture='CNN_Small', lr=0.001, weight_decay=0.0001,
                 batch_size=256, epochs=3, seed=2027, channels=56, device='cpu',
                 dropout=0.2, kernel_size=None, optimizer_name='AdamW',
                 positive_weight='balanced', gradient_clip=2.0, activation=None, momentum=0.9, depth_variant=0):
        self.architecture = architecture
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.seed = seed
        self.channels = channels
        self.device = device
        self.dropout = dropout
        self.kernel_size = kernel_size
        self.optimizer_name = optimizer_name
        self.positive_weight = positive_weight
        self.gradient_clip = gradient_clip
        self.activation = activation
        self.momentum = momentum
        self.depth_variant = depth_variant

    def fit(self, X, y):
        """The wrapped network was trained on (N, channels, time) windows of one fold."""
        factory = NN_ARCHITECTURES[self.architecture]
        X = np.asarray(X, np.float32)
        y = np.asarray(y, np.int64)
        self.classes_ = np.array([0, 1])
        # Standardisation statistics were estimated from the fold's training windows only.
        self.mean_ = X.mean(axis=(0, 2), keepdims=True)
        self.std_ = np.maximum(X.std(axis=(0, 2), keepdims=True), 1e-4)
        X = np.clip((X - self.mean_) / self.std_, -8, 8)
        torch.manual_seed(self.seed)
        self.model_ = configure_neural_architecture(
            factory(channels=self.channels, depth_variant=int(self.depth_variant)), self.dropout, self.kernel_size, self.activation).to(self.device)
        optimizer = build_optimizer(self.optimizer_name, self.model_.parameters(), self.lr,
                                    self.weight_decay, self.momentum)
        weight = (min(20., max(1., float((y == 0).sum()) / max(1, (y == 1).sum())))
                  if self.positive_weight == "balanced" else float(self.positive_weight))
        loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([weight], device=self.device))
        loader = DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y.astype('float32'))),
                            batch_size=self.batch_size, shuffle=True)
        for _ in range(self.epochs):
            self.model_.train()
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                loss(self.model_(xb), yb).backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), float(self.gradient_clip))
                optimizer.step()
        self.model_.eval()
        return self

    def predict_proba(self, X):
        """Class probabilities were returned as ``[1 - p, p]``."""
        X = np.clip((np.asarray(X, np.float32) - self.mean_) / self.std_, -8, 8)
        loader = DataLoader(TensorDataset(torch.from_numpy(X)), batch_size=self.batch_size)
        p = []
        with torch.inference_mode():
            for (xb,) in loader:
                p.append(torch.sigmoid(self.model_(xb.to(self.device))).cpu().numpy().reshape(-1))
        p = np.concatenate(p)
        return np.column_stack([1-p, p])

    def predict(self, X):
        """Hard labels were returned at the 0.5 threshold."""
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# =========================================================================== #
# Sampling, shortlist and fold construction
# =========================================================================== #
def _sample(experiment: ExperimentState, stream_ids, cap):
    """Complete temporal windows were sampled per stream (at most ``cap``, half falls where possible).

    Folds were later grouped by stream, so a recording was never split.
    """
    rng = np.random.default_rng(experiment.RANDOM_SEED)
    Xs, ys, gs, ts = [], [], [], []
    radius = experiment.NN_WINDOW_BINS // 2
    for sid in stream_ids:
        features = np.asarray(experiment.X_all[sid], np.float32)
        labels, eligible = create_fall_labels(experiment, sid, len(features), experiment.truth, experiment.BIN_S)
        indices = np.flatnonzero(eligible & experiment.NN_TRAIN_ALLOWED[sid])
        pos = indices[labels[indices] == 1]
        neg = indices[labels[indices] == 0]
        a = rng.choice(pos, size=min(len(pos), cap//2), replace=False)
        b = rng.choice(neg, size=min(len(neg), cap-len(a)), replace=False)
        selected = np.sort(np.r_[a, b])
        if len(selected) == 0:
            continue
        padded = np.pad(features, ((radius, radius), (0, 0)), mode='edge')
        Xs.append(np.stack([padded[i:i+experiment.NN_WINDOW_BINS].T for i in selected]))
        ys.append(labels[selected].astype(int))
        gs.extend([sid]*len(selected))
        ts.extend(selected.tolist())
    return np.concatenate(Xs), np.concatenate(ys), np.asarray(gs), np.asarray(ts, dtype=int)


def _calibration_ranking(experiment: ExperimentState):
    """The initial models were compared on TRAIN calibration streams unseen during fitting.

    Classical models were temporarily re-fitted on the disjoint NN_FIT streams,
    because the Stage-3 classical classifiers had already seen the NN_CALIB
    recordings. Neural models already excluded those recordings from training.
    """
    sids = list(experiment.NN_CALIB_IDS)
    features = {sid: experiment.X_all[sid] for sid in sids}
    normal = {sid: experiment.NN_NORMALIZED[sid] for sid in sids}
    rows = []
    names = [n for n in dict.fromkeys([*experiment.MODEL_NAMES, *experiment.NN_MODEL_NAMES])
             if n != 'GradientBoostingHoldout']
    # Fair temporary classical baselines were trained on the neural fit subset ONLY
    # (at most 1,200 leakage-safe bins per stream).
    rng = np.random.default_rng(experiment.RANDOM_SEED)
    Xs, ys = [], []
    for sid in experiment.NN_FIT_IDS:
        labels, eligible = create_fall_labels(experiment, sid, len(experiment.X_all[sid]),
                                               experiment.truth, experiment.BIN_S)
        allowed = np.flatnonzero(eligible & experiment.NN_TRAIN_ALLOWED[sid])
        if not len(allowed):
            continue
        idx = rng.choice(allowed, size=min(1200, len(allowed)), replace=False)
        Xs.append(experiment.X_all[sid][idx])
        ys.append(labels[idx])
    if not Xs:
        raise RuntimeError('No leakage-safe training records for calibration shortlist')
    Xfit, yfit = np.concatenate(Xs), np.concatenate(ys)
    if len(np.unique(yfit)) < 2:
        raise RuntimeError('Shortlist training subset lacks a class')
    for name in names:
        if name in experiment.NN_MODEL_NAMES:
            scores = model_scores(experiment, name, features, normal)
        else:
            family = 'GradientBoosting' if name.startswith('GradientBoosting') else name
            estimator, _ = model_space(experiment.RANDOM_SEED)[family]
            estimator.fit(Xfit, yfit)
            scores = {sid: estimator.predict_proba(features[sid])[:, 1] for sid in sids}
        # Bin-level F1 at 0.5 was computed over the valid calibration bins.
        y, p = [], []
        for sid in sids:
            labels, valid = create_fall_labels(experiment, sid, len(features[sid]),
                                               experiment.truth, experiment.BIN_S)
            y.extend(labels[valid].tolist())
            p.extend(np.asarray(scores[sid])[valid].tolist())
        f1 = f1_score(y, np.asarray(p) >= 0.5, zero_division=0) if len(set(y)) > 1 else np.nan
        rows.append({'Model': name, 'Family': 'Neural' if name in experiment.NN_MODEL_NAMES else 'Classical',
                     'Training calibration F1': f1})
    return pd.DataFrame(rows).sort_values('Training calibration F1', ascending=False)


def _safe_splits(experiment: ExperimentState, y, groups, indices):
    """Stream-held-out 3-fold CV splits were built with train-only source-overlap purging.

    A fold's held-out streams were never used for fitting. For the fitting
    streams, source intervals shared with held-out streams were masked with an
    embargo that also covered the temporal window. The held-out fold stayed complete.
    """
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=experiment.RANDOM_SEED)
    output, rows = [], []
    composition = experiment.composition_by_sid
    margin = max(10., experiment.NN_WINDOW_BINS * experiment.BIN_S / 2)
    for fold, (train, val) in enumerate(splitter.split(np.zeros(len(y)), y, groups), 1):
        train_streams = set(groups[train])
        val_streams = set(groups[val])
        assert not train_streams.intersection(val_streams)
        held = collect_held_sources(composition, val_streams)
        masks = {}
        for sid in train_streams:
            masks[sid], _ = purge_shared_intervals(
                experiment, sid, len(experiment.X_all[sid]), composition, held, margin_s=margin)
        safe = np.array([i for i in train if masks[groups[i]][indices[i]]], dtype=int)
        if not len(safe) or len(np.unique(y[safe])) != 2 or len(np.unique(y[val])) != 2:
            raise ValueError(f'Fold {fold}: insufficient positive/negative windows after source-overlap purging; revise folds or sampling')
        output.append((safe, val))
        rows.append({'Fold': fold, 'Train windows before purge': len(train),
                     'Train windows after purge': len(safe), 'Purged windows': len(train)-len(safe),
                     'Validation windows': len(val), 'Train streams': len(train_streams),
                     'Validation streams': len(val_streams), 'Train positives': int(y[safe].sum()),
                     'Validation positives': int(y[val].sum()), 'Source embargo (s)': margin})
        log.info('  Fold %d | fit windows %d -> %d after purge | held-out windows %d | streams %d/%d',
                 fold, len(train), len(safe), len(val), len(train_streams), len(val_streams))
    return output, pd.DataFrame(rows)


def _oof_predictions(estimator, params, features, y, splits):
    """OOF probabilities were generated; each fold's predictions came from a model fitted without it."""
    oof = np.full(len(y), np.nan, dtype=float)
    per_fold = []
    for fold, (train, held) in enumerate(splits, 1):
        candidate = clone(estimator).set_params(**params)
        candidate.fit(features[train], y[train])
        probabilities = candidate.predict_proba(features[held])[:, 1]
        oof[held] = probabilities
        per_fold.append({'Fold': fold, 'F1': f1_score(y[held], probabilities >= 0.5, zero_division=0)})
        del candidate
    if not np.isfinite(oof).all():
        raise RuntimeError('OOF predictions missing for some windows')
    return oof, per_fold


# =========================================================================== #
# Model-tuning driver
# =========================================================================== #
def run_model_tuning(experiment: ExperimentState):
    """The top four model families were shortlisted, tuned with grouped 3-fold CV and conditionally replaced."""
    cfg = experiment.settings
    if not experiment.RUN_FULL_TRAINING or not cfg.get('gridsearch_enabled', True):
        log.info('Model tuning disabled or checkpoint-reuse mode.')
        return
    experiment.TUNED_PARAMETERS = {}

    # Step 1: models were ranked on unseen TRAIN calibration streams.
    ranking = _calibration_ranking(experiment)
    save_table(experiment, ranking, 'model_tuning_shortlist.csv',
               title='Model-tuning shortlist (training calibration F1)', log_contents=True, float_digits=4)
    top = ranking.head(4)['Model'].tolist()
    if len(top) != 4:
        raise ValueError('Model tuning needs four shortlisted models')
    log.info('Shortlisted for tuning: %s', ', '.join(top))

    # Step 2: grouped, purged folds were built from sampled training windows.
    X, y, groups, indices = _sample(experiment, experiment.NN_FIT_IDS,
                                    int(cfg.get('gridsearch_max_bins_per_stream', 160)))
    log.info('Tuning windows: %d (%d falls) from %d streams', len(y), int(y.sum()), len(np.unique(groups)))
    splits, fold_table = _safe_splits(experiment, y, groups, indices)
    fold_table.to_csv(experiment.REPORT_DIR/'gridsearch_fold_configuration.csv', index=False)
    rows, candidates, timing, oof_rows, oof_fold_rows = [], [], [], [], []
    minimum_gain = float(cfg.get('gridsearch_min_f1_gain', 0.02))

    # Step 3: each shortlisted family was tuned and compared with its baseline.
    for position, name in enumerate(top, start=1):
        neural = name in experiment.NN_MODEL_NAMES
        if neural:
            est = NeuralWindowEstimator(architecture=name, seed=experiment.RANDOM_SEED,
                channels=experiment.NN_INPUT_FEATURES, device=str(experiment.NN_DEVICE),
                epochs=int(cfg.get('gridsearch_neural_epochs', 12)), batch_size=128,
                lr=1e-3, weight_decay=1e-4)
            grid = neural_parameter_grid(cfg, name)
            features = X
        else:
            family = 'GradientBoosting' if name.startswith('GradientBoosting') else name
            est, _ = model_space(experiment.RANDOM_SEED)[family]
            # Windows were (N, channels, time); classical models used the centre bin (N, channels).
            features = X[:, :, experiment.NN_WINDOW_BINS//2]
            if family == 'RandomForest':
                grid = {'n_estimators': [100, 200], 'min_samples_leaf': [2, 5]}
            elif family == 'GradientBoosting':
                grid = {'learning_rate': [0.03, 0.06], 'max_leaf_nodes': [15, 31]}
            else:
                grid = {'clf__C': [0.3, 1., 3.]}
        n_candidates = int(np.prod([len(v) for v in grid.values()]))
        log.info('[%d/4] Tuning %s (%s) | %d candidates x 3 folds',
                 position, name, 'neural' if neural else 'classical', n_candidates)
        started = perf_counter()
        # The baseline was assessed on the same held-out folds before tuning.
        baseline_oof, baseline_folds = _oof_predictions(est, {}, features, y, splits)
        baseline_mean = float(np.mean([v['F1'] for v in baseline_folds]))
        baseline_global = f1_score(y, baseline_oof >= 0.5, zero_division=0)
        search = GridSearchCV(est, grid, cv=splits, scoring='f1', refit=False,
            n_jobs=1 if neural else int(cfg.get('gridsearch_jobs', 1)), error_score='raise')
        search.fit(features, y)
        best = search.best_params_
        tuned_mean = float(search.best_score_)
        # Explicit OOF probabilities were produced for the winning configuration.
        tuned_oof, tuned_folds = _oof_predictions(est, best, features, y, splits)
        tuned_global = f1_score(y, tuned_oof >= 0.5, zero_division=0)
        # A noisy CV win was prevented from replacing a stronger baseline.
        accepted = bool(tuned_mean >= baseline_mean + minimum_gain and
                        tuned_global >= baseline_global)
        gain = tuned_mean-baseline_mean
        rows.append({'Model': name, 'Family': 'Neural' if neural else 'Classical',
           'Baseline mean CV F1': baseline_mean, 'Best mean CV F1': tuned_mean,
           'Baseline pooled OOF F1': baseline_global, 'Tuned pooled OOF F1': tuned_global,
           'CV F1 improvement': gain, 'Accepted tuned model': accepted,
           'Best parameters': json.dumps(best, sort_keys=True), 'Candidates': len(search.cv_results_['params']),
           'Folds': 3})
        d = pd.DataFrame(search.cv_results_)
        d.insert(0, 'Model', name)
        candidates.append(d)
        timing.append({'Model': name, 'Tuning seconds': perf_counter()-started,
                       'Candidates': len(d), 'Folds': 3, 'Samples': len(y)})
        log.info('%s | baseline CV F1=%.4f | best CV F1=%.4f | gain=%+.4f | best=%s | %.1fs',
                 name, baseline_mean, tuned_mean, gain, json.dumps(best, sort_keys=True),
                 timing[-1]['Tuning seconds'])
        for i in range(len(y)):
            oof_rows.append({'Model': name, 'Stream': groups[i], 'Bin index': int(indices[i]),
                 'Label': int(y[i]), 'Baseline OOF probability': float(baseline_oof[i]),
                 'Tuned OOF probability': float(tuned_oof[i])})
        for bf, tf in zip(baseline_folds, tuned_folds):
            oof_fold_rows.append({'Model': name, 'Fold': bf['Fold'],
                    'Baseline F1': bf['F1'], 'Tuned F1': tf['F1']})
        # The original BiLSTM training and checkpoint selection were a controlled
        # baseline: OOF window-level F1 alone was not sufficient to replace an
        # event detector. Its tuning candidates and OOF predictions were still reported.
        if name == 'BiLSTM' and not bool(cfg.get('gridsearch_replace_bilstm', False)):
            accepted = False
            rows[-1]['Accepted tuned model'] = False
            rows[-1]['Decision reason'] = 'BiLSTM baseline protected; OOF comparison only'
            log.info('BiLSTM: retained original pretrained model; OOF tuning is diagnostic only')
        else:
            rows[-1]['Decision reason'] = ('OOF F1 gain accepted' if accepted else 'Insufficient OOF F1 gain')
        if not accepted:
            log.info('%s: original kept (CV baseline=%.4f, tuned=%.4f)', name, baseline_mean, tuned_mean)
            continue

        # Step 4: an accepted configuration was retrained with the full Stage-3 protocol.
        if neural:
            # Only settings actually used by the final trainer were overridden.
            overrides = {'NN_LEARNING_RATE': best.get('lr', est.lr),
                         'NN_WEIGHT_DECAY': best.get('weight_decay', est.weight_decay),
                         'NN_TUNED_OPTIMIZER': best.get('optimizer_name', est.optimizer_name),
                         'NN_TUNED_DEPTH_VARIANT': int(best.get('depth_variant', 0))}
            previous = {key: getattr(experiment, key, None) for key in overrides}
            for key, value in overrides.items():
                setattr(experiment, key, value)
            try:
                from .modeling import save_neural_checkpoint, train_neural_model
                trained, curve, info = train_neural_model(experiment, name)
                experiment.NN_TRAINED[name] = trained
                experiment.NN_LEARNING_CURVES[name] = curve
                info['tuned_hyperparameters'] = overrides
                save_neural_checkpoint(experiment, name, trained, curve, info)
            finally:
                # The shared settings were restored for the remaining models.
                for key, value in previous.items():
                    if value is None:
                        delattr(experiment, key)
                    else:
                        setattr(experiment, key, value)
        else:
            from .hyperparameter_tuning import fit_tuned
            from .modeling import fit_and_save_classical
            experiment.TUNED_PARAMETERS[family] = best
            fit_and_save_classical(experiment, name, partial(fit_tuned, experiment, family),
                                   tune_boundary=(name == 'GradientBoosting'))
            if name == 'GradientBoosting' and 'GradientBoostingHoldout' in experiment.CLASSICAL_MODELS:
                experiment.CLASSICAL_MODELS['GradientBoostingHoldout'] = experiment.CLASSICAL_MODELS[name]
        log.info('Accepted tuned %s: baseline CV F1=%.4f, tuned CV F1=%.4f', name, baseline_mean, tuned_mean)

    # Step 5: search records were stored and the decoders/fusion were refreshed.
    save_table(experiment, pd.DataFrame(rows), 'gridsearch_top4_best_parameters.csv',
               title='Model-tuning decisions', log_contents=True, float_digits=4)
    pd.concat(candidates, ignore_index=True).to_csv(experiment.REPORT_DIR/'gridsearch_all_candidates.csv', index=False)
    pd.DataFrame(timing).to_csv(experiment.REPORT_DIR/'model_tuning_timing.csv', index=False)
    pd.DataFrame(oof_rows).to_csv(experiment.REPORT_DIR/'model_tuning_oof_predictions.csv', index=False)
    pd.DataFrame(oof_fold_rows).to_csv(experiment.REPORT_DIR/'model_tuning_oof_fold_f1.csv', index=False)
    experiment.TUNING_TOP4 = top
    if any(n in experiment.NN_MODEL_NAMES and next(r['Accepted tuned model'] for r in rows if r['Model'] == n) for n in top):
        log.info('A neural model was replaced; neural decoders were recalibrated.')
        calibrate_neural_decoders(experiment)
    calibrate_fusion(experiment)
    save_selected_configuration(experiment)
